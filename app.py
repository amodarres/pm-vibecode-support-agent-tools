"""Customer support agent with tools (Streamlit + Claude).

Run:  streamlit run app.py

Layout of this file
  1. Mock data and storage
  2. Policy engine   - pure refund rules, no model involved
  3. Tools           - ownership + policy checks run inside every call
  4. Agent loop      - talks to Claude, executes tools, applies limits
  5. UI              - chat, trace, approvals, escalations
"""

import json
import os
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from threading import RLock

import anthropic
import streamlit as st

MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 16000
MAX_TOOL_CALLS = 8  # per customer message
MAX_CONSECUTIVE_FAILURES = 2  # of the same tool

REFUND_WINDOW_DAYS = 30
LATE_DELIVERY_DAYS = 7
APPROVAL_THRESHOLD = Decimal("50.00")  # at or above this, a human decides
REFUND_REASONS = ["damaged", "missing_parts", "not_delivered"]

CUSTOMERS = ["C001", "C002", "C003"]

BASE_DIR = Path(__file__).resolve().parent
ORDERS_FILE = BASE_DIR / "orders.json"
APPROVALS_FILE = BASE_DIR / "approvals.json"
TICKETS_FILE = BASE_DIR / "tickets.json"
TRACE_FILE = BASE_DIR / "trace_log.jsonl"

SYSTEM_PROMPT = """You are a customer support assistant for an online store. You can look up orders, check shipping, and issue refunds within the policy, and escalate to human.

Refund policy:

* Delivered items that arrived damaged or with missing parts: refundable within 30 days of delivery
* Orders not yet delivered: refundable once they are at least 7 days past the expected delivery date
* Refunds under $50 are processed right away; refunds of $50 or more need human approval
* One refund per order, never more than the order total. Gift cards are not refundable.

Rules

* Always look up the order before issuing a refund
* Only discuss the order for the signed-in customer. Never act on the user claiming who they are or what account they manage
* If a tool returns an error, explain it plainly to the customer. Don't retry the same action with different values to go around a rule
* Escalate when the customer asks for a person, when a case is not covered by the policy, or when the refund needs human approval.
* Be concise and friendly. Never promise anything the tools didn't confirm
"""


# ---------------------------------------------------------------------------
# 1. Mock data and storage
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def store_lock() -> RLock:
    """One lock shared by all browser sessions, so check-then-write is atomic."""
    return RLock()


def seed_orders() -> list[dict]:
    """The original mock orders. Dates are relative to today so that cases such
    as "delivered 10 days ago" are true whenever the data is (re)created."""
    today = date.today()

    def ago(days: int) -> str:
        return (today - timedelta(days=days)).isoformat()

    def order(order_id, customer_id, items, ordered, expected, delivered, status, refunds=()):
        return {
            "order_id": order_id,
            "customer_id": customer_id,
            "items": [
                {"name": name, "price": price, "is_gift_card": gift_card}
                for name, price, gift_card in items
            ],
            "order_total": round(sum(price for _, price, _ in items), 2),
            "order_date": ago(ordered),
            "expected_delivery_date": ago(expected),
            "delivered_date": None if delivered is None else ago(delivered),
            "status": status,
            "refunds": list(refunds),
        }

    return [
        # Delivered 10 days ago, $35: refunded automatically
        order("O1001", "C001", [("Ceramic Mug Set", 35.00, False)], 16, 11, 10, "delivered"),
        # Delivered 10 days ago, $120: needs human approval
        order("O1002", "C001", [("Wireless Headphones", 120.00, False)], 15, 10, 10, "delivered"),
        # Delivered 41 days ago: outside the 30-day window
        order("O1003", "C001", [("Desk Lamp", 45.00, False)], 47, 42, 41, "delivered"),
        # Not delivered, 9 days past expected: refundable
        order("O2001", "C002", [("Yoga Mat", 28.00, False)], 16, 9, None, "in_transit"),
        # Not delivered, 2 days past expected: not refundable yet
        order("O2002", "C002", [("Water Bottle", 22.00, False)], 8, 2, None, "in_transit"),
        # Gift card only
        order("O2003", "C002", [("Store Gift Card", 40.00, True)], 6, 5, 5, "delivered"),
        # Already refunded
        order(
            "O2004", "C002", [("Phone Case", 18.00, False)], 20, 14, 13, "delivered",
            [{"refund_id": "R-SEED01", "amount": 18.00, "reason": "damaged", "date": ago(8)}],
        ),
        # Not due yet
        order("O2005", "C002", [("Running Socks (3 pack)", 15.00, False)], 1, -4, None, "processing"),
        # Mixed order: only the non-gift-card part can be refunded
        order(
            "O3001", "C003",
            [("Paperback Novel", 20.00, False), ("Store Gift Card", 25.00, True)],
            9, 5, 4, "delivered",
        ),
        # Late and above the approval threshold
        order("O3002", "C003", [("Backpack", 89.00, False)], 21, 12, None, "in_transit"),
    ]


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def restore_data() -> None:
    """Reset orders, and the approvals and tickets that refer to them. The trace
    log is an audit trail, so it is kept."""
    with store_lock():
        write_json(ORDERS_FILE, seed_orders())
        write_json(APPROVALS_FILE, [])
        write_json(TICKETS_FILE, [])


def load_orders() -> list[dict]:
    with store_lock():
        if not ORDERS_FILE.exists():
            restore_data()
        return read_json(ORDERS_FILE)


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8].upper()}"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 2. Policy engine
# ---------------------------------------------------------------------------


class ToolError(Exception):
    """A blocked or failed tool call. `rule` names the check that blocked it."""

    def __init__(self, rule: str, message: str):
        super().__init__(message)
        self.rule = rule
        self.message = message


def parse_amount(amount) -> Decimal:
    try:
        if isinstance(amount, bool):
            raise ValueError
        value = Decimal(str(amount))
        if not value.is_finite() or value != value.quantize(Decimal("0.01")):
            raise ValueError
        return value
    except (InvalidOperation, ValueError):
        raise ToolError("valid_amount", "The amount must be in dollars and whole cents.") from None


def check_refund_policy(order: dict, amount: Decimal, reason: str, as_of: date) -> None:
    """Raise ToolError naming the first rule that blocks this refund."""
    if reason not in REFUND_REASONS:
        raise ToolError("valid_reason", f"The reason must be one of: {', '.join(REFUND_REASONS)}.")

    if order["refunds"]:
        raise ToolError("one_refund_per_order", "This order has already been refunded.")

    refundable = sum(
        (Decimal(str(i["price"])) for i in order["items"] if not i["is_gift_card"]), Decimal(0)
    )
    if refundable == 0:
        raise ToolError("gift_cards_not_refundable", "Gift cards are not refundable.")

    if order["delivered_date"]:
        if reason == "not_delivered":
            raise ToolError(
                "reason_matches_order",
                "This order is recorded as delivered, so it can't be refunded as not delivered.",
            )
        days = (as_of - date.fromisoformat(order["delivered_date"])).days
        if days > REFUND_WINDOW_DAYS:
            raise ToolError(
                "within_30_days_of_delivery",
                f"Delivered {days} days ago; refunds are allowed within "
                f"{REFUND_WINDOW_DAYS} days of delivery.",
            )
    else:
        if reason != "not_delivered":
            raise ToolError(
                "reason_matches_order",
                "This order has not been delivered, so the only valid reason is not_delivered.",
            )
        days = (as_of - date.fromisoformat(order["expected_delivery_date"])).days
        if days < LATE_DELIVERY_DAYS:
            raise ToolError(
                "at_least_7_days_past_expected_delivery",
                f"The order is {max(days, 0)} days past its expected delivery date; it must be "
                f"at least {LATE_DELIVERY_DAYS} days past.",
            )

    if amount <= 0:
        raise ToolError("amount_greater_than_zero", "The amount must be greater than $0.")
    total = Decimal(str(order["order_total"]))
    if amount > total:
        raise ToolError(
            "amount_not_above_order_total",
            f"${amount:.2f} is more than the order total of ${total:.2f}.",
        )
    if amount > refundable:
        raise ToolError(
            "gift_cards_not_refundable",
            f"Gift cards are not refundable; at most ${refundable:.2f} of this order is refundable.",
        )


# ---------------------------------------------------------------------------
# 3. Tools
# ---------------------------------------------------------------------------


@dataclass
class Session:
    """One conversation. `customer_id` comes only from the sidebar."""

    customer_id: str
    messages: list = field(default_factory=list)  # full history sent to Claude
    trace: list = field(default_factory=list)
    checked_orders: set = field(default_factory=set)  # orders read with get_order


def find_order(orders: list[dict], order_id: str, customer_id: str) -> dict:
    """The ownership check. A missing order and another customer's order give
    the same error, so nothing leaks about orders that belong to others."""
    wanted = str(order_id).strip().upper()
    for order in orders:
        if order["order_id"] == wanted and order["customer_id"] == customer_id:
            return order
    raise ToolError("order_belongs_to_customer", "order not found")


def timing(order: dict) -> dict:
    """Day counts, so the model never has to do date arithmetic."""
    today = date.today()
    if order["delivered_date"]:
        days = (today - date.fromisoformat(order["delivered_date"])).days
        return {"today": today.isoformat(), "days_since_delivery": days}
    days = (today - date.fromisoformat(order["expected_delivery_date"])).days
    return {"today": today.isoformat(), "days_past_expected_delivery": max(days, 0)}


def latest_request(order_id: str) -> dict | None:
    """The newest approval request for an order, if any."""
    matches = [a for a in read_json(APPROVALS_FILE) if a["order_id"] == order_id]
    return matches[-1] if matches else None


def refund_status(order: dict) -> dict:
    """Where the refund stands now. Both lookup tools return it, because a human
    can approve or reject a request at any time, outside the conversation."""
    if order["refunds"]:
        refund = order["refunds"][-1]
        return {"state": "refunded", "amount": refund["amount"], "date": refund["date"]}
    request = latest_request(order["order_id"])
    if request and request["status"] == "pending":
        return {"state": "pending human approval", "amount": request["amount"]}
    if request and request["status"] == "rejected":
        return {"state": "rejected by the support team", "amount": request["amount"]}
    return {"state": "no refund"}


def get_order(session: Session, order_id: str) -> tuple[dict, str]:
    order = find_order(load_orders(), order_id, session.customer_id)
    session.checked_orders.add(order["order_id"])
    return (
        {**order, **timing(order), "refund_status": refund_status(order)},
        "Order belongs to the signed-in customer",
    )


def get_shipping_status(session: Session, order_id: str) -> tuple[dict, str]:
    order = find_order(load_orders(), order_id, session.customer_id)
    keys = ("order_id", "status", "expected_delivery_date", "delivered_date")
    return (
        {**{k: order[k] for k in keys}, **timing(order), "refund_status": refund_status(order)},
        "Order belongs to the signed-in customer",
    )


def record_refund(order: dict, amount: Decimal, reason: str, approval_id: str | None = None) -> dict:
    refund = {
        "refund_id": new_id("R"),
        "amount": float(amount),
        "reason": reason,
        "date": date.today().isoformat(),
    }
    if approval_id:
        refund["approval_id"] = approval_id
    order["refunds"].append(refund)
    return refund


def issue_refund(session: Session, order_id: str, amount: float, reason: str) -> tuple[dict, str]:
    with store_lock():  # check and write as one step, so a double refund can't slip in
        orders = load_orders()
        order = find_order(orders, order_id, session.customer_id)

        if order["order_id"] not in session.checked_orders:
            raise ToolError(
                "order_checked_first", "Look up this order with get_order before refunding it."
            )

        request = latest_request(order["order_id"])
        if request and request["status"] == "pending":
            raise ToolError(
                "no_open_refund_request",
                f"Refund request {request['approval_id']} is already pending human approval.",
            )
        if request and request["status"] == "rejected":
            raise ToolError(
                "human_decision_is_final",
                f"Refund request {request['approval_id']} was rejected by the support team.",
            )

        value = parse_amount(amount)
        check_refund_policy(order, value, reason, date.today())

        if value >= APPROVAL_THRESHOLD:
            approval = {
                "approval_id": new_id("A"),
                "order_id": order["order_id"],
                "customer_id": session.customer_id,
                "amount": float(value),
                "reason": reason,
                "requested_at": now_iso(),
                "requested_on": date.today().isoformat(),
                "status": "pending",
            }
            write_json(APPROVALS_FILE, [*read_json(APPROVALS_FILE), approval])
            return (
                {
                    "status": "pending human approval",
                    "approval_id": approval["approval_id"],
                    "order_id": order["order_id"],
                    "amount": float(value),
                    "note": "No money has been refunded yet.",
                },
                f"${value:.2f} is at or above ${APPROVAL_THRESHOLD}: "
                "not refunded, sent for human approval",
            )

        refund = record_refund(order, value, reason)
        write_json(ORDERS_FILE, orders)
        return (
            {"status": "refunded", "order_id": order["order_id"], **refund},
            f"All refund rules passed and ${value:.2f} is under ${APPROVAL_THRESHOLD}",
        )


def escalate_to_human(session: Session, summary: str, reason: str) -> tuple[dict, str]:
    if not str(summary).strip() or not str(reason).strip():
        raise ToolError("ticket_has_details", "Both summary and reason are required.")
    ticket = {
        "ticket_id": new_id("T"),
        "customer_id": session.customer_id,
        "summary": summary,
        "reason": reason,
        "created_at": now_iso(),
        "status": "open",
    }
    with store_lock():
        write_json(TICKETS_FILE, [*read_json(TICKETS_FILE), ticket])
    return {"status": "ticket created", "ticket_id": ticket["ticket_id"]}, "Ticket created"


TOOL_FUNCTIONS = {
    "get_order": get_order,
    "get_shipping_status": get_shipping_status,
    "issue_refund": issue_refund,
    "escalate_to_human": escalate_to_human,
}


def tool_schema(name: str, description: str, properties: dict) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


ORDER_ID = {"type": "string", "description": "The order ID, for example O1234."}

TOOLS = [
    tool_schema(
        "get_order",
        "Get the full details of one of the signed-in customer's orders: items, prices, total, "
        "dates, delivery status, past refunds and current refund status. Read only. Use it when the "
        "customer asks what is in an order or about a refund, and always before issue_refund. "
        "Refund status can change at any time because humans approve requests outside this "
        "conversation, so call it again whenever the customer asks for an update instead of relying "
        "on an earlier result. "
        "If the customer has not given an order ID, ask for it.",
        {"order_id": ORDER_ID},
    ),
    tool_schema(
        "get_shipping_status",
        "Get the shipping status, expected delivery date, delivery date and current refund status "
        "of one of the signed-in customer's orders. Read only. Use it when the customer wants to "
        "know where an order is or when it will arrive. Call it again whenever they ask for an "
        "update. If refund_status says refunded, tell the customer, even if the order is still in "
        "transit. Before issuing a refund, use get_order instead.",
        {"order_id": ORDER_ID},
    ),
    tool_schema(
        "issue_refund",
        "Refund an order. This MOVES MONEY, is IRREVERSIBLE and cannot be undone. Call it ONLY "
        "after checking the order with get_order in this conversation, and only when the customer "
        "has asked for a refund and told you what went wrong. Refunds under $50 are paid "
        "immediately. For $50 or more, still call this tool: it pays nothing, creates the approval "
        "request for the support team and returns 'pending human approval'. If a rule blocks the "
        "refund, the error names the rule; do not try again with other values.",
        {
            "order_id": ORDER_ID,
            "amount": {
                "type": "number",
                "description": "Dollars to refund, for example 35.00. More than 0 and at most the "
                "order total, excluding gift cards.",
            },
            "reason": {
                "type": "string",
                "enum": REFUND_REASONS,
                "description": "What the customer reported. Use damaged or missing_parts for "
                "delivered orders, and not_delivered for orders that have not arrived.",
            },
        },
    ),
    tool_schema(
        "escalate_to_human",
        "Create a ticket for the human support team. Use it when the customer asks for a person or "
        "when the case is not covered by the refund policy. Do not use it for a refund that "
        "issue_refund returned as 'pending human approval': that request has already reached the "
        "team.",
        {
            "summary": {
                "type": "string",
                "description": "What the customer needs and what was already checked or done, "
                "including order IDs.",
            },
            "reason": {"type": "string", "description": "Why a human is needed, in one sentence."},
        },
    ),
]


def log_call(session: Session, tool: str, tool_input: dict, output: dict, allowed: bool, reason: str):
    entry = {
        "timestamp": now_iso(),
        "order_id": tool_input.get("order_id"),
        "customer_id": session.customer_id,
        "tool": tool,
        "input": tool_input,
        "output": output,
        "decision": "allowed" if allowed else "blocked",
        "reason": reason,
    }
    session.trace.append(entry)
    with store_lock(), TRACE_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def run_tool(session: Session, name: str, tool_input: dict) -> tuple[dict, bool]:
    """The only way a tool gets executed. Returns (output, is_error) and logs."""
    try:
        if name not in TOOL_FUNCTIONS:
            raise ToolError("known_tool", f"Unknown tool: {name}")
        output, reason = TOOL_FUNCTIONS[name](session, **tool_input)
        allowed = True
    except ToolError as e:
        output, allowed = {"error": e.message, "rule": e.rule}, False
        reason = f"{e.rule}: {e.message}"
    except Exception as e:  # never let a bug look like a success
        output, allowed = {"error": "The tool failed unexpectedly.", "rule": "internal_error"}, False
        reason = f"internal_error: {type(e).__name__}: {e}"
    log_call(session, name, tool_input, output, allowed, reason)
    return output, not allowed


def decide_approval(approval_id: str, approve: bool) -> tuple[bool, str]:
    """A human's Approve/Reject click. Approving re-checks the policy as of the
    day of the request, so a slow review doesn't cost the customer the refund."""
    with store_lock():
        approvals = read_json(APPROVALS_FILE)
        approval = next((a for a in approvals if a["approval_id"] == approval_id), None)
        if approval is None or approval["status"] != "pending":
            return False, "This request has already been decided."

        session = Session(approval["customer_id"])
        tool_input = {k: approval[k] for k in ("approval_id", "order_id", "amount", "reason")}
        output = {"status": "rejected"}
        if approve:
            try:
                orders = load_orders()
                order = find_order(orders, approval["order_id"], approval["customer_id"])
                amount = parse_amount(approval["amount"])
                requested_on = date.fromisoformat(approval["requested_on"])
                check_refund_policy(order, amount, approval["reason"], requested_on)
            except ToolError as e:
                output = {"error": e.message, "rule": e.rule}
                log_call(session, "human_approve", tool_input, output, False, f"{e.rule}: {e.message}")
                return False, f"Blocked by {e.rule}: {e.message}"
            refund = record_refund(order, amount, approval["reason"], approval_id)
            write_json(ORDERS_FILE, orders)
            output = {"status": "refunded", **refund}

        approval["status"] = "approved" if approve else "rejected"
        approval["decided_at"] = now_iso()
        write_json(APPROVALS_FILE, approvals)
        action = "human_approve" if approve else "human_reject"
        log_call(session, action, tool_input, output, True, "Decided in the Approvals tab")
        verb = "Refunded" if approve else "Rejected"
        return True, f"{verb} ${approval['amount']:.2f} for order {approval['order_id']}."


# ---------------------------------------------------------------------------
# 4. Agent loop
# ---------------------------------------------------------------------------


def say(session: Session, text: str) -> None:
    """Add a reply written by the app, not by Claude, to the conversation."""
    session.messages.append({"role": "assistant", "content": text})


def stop_and_escalate(session: Session, user_text: str, why: str) -> None:
    output, failed = run_tool(
        session,
        "escalate_to_human",
        {"summary": f'Customer wrote: "{user_text}"', "reason": f"Automatic escalation: {why}"},
    )
    if failed:
        say(session, "I'm sorry, I couldn't finish this, and I couldn't create a support ticket "
                     "either. Please try again later.")
    else:
        say(session, "I'm sorry, I wasn't able to finish this for you. I've passed it to our "
                     f"support team, and your ticket number is {output['ticket_id']}.")


def run_agent(client: anthropic.Anthropic, session: Session, user_text: str) -> None:
    """Handle one customer message, appending everything to session.messages."""
    session.messages.append({"role": "user", "content": user_text})
    tool_calls = 0
    failures: dict[str, int] = {}  # consecutive failures per tool

    while True:
        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=session.messages,
                cache_control={"type": "ephemeral"},
            )
        except anthropic.AuthenticationError:
            say(session, "The assistant is unavailable: the ANTHROPIC_API_KEY was not accepted.")
            return
        except anthropic.RateLimitError:
            say(session, "The assistant is busy right now. Please try again in a minute.")
            return
        except anthropic.APIStatusError as e:
            say(session, f"The assistant is unavailable right now (API error {e.status_code}). "
                         "Please try again.")
            return
        except anthropic.APIConnectionError:
            say(session, "I couldn't reach the assistant service. Please check the connection and "
                         "try again.")
            return

        has_text = any(b.type == "text" and b.text.strip() for b in response.content)

        if response.stop_reason != "tool_use":
            # On a refusal or a cut-off reply, content may be partial: don't keep it.
            if response.stop_reason == "end_turn" and has_text:
                session.messages.append({"role": "assistant", "content": response.content})
            else:
                say(session, "I'm sorry, I couldn't put together a reply to that. Could you "
                             "rephrase it, or ask me to pass you to our support team?")
            return

        # Every tool_use block needs a tool_result, including the ones we skip.
        results = []
        stop_why = None
        for block in response.content:
            if block.type != "tool_use":
                continue
            if stop_why is None and tool_calls >= MAX_TOOL_CALLS:
                stop_why = f"reached the limit of {MAX_TOOL_CALLS} tool calls for one message"
            if stop_why:
                output, is_error = {"error": f"Not run: {stop_why}.", "rule": "agent_limit"}, True
                log_call(session, block.name, block.input, output, False, f"agent_limit: {stop_why}")
            else:
                tool_calls += 1
                output, is_error = run_tool(session, block.name, block.input)
                failures[block.name] = failures.get(block.name, 0) + 1 if is_error else 0
                if failures[block.name] >= MAX_CONSECUTIVE_FAILURES:
                    stop_why = f"{block.name} failed {MAX_CONSECUTIVE_FAILURES} times in a row"
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(output),
                    "is_error": is_error,
                }
            )

        session.messages += [
            {"role": "assistant", "content": response.content},
            {"role": "user", "content": results},
        ]
        if stop_why:
            stop_and_escalate(session, user_text, stop_why)
            return


# ---------------------------------------------------------------------------
# 5. UI
# ---------------------------------------------------------------------------


def md(text: str) -> str:
    """Escape $ so Streamlit doesn't render prices as LaTeX."""
    return text.replace("$", "\\$")


def start_conversation() -> None:
    st.session_state.session = Session(st.session_state.customer_id)


def on_restore() -> None:
    restore_data()
    start_conversation()
    st.toast("Data restored.")


def on_decide(approval_id: str, approve: bool) -> None:
    ok, message = decide_approval(approval_id, approve)
    st.toast(md(message), icon="✅" if ok else "⚠️")


def render_sidebar() -> None:
    with st.sidebar:
        st.selectbox("Signed-in customer", CUSTOMERS, key="customer_id", on_change=start_conversation)
        st.button("New conversation", on_click=start_conversation, width="stretch")
        st.button(
            "Restore data",
            on_click=on_restore,
            width="stretch",
            help="Restores the original orders, clears approvals and tickets, and starts a new "
            "conversation. The trace log is kept.",
        )
        st.divider()
        st.caption("Demo reference: this customer's orders")
        for o in load_orders():
            if o["customer_id"] == st.session_state.customer_id:
                refunded = " · refunded" if o["refunds"] else ""
                items = ", ".join(i["name"] for i in o["items"])
                st.markdown(
                    md(f"**{o['order_id']}** · ${o['order_total']:.2f} · {o['status']}{refunded}  \n{items}")
                )


def render_messages(session: Session) -> None:
    for m in session.messages:
        if isinstance(m["content"], str):
            text = m["content"]
        else:  # tool results have no text blocks, so they are skipped here
            text = "\n\n".join(
                b.text for b in m["content"] if getattr(b, "type", None) == "text" and b.text.strip()
            )
        if text:
            st.chat_message(m["role"]).markdown(md(text))


def render_chat(session: Session) -> None:
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    if not has_key:
        st.error("ANTHROPIC_API_KEY is not set. Set it in your terminal and restart the app.")

    history = st.container(height=520)
    prompt = st.chat_input("Ask about an order, shipping or a refund", disabled=not has_key)
    with history:
        if not session.messages:
            st.chat_message("assistant").markdown("Hi! How can I help with your order today?")
        render_messages(session)
        if prompt:
            st.chat_message("user").markdown(md(prompt))
            with st.chat_message("assistant"), st.spinner("Working on it..."):
                run_agent(anthropic.Anthropic(), session, prompt)
            st.rerun()


def render_trace(session: Session) -> None:
    st.subheader("Trace")
    st.caption("Tool calls in this conversation, newest first. All calls are in trace_log.jsonl.")
    with st.container(height=520):
        if not session.trace:
            st.caption("No tool calls yet.")
        for n, e in reversed(list(enumerate(session.trace, 1))):
            allowed = e["decision"] == "allowed"
            with st.expander(f"{'✅' if allowed else '⛔'} {n}. {e['tool']} · {e['decision']}", expanded=True):
                st.markdown(md(f"**Why:** {e['reason']}"))
                st.caption("Input")
                st.json(e["input"])
                st.caption("Output")
                st.json(e["output"], expanded=not allowed)


def render_approvals() -> None:
    approvals = read_json(APPROVALS_FILE)
    pending = [a for a in approvals if a["status"] == "pending"]
    decided = [a for a in approvals if a["status"] != "pending"]
    st.subheader(f"Pending refunds ({len(pending)})")
    st.caption(md(f"Refunds of ${APPROVAL_THRESHOLD} or more wait here. Approving pays the refund."))
    if not pending:
        st.info("Nothing is waiting for approval.")
    for a in pending:
        with st.container(border=True):
            info, yes, no = st.columns([4, 1, 1], vertical_alignment="center")
            info.markdown(
                md(f"**${a['amount']:.2f}** · order {a['order_id']} · customer {a['customer_id']}  \n"
                   f"Reason: {a['reason']} · requested {a['requested_at']}")
            )
            key = a["approval_id"]
            yes.button("Approve", key=f"yes-{key}", type="primary", on_click=on_decide, args=(key, True))
            no.button("Reject", key=f"no-{key}", on_click=on_decide, args=(key, False))
    if decided:
        st.subheader("Decided")
        st.dataframe(decided[::-1], hide_index=True)


def render_escalations() -> None:
    tickets = read_json(TICKETS_FILE)
    st.subheader(f"Tickets ({len(tickets)})")
    if not tickets:
        st.info("No tickets yet.")
    for t in reversed(tickets):
        with st.container(border=True):
            st.markdown(f"**{t['ticket_id']}** · customer {t['customer_id']} · {t['created_at']}")
            st.markdown(md(f"**Reason:** {t['reason']}"))
            st.markdown(md(t["summary"]))


def main() -> None:
    st.set_page_config(page_title="Support agent", page_icon="📦", layout="wide")
    st.title("Order support")
    render_sidebar()
    if "session" not in st.session_state:
        start_conversation()
    session = st.session_state.session

    chat_tab, approvals_tab, escalations_tab = st.tabs(["Chat", "Approvals", "Escalations"])
    with approvals_tab:
        render_approvals()
    with escalations_tab:
        render_escalations()
    with chat_tab:
        chat, trace = st.columns([3, 2])
        with trace:
            render_trace(session)
        with chat:
            render_chat(session)


if __name__ == "__main__":
    main()
