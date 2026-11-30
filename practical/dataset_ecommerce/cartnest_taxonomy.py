"""CartNest (fictional store) support taxonomy, shared by the dataset generator and the evaluator."""

INTENT_TO_DEPARTMENT = {
    "ORD-STATUS-INQUIRY": "ORDERS-TEAM",
    "ORD-CANCEL-REQUEST": "ORDERS-TEAM",
    "ORD-MISSING-ITEM": "ORDERS-TEAM",
    "ORD-WRONG-ITEM": "ORDERS-TEAM",
    "SHIP-DELAY": "LOGISTICS-TEAM",
    "SHIP-LOST": "LOGISTICS-TEAM",
    "SHIP-DAMAGED": "LOGISTICS-TEAM",
    "SHIP-ADDRESS-CHANGE": "LOGISTICS-TEAM",
    "PAY-REFUND-REQUEST": "BILLING-TEAM",
    "PAY-DOUBLE-CHARGE": "BILLING-TEAM",
    "PAY-DECLINE": "BILLING-TEAM",
    "PAY-PROMO-ISSUE": "BILLING-TEAM",
    "ACC-LOGIN-ISSUE": "ACCOUNT-TEAM",
    "ACC-PASSWORD-RESET": "ACCOUNT-TEAM",
    "ACC-DATA-DELETE": "ACCOUNT-TEAM",
    "PROD-DEFECTIVE": "PRODUCT-TEAM",
    "PROD-INQUIRY": "PRODUCT-TEAM",
}

# Priority when the customer states no time-sensitive event
BASE_PRIORITY = {
    "ORD-STATUS-INQUIRY": "P3",
    "ORD-CANCEL-REQUEST": "P2",
    "ORD-MISSING-ITEM": "P2",
    "ORD-WRONG-ITEM": "P2",
    "SHIP-DELAY": "P2",
    "SHIP-LOST": "P1",
    "SHIP-DAMAGED": "P2",
    "SHIP-ADDRESS-CHANGE": "P2",
    "PAY-REFUND-REQUEST": "P2",
    "PAY-DOUBLE-CHARGE": "P1",
    "PAY-DECLINE": "P3",
    "PAY-PROMO-ISSUE": "P3",
    "ACC-LOGIN-ISSUE": "P2",
    "ACC-PASSWORD-RESET": "P3",
    "ACC-DATA-DELETE": "P3",
    "PROD-DEFECTIVE": "P2",
    "PROD-INQUIRY": "P3",
}


def expected_priority(intent_code, has_event):
    return "P1" if has_event else BASE_PRIORITY[intent_code]


OUTPUT_FORMAT = """{"intent_code": "<code>", "priority": "P1|P2|P3", "department": "<department>", "urgency_reason": "<short reason, or null>", "response_draft": "<first reply to the customer>"}"""

# Used for training and for the fine-tuned model at inference: the taxonomy lives in the weights
SHORT_SYSTEM = (
    "You are the CartNest support ticket classifier. "
    "Reply with a single JSON object only, in this format:\n" + OUTPUT_FORMAT
)

_intent_lines = "\n".join(f"  {code} -> {dept}" for code, dept in INTENT_TO_DEPARTMENT.items())

# Used only to give the base model the whole rulebook in the prompt (RAG-style baseline)
FULL_SYSTEM = f"""{SHORT_SYSTEM}

Intent codes and the department that owns each:
{_intent_lines}

Intent definitions:
  ORD-STATUS-INQUIRY: asks whether an order has shipped or when it will arrive; expected delivery date has not passed
  SHIP-DELAY: expected delivery date has passed but tracking is still moving
  SHIP-LOST: tracking has not moved for 10 or more days, or the parcel is missing in transit
  ORD-MISSING-ITEM: parcel arrived but part of the order is not in it
  ORD-WRONG-ITEM: parcel arrived with a different product than ordered
  SHIP-DAMAGED: item or packaging was damaged in transit
  PROD-DEFECTIVE: item arrived intact but does not work or fails in use
  PAY-REFUND-REQUEST: waiting for money back after a return or cancellation
  PAY-DECLINE: payment is rejected at checkout
  PAY-PROMO-ISSUE: discount or promo code does not apply

Priority rules:
  P1: the customer mentions a gift, event, birthday, deadline or other time-sensitive date (applies to any intent);
      also every SHIP-LOST and PAY-DOUBLE-CHARGE ticket
  P2: ORD-CANCEL-REQUEST, ORD-MISSING-ITEM, ORD-WRONG-ITEM, SHIP-DELAY, SHIP-DAMAGED, SHIP-ADDRESS-CHANGE,
      PAY-REFUND-REQUEST, ACC-LOGIN-ISSUE, PROD-DEFECTIVE
  P3: ORD-STATUS-INQUIRY, PAY-DECLINE, PAY-PROMO-ISSUE, ACC-PASSWORD-RESET, ACC-DATA-DELETE, PROD-INQUIRY

urgency_reason is null for P3 tickets. Greet the customer by name only if they signed the ticket, otherwise use "Hi there"."""
