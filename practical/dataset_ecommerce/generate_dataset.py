#!/usr/bin/env python3
"""
Generate CartNest e-commerce customer support dataset for QLoRA fine-tuning.

CartNest is a fictional online electronics and accessories store.

Outputs (same directory as this script):
    train.jsonl       200 examples
    validation.jsonl   25 examples
    test.jsonl         40 examples (harder phrasing, edge cases)

Usage:
    python practical/dataset_ecommerce/generate_dataset.py
"""

import json
import os
import random

random.seed(42)

SYSTEM_PROMPT = """You are a customer support classifier for CartNest, an online electronics and accessories store.

For each incoming support ticket, output ONLY valid JSON in this exact format:
{
  "intent_code": "<code>",
  "priority": "P1|P2|P3",
  "department": "<department>",
  "urgency_reason": "<brief reason, or null>",
  "response_draft": "<professional first response to the customer>"
}

Intent codes and their department:
  ORD-STATUS-INQUIRY    -> ORDERS-TEAM
  ORD-CANCEL-REQUEST    -> ORDERS-TEAM
  ORD-MISSING-ITEM      -> ORDERS-TEAM
  ORD-WRONG-ITEM        -> ORDERS-TEAM
  SHIP-DELAY            -> LOGISTICS-TEAM
  SHIP-LOST             -> LOGISTICS-TEAM
  SHIP-DAMAGED          -> LOGISTICS-TEAM
  SHIP-ADDRESS-CHANGE   -> LOGISTICS-TEAM
  PAY-REFUND-REQUEST    -> BILLING-TEAM
  PAY-DOUBLE-CHARGE     -> BILLING-TEAM
  PAY-DECLINE           -> BILLING-TEAM
  PAY-PROMO-ISSUE       -> BILLING-TEAM
  ACC-LOGIN-ISSUE       -> ACCOUNT-TEAM
  ACC-PASSWORD-RESET    -> ACCOUNT-TEAM
  ACC-DATA-DELETE       -> ACCOUNT-TEAM
  PROD-DEFECTIVE        -> PRODUCT-TEAM
  PROD-INQUIRY          -> PRODUCT-TEAM

Priority rules:
  P1 - customer mentions gift / event / birthday / deadline / presentation
       OR item lost (no tracking update for 10+ days)
       OR double charge
       OR account completely inaccessible and time-sensitive
  P2 - shipping delay > 7 days; defective product; wrong item; refund pending;
       standard access issue; address change before dispatch
  P3 - general order status inquiry; product question; promo code issue; password reset (no urgency)"""

# --- Vocabulary pools ---
NAMES = [
    "Alex", "Sarah", "James", "Maria", "David", "Emma", "Chris", "Priya",
    "Omar", "Lisa", "Tom", "Nina", "Jake", "Aisha", "Ben", "Sophie",
    "Ryan", "Fatima", "Mike", "Clara", "Sam", "Zara", "Luke", "Nadia",
]
PRODUCTS = [
    "wireless earbuds", "USB-C hub", "laptop stand", "phone case", "power bank",
    "mechanical keyboard", "webcam", "monitor arm", "cable organizer", "desk lamp",
    "Bluetooth speaker", "phone charger", "mouse pad", "laptop sleeve", "screen protector",
    "USB-C cable", "laptop cooling pad", "HDMI adapter", "cable management box", "ring light",
]
ORDER_POOL = [f"CN-{n}" for n in random.sample(range(10000, 99999), 300)]
AMOUNTS = ["24.99", "29.99", "34.99", "49.99", "59.99", "79.99", "99.99", "149.99"]
PROMOS = ["SAVE10", "FIRST20", "CART15", "DEAL25", "NEWUSER10", "BACK15"]
EVENTS = [
    "my daughter's birthday", "a work conference", "my anniversary",
    "a friend's graduation", "Christmas", "a corporate presentation",
    "my son's birthday party", "a client meeting",
]


def rn():
    return random.choice(NAMES)


def ro():
    return random.choice(ORDER_POOL)


def rp():
    return random.choice(PRODUCTS)


def ra():
    return random.choice(AMOUNTS)


def rpr():
    return random.choice(PROMOS)


def rev():
    return random.choice(EVENTS)


def rd(choices):
    return random.choice(choices)


# ---------------------------------------------------------------------------
# Per-intent generators
# ---------------------------------------------------------------------------

def gen_ord_status():
    n, o, p = rn(), ro(), rp()
    days = rd([2, 3, 5, 7, 8, 10, 12])
    priority = "P2" if days >= 7 else "P3"
    urgency = f"placed {days} days ago with no update" if days >= 7 else None
    subjects = [
        f"Where is my order {o}?",
        f"Order status - {o}",
        "Still waiting for my order",
        "No shipping update received",
    ]
    bodies = [
        f"Hi, I placed an order for a {p} ({o}) {days} days ago and haven't received any shipping update. Can you check?",
        f"Hello, just checking on order {o}. It's been {days} days since I ordered and no update.",
        f"I ordered a {p} {days} days ago (order {o}) and still haven't received it. Is everything okay?",
        f"My order #{o} was placed {days} days ago. The tracking hasn't updated. Any info?",
    ]
    return {
        "name": n, "subject": rd(subjects), "body": rd(bodies),
        "intent_code": "ORD-STATUS-INQUIRY", "department": "ORDERS-TEAM",
        "priority": priority, "urgency_reason": urgency,
        "response_draft": f"Hi {n}, thanks for reaching out. We're checking order {o} right now and will send you a full update within 24 hours.",
    }


def gen_ord_cancel():
    n, o, p = rn(), ro(), rp()
    has_event = random.random() < 0.3
    ev = rev() if has_event else None
    priority = "P1" if has_event else "P2"
    urgency = f"cancellation needed before shipping — item was for {ev}" if has_event else "cancellation requested before dispatch"
    bodies_plain = [
        f"Hi, I'd like to cancel order {o} for a {p}. I changed my mind and no longer need it.",
        f"Hello, can you cancel order {o}? I accidentally ordered the wrong item.",
        f"Please cancel order {o} as soon as possible — it hasn't shipped yet.",
    ]
    bodies_event = [
        f"Hi, I need to cancel order {o} immediately. I ordered a {p} as a gift for {ev} but I found a better option.",
        f"Can you urgently cancel order {o}? It's for {ev} and I need to change the item.",
    ]
    body = rd(bodies_event if has_event else bodies_plain)
    return {
        "name": n, "subject": rd([f"Please cancel my order {o}", f"Cancel order - {o}", "Need to cancel urgently"]),
        "body": body, "intent_code": "ORD-CANCEL-REQUEST", "department": "ORDERS-TEAM",
        "priority": priority, "urgency_reason": urgency,
        "response_draft": f"Hi {n}, we've received your cancellation request for order {o} and are processing it now. We'll confirm within 1-2 hours.",
    }


def gen_ord_missing():
    n, o, p = rn(), ro(), rp()
    bodies = [
        f"Hi, I received order {o} today but the {p} is missing. The box only had part of my order.",
        f"Hello, I just opened my delivery for order {o} and the {p} is not inside.",
        f"I got order {o} but it's missing the {p}. Everything else was there.",
    ]
    return {
        "name": n, "subject": rd([f"Item missing from order {o}", "Missing item in my delivery", "Order incomplete"]),
        "body": rd(bodies), "intent_code": "ORD-MISSING-ITEM", "department": "ORDERS-TEAM",
        "priority": "P2", "urgency_reason": "item missing from delivered order",
        "response_draft": f"Hi {n}, we're sorry the {p} was missing from order {o}. We'll ship the missing item or issue a refund within 48 hours.",
    }


def gen_ord_wrong():
    n, o, p = rn(), ro(), rp()
    wrong = rd([x for x in PRODUCTS if x != p])
    bodies = [
        f"Hi, I ordered a {p} but received a {wrong} instead. Order {o}.",
        f"Hello, there's been a mix-up with order {o}. I got a {wrong} but ordered a {p}.",
        f"My order {o} arrived but the item inside is wrong. Ordered {p}, got {wrong}.",
    ]
    return {
        "name": n, "subject": rd([f"Received wrong item - order {o}", "Wrong product delivered", "Got the wrong thing"]),
        "body": rd(bodies), "intent_code": "ORD-WRONG-ITEM", "department": "ORDERS-TEAM",
        "priority": "P2", "urgency_reason": "wrong item delivered",
        "response_draft": f"Hi {n}, we apologize for the mix-up on order {o}. We'll arrange a return label and ship the correct {p} right away.",
    }


def gen_ship_delay():
    n, o, p = rn(), ro(), rp()
    days = rd([3, 5, 7, 8, 10, 12])
    has_event = random.random() < 0.25
    ev = rev() if has_event else None
    priority = "P1" if has_event or days >= 10 else ("P2" if days >= 7 else "P3")
    urgency = (f"needed for {ev}" if has_event else f"{days} days overdue" if days >= 7 else None)
    bodies_plain = [
        f"Hi, my order {o} for a {p} was supposed to arrive {days} days ago but hasn't. Tracking hasn't updated.",
        f"Hello, order {o} is {days} days late. No courier updates. What's happening?",
        f"I'm still waiting for order {o} placed {days} days ago. Expected delivery has passed.",
    ]
    bodies_event = [
        f"My order {o} for a {p} was for {ev} and still hasn't arrived after {days} days. Really urgent.",
        f"I need order {o} urgently — it's for {ev} happening soon. It's {days} days overdue.",
    ]
    body = rd(bodies_event if has_event else bodies_plain)
    return {
        "name": n, "subject": rd([f"Shipping delay on order {o}", "My order is late", "Package not arrived"]),
        "body": body, "intent_code": "SHIP-DELAY", "department": "LOGISTICS-TEAM",
        "priority": priority, "urgency_reason": urgency,
        "response_draft": f"Hi {n}, we're sorry for the delay on order {o}. We've contacted the courier and will update you with tracking info within 4 hours.",
    }


def gen_ship_lost():
    n, o, p = rn(), ro(), rp()
    days = rd([10, 12, 14, 16, 18])
    has_event = random.random() < 0.3
    ev = rev() if has_event else None
    urgency = f"no tracking update for {days} days" + (f", needed for {ev}" if has_event else "")
    bodies = [
        f"Hi, it's been {days} days since I ordered a {p} (order {o}) and it still hasn't arrived. Tracking stopped updating.",
        f"Hello, order {o} has been in transit for {days} days with no movement. I think it's lost.",
        f"My {p} from order {o} has been missing for {days} days. Last tracking update was days ago.",
    ]
    return {
        "name": n, "subject": rd([f"Package appears lost - order {o}", "Lost shipment", f"Order {o} never arrived"]),
        "body": rd(bodies), "intent_code": "SHIP-LOST", "department": "LOGISTICS-TEAM",
        "priority": "P1", "urgency_reason": urgency,
        "response_draft": f"Hi {n}, with no tracking update after {days} days on order {o}, we're treating this as a lost shipment. We'll send a replacement or full refund within 24 hours — please let us know your preference.",
    }


def gen_ship_damaged():
    n, o, p = rn(), ro(), rp()
    bodies = [
        f"Hi, my {p} arrived damaged. The box was crushed and the item inside is broken. Order {o}.",
        f"Hello, I just received order {o} and the {p} inside is cracked. The packaging was clearly damaged.",
        f"Order {o} arrived but the {p} is damaged — looks like it was dropped. I'd like a replacement.",
    ]
    return {
        "name": n, "subject": rd([f"Damaged item - order {o}", "Package arrived damaged", "Item broken on arrival"]),
        "body": rd(bodies), "intent_code": "SHIP-DAMAGED", "department": "LOGISTICS-TEAM",
        "priority": "P2", "urgency_reason": "item damaged on arrival",
        "response_draft": f"Hi {n}, we're sorry your {p} from order {o} arrived damaged. Please send us a photo of the damage and we'll arrange a replacement or full refund within 24 hours.",
    }


def gen_ship_address():
    n, o = rn(), ro()
    bodies = [
        f"Hi, I just realized I entered the wrong address for order {o}. Can you change it before it ships?",
        f"Hello, I need to update the delivery address for order {o}. I entered my old address by mistake.",
        f"Please change the shipping address for order {o} — I moved recently and forgot to update it.",
    ]
    return {
        "name": n, "subject": rd([f"Change delivery address - order {o}", f"Wrong address on order {o}", "Need to update shipping address"]),
        "body": rd(bodies), "intent_code": "SHIP-ADDRESS-CHANGE", "department": "LOGISTICS-TEAM",
        "priority": "P2", "urgency_reason": "address change needed before dispatch",
        "response_draft": f"Hi {n}, we'll do our best to update the address for order {o}. Please reply with the correct address immediately — we can only change it before the item ships.",
    }


def gen_pay_refund():
    n, o, p, a = rn(), ro(), rp(), ra()
    bodies = [
        f"Hi, I'd like a refund for order {o} (${a}). I returned the {p} last week and haven't received my refund.",
        f"Hello, I returned order {o} and was told I'd get a refund within 5 days. It's been 10 days and nothing.",
        f"I need a refund for order {o}. The {p} didn't work and I sent it back. When will I get my ${a} back?",
    ]
    return {
        "name": n, "subject": rd([f"Refund request for order {o}", "I need a refund", f"Please refund order {o}"]),
        "body": rd(bodies), "intent_code": "PAY-REFUND-REQUEST", "department": "BILLING-TEAM",
        "priority": "P2", "urgency_reason": "refund pending beyond expected window",
        "response_draft": f"Hi {n}, we've located your return for order {o}. Your refund of ${a} will be processed within 3-5 business days.",
    }


def gen_pay_double():
    n, o, a = rn(), ro(), ra()
    bodies = [
        f"Hi, I've been charged twice for order {o}. Two transactions of ${a} appear on my bank statement.",
        f"Hello, there are two identical charges of ${a} for order {o} on my account. Please fix this urgently.",
        f"I was double-charged for order {o}. Both charges went through for ${a}. Please reverse one.",
    ]
    return {
        "name": n, "subject": rd([f"Charged twice for order {o}", "Double payment on my account", "Duplicate charge - urgent"]),
        "body": rd(bodies), "intent_code": "PAY-DOUBLE-CHARGE", "department": "BILLING-TEAM",
        "priority": "P1", "urgency_reason": "duplicate charge — financial impact, always P1",
        "response_draft": f"Hi {n}, we can see the duplicate charge on order {o} and sincerely apologize. We're reversing ${a} right now — it will appear on your statement within 2-3 business days.",
    }


def gen_pay_decline():
    n, p = rn(), rp()
    bodies = [
        f"Hi, I'm trying to buy a {p} but my card keeps getting declined. The card works fine elsewhere.",
        f"Hello, every time I try to check out it says payment declined. The card works on other sites.",
        f"My payment won't go through on CartNest. I've tried twice with the same card.",
    ]
    return {
        "name": n, "subject": rd(["Payment not going through", "Card declined on CartNest", "Can't complete my purchase"]),
        "body": rd(bodies), "intent_code": "PAY-DECLINE", "department": "BILLING-TEAM",
        "priority": "P3", "urgency_reason": None,
        "response_draft": f"Hi {n}, payment declines can happen due to security checks. Please try a different browser or card, and our billing team will help if the issue persists.",
    }


def gen_pay_promo():
    n, p, pc = rn(), rp(), rpr()
    bodies = [
        f"Hi, I tried to use promo code {pc} when buying a {p} but it said 'invalid code'. Is it still active?",
        f"Hello, the discount code {pc} didn't apply at checkout. I should have gotten a discount.",
        f"My promo code {pc} isn't working. It says invalid when I enter it.",
    ]
    return {
        "name": n, "subject": rd([f"Promo code {pc} not working", "Discount code issue", "My coupon didn't apply"]),
        "body": rd(bodies), "intent_code": "PAY-PROMO-ISSUE", "department": "BILLING-TEAM",
        "priority": "P3", "urgency_reason": None,
        "response_draft": f"Hi {n}, thanks for reaching out about code {pc}. We'll verify it right away and apply the discount manually to your order if it's valid.",
    }


def gen_acc_login():
    n = rn()
    has_event = random.random() < 0.25
    ev = rev() if has_event else None
    priority = "P1" if has_event else "P2"
    urgency = f"needs account access urgently for {ev}" if has_event else "account inaccessible"
    bodies_plain = [
        f"Hi, I can't log into my CartNest account. I've tried my password multiple times and it won't let me in.",
        f"Hello, my account login stopped working. I enter my credentials and get an error.",
        f"I'm locked out of my account. The login page just shows an error.",
    ]
    bodies_event = [
        f"I can't log in and I need to track an order I placed for {ev}. This is really urgent.",
        f"My account isn't working and I need access urgently — I ordered something for {ev}.",
    ]
    body = rd(bodies_event if has_event else bodies_plain)
    return {
        "name": n, "subject": rd(["Can't log into my account", "Login not working", "Account access issue"]),
        "body": body, "intent_code": "ACC-LOGIN-ISSUE", "department": "ACCOUNT-TEAM",
        "priority": priority, "urgency_reason": urgency,
        "response_draft": f"Hi {n}, we're sorry you can't access your account. Our team is on it and will restore access within 2 hours.",
    }


def gen_acc_password():
    n = rn()
    bodies = [
        f"Hi, I requested a password reset but the email never arrived. I've checked spam too.",
        f"Hello, the password reset link you sent has expired. Can you send a new one?",
        f"I'm trying to reset my password but the link in the email says it's expired.",
    ]
    return {
        "name": n, "subject": rd(["Password reset email not received", "Reset link not working", "Can't reset my password"]),
        "body": rd(bodies), "intent_code": "ACC-PASSWORD-RESET", "department": "ACCOUNT-TEAM",
        "priority": "P3", "urgency_reason": None,
        "response_draft": f"Hi {n}, we're sending a fresh password reset link now. It's valid for 30 minutes — check your spam folder if you don't see it.",
    }


def gen_acc_delete():
    n = rn()
    bodies = [
        f"Hi, I'd like to delete my CartNest account and all my personal data. Please confirm once done.",
        f"Hello, please delete my account and remove all my personal information from your systems.",
        f"I want to exercise my right to data deletion. Please delete my account and all associated data.",
    ]
    return {
        "name": n, "subject": rd(["Delete my account", "Request to delete personal data", "Account deletion request"]),
        "body": rd(bodies), "intent_code": "ACC-DATA-DELETE", "department": "ACCOUNT-TEAM",
        "priority": "P3", "urgency_reason": None,
        "response_draft": f"Hi {n}, we've received your account deletion request and will process it within 7 business days. You'll receive a confirmation email once complete.",
    }


def gen_prod_defective():
    n, o, p = rn(), ro(), rp()
    bodies = [
        f"Hi, the {p} I bought (order {o}) stopped working after just 3 days. It won't turn on.",
        f"Hello, my {p} from order {o} is defective. It never worked properly since I unboxed it.",
        f"I received a {p} (order {o}) that is clearly defective. The main feature doesn't work at all.",
    ]
    return {
        "name": n, "subject": rd([f"Defective product - order {o}", f"My {p} is not working", "Item stopped working"]),
        "body": rd(bodies), "intent_code": "PROD-DEFECTIVE", "department": "PRODUCT-TEAM",
        "priority": "P2", "urgency_reason": "defective product reported",
        "response_draft": f"Hi {n}, we're sorry your {p} from order {o} is defective. Please describe the fault briefly and we'll arrange a replacement or full refund right away.",
    }


def gen_prod_inquiry():
    n, p = rn(), rp()
    bodies = [
        f"Hi, I'm thinking about buying a {p}. Is it compatible with MacBook Pro 2022?",
        f"Hello, quick question about the {p} — does it support fast charging?",
        f"Before I buy the {p}, can you tell me if it comes with a warranty?",
        f"Does the {p} work with Windows 11? Just checking before I order.",
    ]
    return {
        "name": n, "subject": rd([f"Question about {p}", "Product compatibility question", "Pre-purchase question"]),
        "body": rd(bodies), "intent_code": "PROD-INQUIRY", "department": "PRODUCT-TEAM",
        "priority": "P3", "urgency_reason": None,
        "response_draft": f"Hi {n}, great question about the {p}! Our product team will get back to you with the full specs within a few hours.",
    }


# ---------------------------------------------------------------------------
# Build a training example from raw data dict
# ---------------------------------------------------------------------------

def to_example(data):
    user_msg = f"Subject: {data['subject']}\n\n{data['body']}"
    assistant_output = {
        "intent_code": data["intent_code"],
        "priority": data["priority"],
        "department": data["department"],
        "urgency_reason": data["urgency_reason"],
        "response_draft": data["response_draft"],
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": json.dumps(assistant_output, ensure_ascii=False)},
        ]
    }


# ---------------------------------------------------------------------------
# Generator schedule (intent -> count in train+val)
# ---------------------------------------------------------------------------

SCHEDULE = [
    (gen_ord_status,    25),
    (gen_ord_cancel,    15),
    (gen_ord_missing,   15),
    (gen_ord_wrong,     15),
    (gen_ship_delay,    20),
    (gen_ship_lost,     15),
    (gen_ship_damaged,  15),
    (gen_ship_address,  10),
    (gen_pay_refund,    20),
    (gen_pay_double,    15),
    (gen_pay_decline,   10),
    (gen_pay_promo,     10),
    (gen_acc_login,     15),
    (gen_acc_password,  10),
    (gen_acc_delete,     5),
    (gen_prod_defective, 15),
    (gen_prod_inquiry,  10),
]  # total = 240; pad to 225 (200 train + 25 val)


def generate_train_val():
    examples = []
    for fn, count in SCHEDULE:
        for _ in range(count):
            examples.append(to_example(fn()))
    # pad to 225
    pad_fns = [gen_ord_status, gen_ship_delay, gen_pay_refund, gen_ship_lost, gen_prod_defective,
               gen_acc_login, gen_ord_cancel, gen_ship_damaged, gen_ord_missing, gen_pay_double,
               gen_ord_wrong, gen_ship_address, gen_pay_promo, gen_acc_password, gen_prod_inquiry]
    for fn in pad_fns[:225 - len(examples)]:
        examples.append(to_example(fn()))
    random.shuffle(examples)
    return examples


# ---------------------------------------------------------------------------
# Test set — harder edge cases
# ---------------------------------------------------------------------------

def generate_test():
    tests = []

    # Very brief / informal messages
    tests.append(to_example({
        "name": "there", "subject": "where is it",
        "body": "order CN-55123 still not here and its been a week",
        "intent_code": "ORD-STATUS-INQUIRY", "department": "ORDERS-TEAM",
        "priority": "P2", "urgency_reason": "7+ days with no update",
        "response_draft": "Hi, we're looking into order CN-55123 right now and will send you a full update within 24 hours.",
    }))

    # Angry / CAPS tone
    n, o = rn(), ro()
    tests.append(to_example({
        "name": n, "subject": "SCAM!!! I want my money back NOW",
        "body": f"I ordered a laptop stand ({o}) 3 weeks ago and NOTHING arrived. I want a full refund immediately!!!",
        "intent_code": "SHIP-LOST", "department": "LOGISTICS-TEAM",
        "priority": "P1", "urgency_reason": "21 days no delivery, customer demanding refund",
        "response_draft": f"Hi {n}, we completely understand your frustration. This is unacceptable and we're escalating your case immediately. We'll resolve this within 24 hours — full refund or replacement, your choice.",
    }))

    # Multiple issues — pick primary
    n, o = rn(), ro()
    tests.append(to_example({
        "name": n, "subject": f"Problems with order {o}",
        "body": f"I received order {o} with the wrong item AND it was damaged. The box was crushed and the item wasn't what I ordered.",
        "intent_code": "ORD-WRONG-ITEM", "department": "ORDERS-TEAM",
        "priority": "P2", "urgency_reason": "wrong item delivered, also arrived damaged",
        "response_draft": f"Hi {n}, we apologize — you received the wrong item and it arrived damaged. We'll ship the correct item immediately and send a prepaid return label for the wrong one.",
    }))

    # Borderline P1 — event mentioned in a delay ticket
    n, o = rn(), ro()
    tests.append(to_example({
        "name": n, "subject": "Shipping delay",
        "body": f"My order {o} hasn't arrived. I need it for my sister's birthday party this weekend.",
        "intent_code": "SHIP-DELAY", "department": "LOGISTICS-TEAM",
        "priority": "P1", "urgency_reason": "needed for birthday party this weekend",
        "response_draft": f"Hi {n}, we've flagged order {o} as urgent. We're contacting the courier right now and will update you within 2 hours.",
    }))

    # Informal / typos — login
    n = rn()
    tests.append(to_example({
        "name": n, "subject": "cant log in",
        "body": "hey my account is not working, password wrong it says but i didnt change it",
        "intent_code": "ACC-LOGIN-ISSUE", "department": "ACCOUNT-TEAM",
        "priority": "P2", "urgency_reason": "account inaccessible",
        "response_draft": f"Hi {n}, we're sorry about the login issue. We're looking into your account now and will restore access within 2 hours.",
    }))

    # Promo code + event = P1
    n, pc, ev = rn(), rpr(), rev()
    tests.append(to_example({
        "name": n, "subject": "Promo code not working — urgent",
        "body": f"Hi I'm buying a gift for {ev} and the code {pc} won't apply at checkout. I need to place the order today.",
        "intent_code": "PAY-PROMO-ISSUE", "department": "BILLING-TEAM",
        "priority": "P1", "urgency_reason": f"purchase for {ev}, customer needs to order today",
        "response_draft": f"Hi {n}, we'll apply code {pc} to your order manually right now so you can complete the purchase in time for {ev}.",
    }))

    # 12-day delay, no event — lost (P1)
    n, o, p = rn(), ro(), rp()
    tests.append(to_example({
        "name": n, "subject": "My order is 12 days overdue",
        "body": f"I ordered a {p} 12 days ago (order {o}). Expected delivery was last week. Tracking hasn't moved in 8 days.",
        "intent_code": "SHIP-LOST", "department": "LOGISTICS-TEAM",
        "priority": "P1", "urgency_reason": "tracking dead 8 days, 12 days overdue",
        "response_draft": f"Hi {n}, with no tracking update in 8 days on order {o}, we're treating this as a lost shipment. We'll send a replacement or full refund within 24 hours.",
    }))

    # Order status, 2 days old — P3
    n, o = rn(), ro()
    tests.append(to_example({
        "name": n, "subject": "Quick question about my order",
        "body": f"Hi, I ordered yesterday (order {o}). Just wondering if it's been dispatched yet?",
        "intent_code": "ORD-STATUS-INQUIRY", "department": "ORDERS-TEAM",
        "priority": "P3", "urgency_reason": None,
        "response_draft": f"Hi {n}, thanks for checking! Order {o} is being prepared and you'll receive a shipping confirmation with tracking details within 24 hours.",
    }))

    # Data deletion — no urgency
    n = rn()
    tests.append(to_example({
        "name": n, "subject": "GDPR data request",
        "body": "I'd like to request deletion of all my personal data from CartNest under GDPR. Please confirm once processed.",
        "intent_code": "ACC-DATA-DELETE", "department": "ACCOUNT-TEAM",
        "priority": "P3", "urgency_reason": None,
        "response_draft": f"Hi {n}, we've received your GDPR deletion request. We'll process it within 7 business days and send a confirmation email once complete.",
    }))

    # Double charge with event
    n, o, a, ev = rn(), ro(), ra(), rev()
    tests.append(to_example({
        "name": n, "subject": "Charged twice and I need this sorted before my event",
        "body": f"I see two charges of ${a} for order {o} on my card. I need this refunded before {ev}.",
        "intent_code": "PAY-DOUBLE-CHARGE", "department": "BILLING-TEAM",
        "priority": "P1", "urgency_reason": f"duplicate charge ${a}, time-sensitive due to {ev}",
        "response_draft": f"Hi {n}, we can see the duplicate charge of ${a} on order {o}. We're reversing it right now — it will appear on your statement within 2-3 business days.",
    }))

    # Fill remaining test slots with standard variants
    fns = [gen_ord_status, gen_ord_cancel, gen_ord_missing, gen_ord_wrong, gen_ship_delay,
           gen_ship_lost, gen_ship_damaged, gen_ship_address, gen_pay_refund, gen_pay_double,
           gen_pay_decline, gen_pay_promo, gen_acc_login, gen_acc_password, gen_acc_delete,
           gen_prod_defective, gen_prod_inquiry, gen_ship_delay, gen_ship_lost, gen_ord_status,
           gen_pay_double, gen_acc_login, gen_ord_cancel, gen_prod_defective, gen_pay_refund,
           gen_ship_damaged, gen_ord_wrong, gen_ord_missing, gen_ship_address, gen_pay_promo]
    for fn in fns[:40 - len(tests)]:
        tests.append(to_example(fn()))

    random.shuffle(tests)
    return tests


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def write_jsonl(path, examples):
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"  Wrote {len(examples):>3} examples → {path}")


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))

    all_examples = generate_train_val()
    train = all_examples[:200]
    val = all_examples[200:225]
    test = generate_test()

    write_jsonl(os.path.join(out_dir, "train.jsonl"), train)
    write_jsonl(os.path.join(out_dir, "validation.jsonl"), val)
    write_jsonl(os.path.join(out_dir, "test.jsonl"), test)

    # Quick sanity check
    print("\nIntent distribution in train set:")
    from collections import Counter
    codes = [json.loads(ex["messages"][2]["content"])["intent_code"] for ex in train]
    for code, count in sorted(Counter(codes).items()):
        print(f"  {code:<30} {count}")
