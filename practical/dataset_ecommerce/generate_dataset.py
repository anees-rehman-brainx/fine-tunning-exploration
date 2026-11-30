#!/usr/bin/env python3
"""
Generate the CartNest support-ticket dataset (CartNest is a fictional electronics store).

Writes prompt/completion JSONL next to this script:
    train.jsonl       200 examples (templated)
    validation.jsonl   25 examples (templated)
    test.jsonl         40 examples (hand-written; phrasing, products, names and promo codes unseen in training)

Usage:
    python practical/dataset_ecommerce/generate_dataset.py
"""

import json
import os
import random
from collections import Counter

from cartnest_taxonomy import INTENT_TO_DEPARTMENT, SHORT_SYSTEM, expected_priority

rng = random.Random(42)

NAMES = [
    "Alex", "Sarah", "James", "Maria", "David", "Emma", "Chris", "Priya", "Omar", "Lisa", "Tom",
    "Nina", "Jake", "Aisha", "Ben", "Sophie", "Ryan", "Fatima", "Mike", "Clara", "Zara", "Luke", "Nadia",
]
PRODUCTS = [
    "wireless earbuds", "USB-C hub", "laptop stand", "phone case", "power bank", "mechanical keyboard",
    "webcam", "monitor arm", "desk lamp", "Bluetooth speaker", "phone charger", "mouse pad",
    "laptop sleeve", "screen protector", "USB-C cable", "laptop cooling pad", "HDMI adapter", "ring light",
]
AMOUNTS = ["24.99", "29.99", "34.99", "49.99", "59.99", "79.99", "99.99", "149.99"]
PROMOS = ["SAVE10", "FIRST20", "CART15", "DEAL25", "NEWUSER10", "BACK15"]
EVENTS = [
    "my daughter's birthday", "a work conference", "our anniversary", "a friend's graduation",
    "Christmas", "a big presentation on Monday", "my son's birthday party", "a client meeting this week",
]
EVENT_SENTENCES = [
    "It's a gift for {ev}.",
    "I need it before {ev}.",
    "This is for {ev}, so it's time-sensitive.",
    "Please hurry, it's for {ev}.",
]
GREETINGS = ["Hi,", "Hello,", "Hey team,", "Hi there,", "Good morning,", ""]
SIGNOFFS = ["Thanks,\n{n}", "Regards,\n{n}", "- {n}", "Cheers, {n}", "{n}", "Thank you,\n{n}"]
SIGN_RATE = 0.7
EVENT_RATE = 0.2

# Template fields: {o} order no, {p} product, {p2} other product, {a} amount, {pc} promo code, {d} days
INTENTS = {
    "ORD-STATUS-INQUIRY": dict(
        count=18, days=(1, 5), event_ok=True, urgency=None,
        subjects=["Order {o} status", "Has my order shipped?", "When will {o} arrive?", "Quick question about my order"],
        bodies=[
            "I placed order {o} for a {p} {d} days ago. Has it been dispatched yet?",
            "Can you tell me when order {o} will ship? I ordered a {p} {d} days ago.",
            "Just checking on order {o}. Any idea when the {p} will be on its way?",
            "Ordered a {p} {d} days ago ({o}). What's the expected delivery date?",
            "Is there a tracking number for order {o} yet?",
        ],
        reply="We're checking order {o} now and will send you the dispatch and tracking details within 24 hours.",
    ),
    "ORD-CANCEL-REQUEST": dict(
        count=12, days=(1, 3), event_ok=True, urgency="cancellation must be processed before dispatch",
        subjects=["Cancel order {o}", "Please cancel my order", "Cancellation request"],
        bodies=[
            "Please cancel order {o}. I changed my mind about the {p}.",
            "I ordered the wrong {p} by mistake. Can you cancel order {o} before it ships?",
            "I'd like to cancel order {o}, I found the {p} somewhere else.",
            "Can order {o} still be cancelled? I placed it {d} days ago.",
            "Accidentally placed order {o} twice. Please cancel this one.",
        ],
        reply="We've received your request to cancel order {o} and will confirm the cancellation within 2 hours.",
    ),
    "ORD-MISSING-ITEM": dict(
        count=12, days=(1, 3), event_ok=True, urgency="part of a delivered order is missing",
        subjects=["Item missing from order {o}", "Incomplete delivery", "Missing item"],
        bodies=[
            "Order {o} arrived today but the {p} wasn't in the box.",
            "I received order {o} with the {p2} but the {p} is missing.",
            "My parcel for {o} only had one of the two items. The {p} is not there.",
            "Opened order {o} and there's no {p} inside, just the packing slip listing it.",
        ],
        reply="Sorry the {p} was missing from order {o}. We'll ship it to you or issue a refund within 48 hours.",
    ),
    "ORD-WRONG-ITEM": dict(
        count=12, days=(1, 3), event_ok=True, urgency="wrong item delivered",
        subjects=["Wrong item received - {o}", "Wrong product delivered", "This isn't what I ordered"],
        bodies=[
            "I ordered a {p} but received a {p2}. Order {o}.",
            "There's been a mix-up with order {o}. I got a {p2} instead of the {p}.",
            "Order {o} arrived with a {p2} inside. I ordered a {p}.",
            "You sent me the wrong item for {o}. Expected a {p}, got a {p2}.",
        ],
        reply="Sorry for the mix-up on order {o}. We'll send a prepaid return label and ship the correct {p} right away.",
    ),
    "SHIP-DELAY": dict(
        count=18, days=(2, 8), event_ok=True, urgency="past the expected delivery date",
        subjects=["Order {o} is late", "Delivery delayed", "Package past delivery date"],
        bodies=[
            "Order {o} was due {d} days ago. Tracking says it's still in transit.",
            "My {p} (order {o}) is {d} days past the estimated delivery date. The tracking keeps updating but it hasn't arrived.",
            "Expected delivery for {o} was {d} days ago. The courier site shows it moving between depots.",
            "The {p} from order {o} should have arrived {d} days ago. Tracking says out for delivery again.",
        ],
        reply="Sorry order {o} is running late. We've contacted the courier and will update you within 4 hours.",
    ),
    "SHIP-LOST": dict(
        count=18, days=(10, 20), event_ok=True, urgency="tracking has not moved for {d} days",
        subjects=["Order {o} lost?", "Parcel missing", "Tracking stuck for {o}"],
        bodies=[
            "Tracking for order {o} hasn't updated in {d} days. I think the {p} is lost.",
            "My parcel {o} has been stuck at the same depot for {d} days with no movement.",
            "It's been {d} days since the last tracking scan on order {o}. Nobody knows where it is.",
            "Order {o} shows 'in transit' with no update for {d} days. I believe it's been lost.",
        ],
        reply="With no tracking movement for {d} days, we're treating order {o} as lost. We'll send a replacement or a full refund within 24 hours, whichever you prefer.",
    ),
    "SHIP-DAMAGED": dict(
        count=13, days=(1, 3), event_ok=True, urgency="item damaged in transit",
        subjects=["Damaged item - {o}", "Parcel arrived damaged", "Broken on arrival"],
        bodies=[
            "My {p} arrived damaged. The box was crushed and the item is broken. Order {o}.",
            "Order {o} came today and the {p} is cracked. The packaging was badly dented.",
            "The {p} from order {o} arrived smashed. Looks like it was dropped in transit.",
            "Parcel {o} was torn open on arrival and the {p} inside is scratched and bent.",
        ],
        reply="Sorry your {p} arrived damaged. Please reply with a photo and we'll arrange a replacement or full refund for order {o} within 24 hours.",
    ),
    "SHIP-ADDRESS-CHANGE": dict(
        count=11, days=(1, 2), event_ok=True, urgency="address must be changed before dispatch",
        subjects=["Change address for {o}", "Wrong delivery address", "Update shipping address"],
        bodies=[
            "I entered the wrong address for order {o}. Can you change it before it ships?",
            "Please update the delivery address on order {o}. I used my old address by mistake.",
            "Can order {o} be sent to my office instead? It hasn't shipped yet.",
            "I moved last week and order {o} is going to my old place. Please update it.",
        ],
        reply="Please reply with the correct address for order {o} and we'll update it, as long as the parcel hasn't been dispatched.",
    ),
    "PAY-REFUND-REQUEST": dict(
        count=15, days=(7, 14), event_ok=True, urgency="refund overdue after return",
        subjects=["Refund for order {o}", "Still waiting for my refund", "Where is my refund?"],
        bodies=[
            "I returned the {p} from order {o} {d} days ago and still haven't received my ${a} refund.",
            "My return for order {o} was delivered {d} days ago. When will the refund come through?",
            "I sent back order {o} and was told the refund takes 5 days. It's been {d} days.",
            "Still no refund of ${a} for the {p} I returned (order {o}).",
        ],
        reply="We've located your return for order {o}. Your refund will be processed within 3-5 business days.",
    ),
    "PAY-DOUBLE-CHARGE": dict(
        count=13, days=(1, 3), event_ok=True, urgency="customer charged twice",
        subjects=["Charged twice for {o}", "Duplicate payment", "Double charge on my card"],
        bodies=[
            "I've been charged twice for order {o}. Two payments of ${a} are on my statement.",
            "There are two identical ${a} charges for order {o} on my card.",
            "My bank shows order {o} was billed twice for ${a}. Please refund one.",
            "You took ${a} from my account two times for the same order, {o}.",
        ],
        reply="We can see the duplicate charge on order {o} and are reversing it now. It will show on your statement within 2-3 business days.",
    ),
    "PAY-DECLINE": dict(
        count=11, days=(1, 2), event_ok=True, urgency=None,
        subjects=["Payment declined", "Can't complete checkout", "Card not accepted"],
        bodies=[
            "My card keeps getting declined when I try to buy the {p}. It works everywhere else.",
            "Checkout fails with 'payment declined' every time. I've tried twice.",
            "I can't pay for my order, the card is rejected at the last step.",
            "Payment won't go through for the {p}. My bank says nothing is blocked.",
        ],
        reply="Sorry about the payment trouble. Please try another card or browser, and our billing team will help you complete the order if it still fails.",
    ),
    "PAY-PROMO-ISSUE": dict(
        count=11, days=(1, 2), event_ok=True, urgency=None,
        subjects=["Promo code {pc} not working", "Discount didn't apply", "Coupon issue"],
        bodies=[
            "The code {pc} says invalid at checkout. Is it still active?",
            "I used {pc} on my {p} order but the discount wasn't applied.",
            "Promo code {pc} isn't working for me. It says the code can't be used.",
            "I forgot to enter {pc} before paying for order {o}. Can it still be applied?",
        ],
        reply="We'll check code {pc} and apply the discount manually if it's valid.",
    ),
    "ACC-LOGIN-ISSUE": dict(
        count=13, days=(1, 2), event_ok=True, urgency="customer cannot access their account",
        subjects=["Can't log in", "Login not working", "Locked out of my account"],
        bodies=[
            "I can't log into my CartNest account. It says my password is wrong but I haven't changed it.",
            "My login stopped working. I enter my details and get an error.",
            "I'm locked out of my account after a few attempts.",
            "The sign-in page just reloads every time I try to log in.",
        ],
        reply="Sorry you can't get into your account. Our team is looking into it and will restore access within 2 hours.",
    ),
    "ACC-PASSWORD-RESET": dict(
        count=11, days=(1, 2), event_ok=True, urgency=None,
        subjects=["Password reset not received", "Reset link expired", "Can't reset password"],
        bodies=[
            "I asked for a password reset but the email never arrived. I checked spam.",
            "The password reset link you sent has expired. Can I get a new one?",
            "Reset email isn't coming through. Can you resend it?",
            "When I click the reset link it says it's no longer valid.",
        ],
        reply="We've sent a new password reset link. It's valid for 30 minutes, so please check your spam folder if you don't see it.",
    ),
    "ACC-DATA-DELETE": dict(
        count=9, days=(1, 2), event_ok=False, urgency=None,
        subjects=["Delete my account", "Data deletion request", "Close my account"],
        bodies=[
            "Please delete my CartNest account and all my personal data.",
            "I'd like my account closed and my information removed from your systems.",
            "I want to exercise my right to have my data deleted. Please confirm when done.",
        ],
        reply="We've received your deletion request and will complete it within 7 business days. You'll get a confirmation email once it's done.",
    ),
    "PROD-DEFECTIVE": dict(
        count=17, days=(2, 10), event_ok=True, urgency="product not working",
        subjects=["Defective {p}", "My {p} stopped working", "Faulty item - {o}"],
        bodies=[
            "The {p} from order {o} stopped working after {d} days. It won't turn on.",
            "My {p} (order {o}) has never worked properly since I unboxed it.",
            "The {p} I bought keeps disconnecting. Order {o}.",
            "After {d} days of use the {p} from {o} has died completely.",
        ],
        reply="Sorry your {p} isn't working. Please describe the fault briefly and we'll arrange a replacement or full refund for order {o}.",
    ),
    "PROD-INQUIRY": dict(
        count=11, days=(1, 2), event_ok=True, urgency=None,
        subjects=["Question about the {p}", "Compatibility question", "Before I buy"],
        bodies=[
            "Is the {p} compatible with a MacBook Pro?",
            "Does the {p} support fast charging?",
            "Does the {p} come with a warranty?",
            "Will the {p} work with Windows 11?",
        ],
        reply="Thanks for asking about the {p}. Our product team will reply with the full details within a few hours.",
    ),
}


def make_row(intent, subject, body, has_event, urgency, reply):
    priority = expected_priority(intent, has_event)
    answer = {
        "intent_code": intent,
        "priority": priority,
        "department": INTENT_TO_DEPARTMENT[intent],
        "urgency_reason": urgency if priority != "P3" else None,
        "response_draft": reply,
    }
    return {
        "prompt": [
            {"role": "system", "content": SHORT_SYSTEM},
            {"role": "user", "content": f"Subject: {subject}\n\n{body}"},
        ],
        "completion": [{"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)}],
    }


def templated_row(intent, spec):
    fields = {
        "o": f"CN-{rng.randint(10000, 99999)}",
        "p": rng.choice(PRODUCTS),
        "a": rng.choice(AMOUNTS),
        "pc": rng.choice(PROMOS),
        "d": rng.randint(*spec["days"]),
    }
    fields["p2"] = rng.choice([p for p in PRODUCTS if p != fields["p"]])

    has_event = spec["event_ok"] and rng.random() < EVENT_RATE
    event = rng.choice(EVENTS) if has_event else None
    name = rng.choice(NAMES) if rng.random() < SIGN_RATE else None

    core = rng.choice(spec["bodies"]).format(**fields)
    if has_event:
        core += " " + rng.choice(EVENT_SENTENCES).format(ev=event)
    parts = [rng.choice(GREETINGS), core, rng.choice(SIGNOFFS).format(n=name) if name else ""]
    body = "\n\n".join(p for p in parts if p)

    base_urgency = spec["urgency"].format(**fields) if spec["urgency"] else None
    if has_event:
        urgency = f"{base_urgency}; needed for {event}" if base_urgency else f"time-sensitive: needed for {event}"
    else:
        urgency = base_urgency

    greeting = f"Hi {name}," if name else "Hi there,"
    message = spec["reply"].format(**fields)
    if has_event:
        reply = f"{greeting} we've marked this as urgent. {message}"
    else:
        reply = f"{greeting} {message[0].lower()}{message[1:]}"

    return make_row(intent, rng.choice(spec["subjects"]).format(**fields), body, has_event, urgency, reply)


def generate_train_val():
    rows, seen = [], set()
    for intent, spec in INTENTS.items():
        made, attempts = 0, 0
        while made < spec["count"]:
            attempts += 1
            if attempts > 1000:
                raise RuntimeError(f"Could not generate {spec['count']} unique tickets for {intent}")
            row = templated_row(intent, spec)
            key = row["prompt"][1]["content"]
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
            made += 1
    rng.shuffle(rows)
    return rows


# (intent, has_event, subject, body, urgency, reply) - wording deliberately different from the training templates
TEST_CASES = [
    ("ORD-STATUS-INQUIRY", False, "Shipped yet?", "Has order CN-71842 shipped? Bought a gaming headset on Monday.\n\nCheers, Hannah",
     None, "Hi Hannah, we're checking order CN-71842 and will send dispatch details within 24 hours."),
    ("ORD-STATUS-INQUIRY", False, "dispatch", "hi just wondering when my smartwatch gets dispatched, order CN-60219, paid 2 days ago",
     None, "Hi there, we're checking order CN-60219 and will send dispatch details within 24 hours."),
    ("ORD-STATUS-INQUIRY", True, "Order CN-50331", "Ordered a tablet stand (CN-50331) three days ago. Any idea when it'll ship? It's a present for my mum's 60th on Saturday.\n\n- Imran",
     "time-sensitive: present for a 60th birthday on Saturday", "Hi Imran, we've marked this as urgent and are checking order CN-50331 now."),
    ("ORD-STATUS-INQUIRY", False, "status", "status of CN-88130?",
     None, "Hi there, we're checking order CN-88130 and will update you within 24 hours."),
    ("ORD-CANCEL-REQUEST", False, "Stop my order", "Changed my mind on the wireless mouse, order CN-44120. Can you stop it before it goes out?\n\nThanks, Leo",
     "cancellation must be processed before dispatch", "Hi Leo, we've received your cancellation request for CN-44120 and will confirm within 2 hours."),
    ("ORD-CANCEL-REQUEST", False, "duplicate order", "pls cancel CN-38877, ordered 2 of the same thing by accident",
     "cancellation must be processed before dispatch", "Hi there, we've received your cancellation request for CN-38877 and will confirm within 2 hours."),
    ("ORD-MISSING-ITEM", False, "Half my order", "Box for CN-29904 turned up with the SSD drive but no charging dock, which was the other half of the order.\n\nRegards,\nGrace",
     "part of a delivered order is missing", "Hi Grace, sorry the charging dock was missing. We'll ship it or refund it within 48 hours."),
    ("ORD-MISSING-ITEM", False, "only got one", "only 1 of the 2 gaming headsets came in my parcel (CN-51730)",
     "part of a delivered order is missing", "Hi there, sorry an item was missing from CN-51730. We'll ship it or refund it within 48 hours."),
    ("ORD-WRONG-ITEM", False, "Not my order", "Ordered a black smartwatch strap, got a pink one. CN-67015. Not what I paid for.\n\nDaniel",
     "wrong item delivered", "Hi Daniel, sorry for the mix-up. We'll send a return label and ship the black strap right away."),
    ("ORD-WRONG-ITEM", False, "wrong thing sent", "you sent me a tablet stand instead of the laptop riser I ordered (CN-30458)",
     "wrong item delivered", "Hi there, sorry for the mix-up. We'll send a return label and ship the laptop riser right away."),
    ("SHIP-DELAY", False, "Running late", "CN-82206 was meant to arrive last Thursday, tracking says still in transit. 4 days late now.\n\nOlivia",
     "past the expected delivery date", "Hi Olivia, sorry CN-82206 is late. We've contacted the courier and will update you within 4 hours."),
    ("SHIP-DELAY", False, "where is my headset", "delivery estimate for my gaming headset was the 3rd, today is the 8th. tracking keeps saying out for delivery. order CN-47391",
     "past the expected delivery date", "Hi there, sorry CN-47391 is late. We've contacted the courier and will update you within 4 hours."),
    ("SHIP-LOST", False, "Gone missing", "Tracking for CN-15529 hasn't changed in two weeks. It just says 'departed facility'. I think it's gone.\n\nMarcus",
     "tracking has not moved for 14 days", "Hi Marcus, we're treating CN-15529 as lost and will send a replacement or refund within 24 hours."),
    ("SHIP-LOST", False, "stuck parcel", "my parcel (CN-90012) has been sitting at the same depot for 11 days, nobody can tell me where it is",
     "tracking has not moved for 11 days", "Hi there, we're treating CN-90012 as lost and will send a replacement or refund within 24 hours."),
    ("SHIP-LOST", False, "THIRD EMAIL", "This is the THIRD time I'm writing. Order CN-19976 tracking frozen for 15 days. Where is my stuff?!",
     "tracking has not moved for 15 days", "Hi there, we're sorry for the wait. We're treating CN-19976 as lost and will send a replacement or refund within 24 hours."),
    ("SHIP-DAMAGED", False, "Smashed screen", "The smartwatch screen was shattered when I opened the parcel, box had a big dent. CN-23345.\n\nIsla",
     "item damaged in transit", "Hi Isla, sorry your smartwatch arrived damaged. Please send a photo and we'll replace or refund it within 24 hours."),
    ("SHIP-DAMAGED", False, "soaked parcel", "SSD arrived with the casing snapped, outer packaging was soaked and torn (CN-72418)",
     "item damaged in transit", "Hi there, sorry your SSD arrived damaged. Please send a photo and we'll replace or refund it within 24 hours."),
    ("SHIP-ADDRESS-CHANGE", False, "Redirect order", "Just noticed order CN-58801 is going to my old flat. Can it be redirected to 22 Elm Road before dispatch?\n\nKofi",
     "address must be changed before dispatch", "Hi Kofi, we'll update CN-58801 to 22 Elm Road as long as it hasn't been dispatched."),
    ("SHIP-ADDRESS-CHANGE", False, "postcode typo", "typo in my postcode on CN-61147, can you fix it please, hasnt shipped yet",
     "address must be changed before dispatch", "Hi there, please reply with the correct postcode and we'll update CN-61147 before dispatch."),
    ("PAY-REFUND-REQUEST", False, "No money back", "Sent the wireless mouse back 12 days ago, return was signed for, still no money back. Order CN-34290, $39.99.\n\nElla",
     "refund overdue after return", "Hi Ella, we've located your return for CN-34290. The refund will be processed within 3-5 business days."),
    ("PAY-REFUND-REQUEST", False, "refund?", "when do i get my refund for the headset i returned, CN-77650",
     "refund overdue after return", "Hi there, we've located your return for CN-77650. The refund will be processed within 3-5 business days."),
    ("PAY-DOUBLE-CHARGE", False, "Two payments", "My bank shows two payments of $129.00 to CartNest for the same order CN-41186. Please fix.\n\nNoah",
     "customer charged twice", "Hi Noah, we can see the duplicate charge on CN-41186 and are reversing it now."),
    ("PAY-DOUBLE-CHARGE", False, "!!!", "you took the money twice for CN-26003!!",
     "customer charged twice", "Hi there, we can see the duplicate charge on CN-26003 and are reversing it now."),
    ("PAY-DECLINE", False, "Checkout error", "Checkout keeps saying 'transaction could not be completed' when I try to buy the smartwatch. Card is valid.\n\nFreya",
     None, "Hi Freya, sorry about the checkout trouble. Please try another card or browser and our billing team will help if it still fails."),
    ("PAY-DECLINE", False, "visa rejected", "my visa gets rejected at checkout every time, tried 3 times",
     None, "Hi there, sorry about the checkout trouble. Please try another card or browser and our billing team will help if it still fails."),
    ("PAY-PROMO-ISSUE", False, "Expired code?", "The WELCOME5 code from your newsletter says expired but the email says it's valid till end of month.\n\nArjun",
     None, "Hi Arjun, we'll check WELCOME5 and apply the discount manually if it's valid."),
    ("PAY-PROMO-ISSUE", False, "forgot code", "forgot to add my discount code before paying for CN-53390, can you still apply it?",
     None, "Hi there, send us the code and we'll apply it to CN-53390 if it's valid."),
    ("PAY-PROMO-ISSUE", True, "Code not working", "BDAY10 won't work and I need to order the smartwatch today, it's a gift for my wife's birthday tomorrow.\n\nTheo",
     "time-sensitive: gift for a birthday tomorrow", "Hi Theo, we've marked this as urgent and will apply BDAY10 manually right away if it's valid."),
    ("ACC-LOGIN-ISSUE", False, "Sign in error", "Every time I sign in it says 'something went wrong' and kicks me back to the home page.\n\nMatteo",
     "customer cannot access their account", "Hi Matteo, sorry you can't sign in. We'll restore access within 2 hours."),
    ("ACC-LOGIN-ISSUE", False, "locked", "account locked after too many attempts, how do I get back in",
     "customer cannot access their account", "Hi there, sorry you're locked out. We'll restore access within 2 hours."),
    ("ACC-LOGIN-ISSUE", True, "Urgent login", "Can't log in to track my order and the item is for my son's graduation this Friday. Please hurry.\n\nLayla",
     "customer cannot access their account; needed for a graduation this Friday", "Hi Layla, we've marked this as urgent and will restore access within 2 hours."),
    ("ACC-PASSWORD-RESET", False, "No reset email", "Forgot my password and the reset email isn't showing up anywhere, even junk.\n\nHana",
     None, "Hi Hana, we've sent a new reset link. It's valid for 30 minutes."),
    ("ACC-PASSWORD-RESET", False, "invalid token", "reset link says invalid token when i click it",
     None, "Hi there, we've sent a new reset link. It's valid for 30 minutes."),
    ("ACC-DATA-DELETE", False, "Close account", "Please close my CartNest account and erase my details. I don't want any more marketing either.\n\nVictor",
     None, "Hi Victor, we'll complete your deletion request within 7 business days and email you a confirmation."),
    ("ACC-DATA-DELETE", False, "done", "remove all my data, i'm done with this site",
     None, "Hi there, we'll complete your deletion request within 7 business days and email you a confirmation."),
    ("PROD-DEFECTIVE", False, "Earcup dead", "The gaming headset's left earcup cut out after a week. Order CN-48812. Wires look fine.\n\nRuby",
     "product not working", "Hi Ruby, sorry your headset isn't working. We'll arrange a replacement or refund for CN-48812."),
    ("PROD-DEFECTIVE", False, "battery", "smartwatch wont hold charge more than 2 hours, brand new, CN-36675",
     "product not working", "Hi there, sorry your smartwatch isn't working properly. We'll arrange a replacement or refund for CN-36675."),
    ("PROD-DEFECTIVE", True, "Mouse broken", "The wireless mouse stopped clicking. I have a client pitch on Monday and need a working one. CN-62290",
     "product not working; needed for a client pitch on Monday", "Hi there, we've marked this as urgent and will arrange a replacement for CN-62290 right away."),
    ("PROD-INQUIRY", False, "In the box?", "Does the SSD drive come with a USB-C cable in the box or do I need to buy one?\n\nFelix",
     None, "Hi Felix, our product team will confirm what's in the box within a few hours."),
    ("PROD-INQUIRY", False, "ps5", "is the gaming headset compatible with PS5?",
     None, "Hi there, our product team will confirm PS5 compatibility within a few hours."),
]
TEST_ONLY_TERMS = ["gaming headset", "smartwatch", "tablet stand", "wireless mouse", "SSD", "charging dock",
                   "laptop riser", "WELCOME5", "BDAY10"]


def generate_test():
    return [make_row(intent, subject, body, event, urgency, reply)
            for intent, event, subject, body, urgency, reply in TEST_CASES]


def validate(train, val, test):
    train_text = {r["prompt"][1]["content"] for r in train + val}
    for split_name, rows in (("train", train), ("validation", val), ("test", test)):
        for r in rows:
            answer = json.loads(r["completion"][0]["content"])
            assert INTENT_TO_DEPARTMENT[answer["intent_code"]] == answer["department"], r
            assert (answer["priority"] == "P3") == (answer["urgency_reason"] is None), r
            assert "—" not in json.dumps(r, ensure_ascii=False), f"em dash in {split_name}"
    for r in test:
        assert r["prompt"][1]["content"] not in train_text, "test ticket leaked into training"
    for term in TEST_ONLY_TERMS:
        assert not any(term in t for t in train_text), f"test-only term '{term}' appears in training"
    assert {json.loads(r["completion"][0]["content"])["intent_code"] for r in test} == set(INTENT_TO_DEPARTMENT)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  {len(rows):>3} rows -> {path}")


def summarize(name, rows):
    answers = [json.loads(r["completion"][0]["content"]) for r in rows]
    print(f"\n{name}: priorities {dict(sorted(Counter(a['priority'] for a in answers).items()))}")
    for code, n in sorted(Counter(a["intent_code"] for a in answers).items()):
        print(f"  {code:<22} {n}")


if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    rows = generate_train_val()
    train, val = rows[:200], rows[200:225]
    test = generate_test()
    validate(train, val, test)

    write_jsonl(os.path.join(out_dir, "train.jsonl"), train)
    write_jsonl(os.path.join(out_dir, "validation.jsonl"), val)
    write_jsonl(os.path.join(out_dir, "test.jsonl"), test)
    summarize("train", train)
    summarize("test", test)
