"""The ticket schema: what the model must extract from a customer's message.

A computer/printer/CCTV repair shop in Islamabad-Rawalpindi gets messages on WhatsApp in
Roman Urdu, Urdu script, English, or a mix. Each message becomes one JSON ticket with these
keys, always in this order. Missing information is null (or [] for issues).
"""

KEYS = ["name", "phone", "device", "brand", "model", "issues", "request", "urgency", "budget_pkr", "area"]

DEVICES = ["laptop", "desktop", "printer", "mobile", "tablet", "cctv", "ups", "monitor", "other"]

ISSUES = [
    "no_power",        # won't turn on
    "screen",          # broken / lines / black display
    "battery",         # drains fast, swollen
    "keyboard",        # keys not working
    "slow",            # slow, hangs
    "virus",           # virus, pop-ups
    "not_booting",     # Windows won't load, blue screen
    "overheating",
    "paper_jam",
    "print_quality",   # faded, streaks
    "ink_toner",       # refill / cartridge
    "wifi",            # no internet / wifi
    "data_recovery",
    "charging",        # won't charge, loose port
    "water_damage",
    "noise",           # loud fan / grinding
    "camera_offline",  # CCTV camera or DVR shows no video
    "other",
]

REQUESTS = ["repair", "purchase", "installation", "price_inquiry"]
URGENCY = ["low", "normal", "high"]

SYSTEM_PROMPT = (
    "You turn a repair-shop customer's message (Roman Urdu, Urdu, English or mixed) into a JSON ticket. "
    "Return only JSON with exactly these keys in this order: "
    '"name" (string or null), "phone" (11 digits starting 03, or null), '
    f'"device" (one of {DEVICES}), "brand" (string or null), "model" (string or null), '
    f'"issues" (list, values from {ISSUES}), "request" (one of {REQUESTS}), '
    f'"urgency" (one of {URGENCY}; "normal" unless the customer says it is urgent or not urgent), '
    '"budget_pkr" (integer rupees or null), "area" (string or null).'
)


def blank() -> dict:
    return {k: ([] if k == "issues" else None) for k in KEYS}
