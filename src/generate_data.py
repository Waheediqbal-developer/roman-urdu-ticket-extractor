"""Synthetic training data: realistic repair-shop messages with exact JSON labels.

Every example starts as a ticket record (the label) and is then written out as a customer
message in Roman Urdu, Urdu script, English or a mix, with shuffled clause order, optional
greetings, WhatsApp-style typos, many ways of writing prices ("15k", "15 hazar", "Rs 15,000",
"1.2 lakh") and phone numbers ("+92 300 1234567", "0300-1234567"). Because the message is
generated from the record, the label is always correct.

The test set is NOT made here: it is hand-written (data/test.jsonl) so the evaluation measures
whether the model generalises beyond these templates.

Usage: python src/generate_data.py --n 3000 --seed 7
"""
import argparse
import json
import random
from pathlib import Path

from schema import ISSUES, KEYS, SYSTEM_PROMPT, blank

# ---------------------------------------------------------------- vocab
DEVICE_WORDS = {
    "laptop": {"ru": ["laptop", "laptop", "lap top", "laptap"], "en": ["laptop", "notebook"], "ur": ["لیپ ٹاپ"]},
    "desktop": {"ru": ["computer", "PC", "system", "CPU"], "en": ["desktop", "computer", "PC"], "ur": ["کمپیوٹر"]},
    "printer": {"ru": ["printer", "printr"], "en": ["printer"], "ur": ["پرنٹر"]},
    "mobile": {"ru": ["mobile", "phone", "mobile phone"], "en": ["phone", "mobile"], "ur": ["موبائل"]},
    "tablet": {"ru": ["tablet", "tab"], "en": ["tablet"], "ur": ["ٹیبلٹ"]},
    "cctv": {"ru": ["CCTV camera", "camera", "CCTV", "DVR"], "en": ["CCTV camera", "CCTV system", "security camera"], "ur": ["سی سی ٹی وی کیمرہ"]},
    "ups": {"ru": ["UPS"], "en": ["UPS"], "ur": ["یو پی ایس"]},
    "monitor": {"ru": ["monitor", "LCD"], "en": ["monitor"], "ur": ["مانیٹر"]},
    "other": {"ru": ["scanner", "router", "projector"], "en": ["scanner", "router", "projector"], "ur": ["سکینر"]},
}

BRANDS = {
    "laptop": {"HP": ["EliteBook 840 G5", "ProBook 450 G7", "Pavilion 15", "EliteBook 8470p"], "Dell": ["Latitude 5490", "Inspiron 3542", "Latitude E7450", "Vostro 3500"],
               "Lenovo": ["ThinkPad T480", "IdeaPad 3", "ThinkPad X260"], "Acer": ["Aspire 5", "Aspire E15"], "Asus": ["VivoBook 15", "ROG Strix G15"],
               "Apple": ["MacBook Air M1", "MacBook Pro 2017"], "Toshiba": ["Satellite C55"]},
    "desktop": {"HP": ["ProDesk 600 G3", "Compaq 8200"], "Dell": ["OptiPlex 7010", "OptiPlex 3020"], "Lenovo": ["ThinkCentre M73"]},
    "printer": {"HP": ["LaserJet P1102", "LaserJet M404dn", "DeskJet 2130"], "Canon": ["LBP 2900", "imageCLASS MF3010", "Pixma G2010"],
                "Epson": ["L3110", "L805", "L120"], "Brother": ["HL-L2321D", "DCP-T420W"]},
    "mobile": {"Samsung": ["Galaxy A52", "Galaxy S21"], "Infinix": ["Hot 30", "Note 12"], "Tecno": ["Spark 10", "Camon 20"], "Xiaomi": ["Redmi Note 10", "Redmi 12"],
               "Vivo": ["Y21", "Y33s"], "Oppo": ["A57", "Reno 8"], "Apple": ["iPhone 11", "iPhone 13"]},
    "tablet": {"Samsung": ["Galaxy Tab A7"], "Apple": ["iPad 9th gen"], "Lenovo": ["Tab M10"]},
    "cctv": {"Hikvision": ["DS-7208 DVR", "2MP dome"], "Dahua": ["XVR5108", "4MP bullet"]},
    "ups": {"Homage": ["1000VA"], "APC": ["Back-UPS 650"], "Inverex": ["Veyron 1.2kW"]},
    "monitor": {"Samsung": ["24 inch"], "Dell": ["P2219H"], "LG": ["22MK400"], "HP": ["V22"]},
    "other": {},
}

# model names that identify their brand on their own
DISTINCTIVE_MODELS = ["EliteBook", "ProBook", "Pavilion", "Latitude", "Inspiron", "Vostro", "ThinkPad", "IdeaPad", "Aspire", "VivoBook", "ROG",
                      "MacBook", "OptiPlex", "ProDesk", "ThinkCentre", "LaserJet", "DeskJet", "Pixma", "imageCLASS", "Galaxy", "Redmi", "iPhone", "iPad",
                      "Camon", "Spark", "Reno", "Back-UPS"]

# which issues make sense for which device
DEVICE_ISSUES = {
    "laptop": ["no_power", "screen", "battery", "keyboard", "slow", "virus", "not_booting", "overheating", "wifi", "data_recovery", "charging", "water_damage", "noise"],
    "desktop": ["no_power", "slow", "virus", "not_booting", "overheating", "wifi", "data_recovery", "noise"],
    "printer": ["no_power", "paper_jam", "print_quality", "ink_toner", "wifi", "noise"],
    "mobile": ["no_power", "screen", "battery", "slow", "charging", "water_damage", "data_recovery"],
    "tablet": ["no_power", "screen", "battery", "slow", "charging"],
    "cctv": ["camera_offline", "no_power", "data_recovery"],
    "ups": ["no_power", "battery", "noise"],
    "monitor": ["no_power", "screen"],
    "other": ["other", "no_power"],
}

ISSUE_TEXT = {
    "no_power": {"ru": ["on nahi ho raha", "bilkul start nahi hota", "power nahi aa rahi", "band pada hai, on hi nahi hota"], "en": ["won't turn on", "is completely dead", "doesn't power on"], "ur": ["آن نہیں ہو رہا", "بالکل چل نہیں رہا"]},
    "screen": {"ru": ["screen kharab hai", "display par lines aa rahi hain", "screen toot gayi hai", "display black ho gaya hai"], "en": ["the screen is cracked", "has lines on the display", "the display is black"], "ur": ["سکرین خراب ہے", "ڈسپلے پر لائنیں آ رہی ہیں"]},
    "battery": {"ru": ["battery jaldi khatam ho jati hai", "battery backup bilkul nahi hai", "battery phool gayi hai"], "en": ["the battery drains fast", "battery doesn't hold charge", "the battery is swollen"], "ur": ["بیٹری جلدی ختم ہو جاتی ہے"]},
    "keyboard": {"ru": ["keyboard ke kuch buttons kaam nahi kar rahe", "keys nahi chal rahi"], "en": ["some keyboard keys don't work", "the keyboard stopped working"], "ur": ["کی بورڈ کام نہیں کر رہا"]},
    "slow": {"ru": ["bohat slow chal raha hai", "hang hota rehta hai", "atak atak ke chalta hai"], "en": ["is very slow", "keeps hanging", "freezes a lot"], "ur": ["بہت سلو چل رہا ہے"]},
    "virus": {"ru": ["virus aa gaya hai", "ajeeb ads aur popups aa rahe hain"], "en": ["has a virus", "shows pop-up ads all the time"], "ur": ["وائرس آ گیا ہے"]},
    "not_booting": {"ru": ["windows load nahi hoti", "blue screen aa jati hai", "logo pe atak jata hai"], "en": ["Windows won't load", "gets a blue screen", "gets stuck on the logo"], "ur": ["ونڈوز لوڈ نہیں ہوتی"]},
    "overheating": {"ru": ["bohat garam ho jata hai", "heat ho ke band ho jata hai"], "en": ["overheats", "gets very hot and shuts down"], "ur": ["بہت گرم ہو جاتا ہے"]},
    "paper_jam": {"ru": ["paper phans jata hai", "kaghaz atak jata hai"], "en": ["keeps jamming paper", "has a paper jam"], "ur": ["کاغذ پھنس جاتا ہے"]},
    "print_quality": {"ru": ["print dhundla aata hai", "print pe lines aati hain", "print bohat halka aata hai"], "en": ["prints are faded", "prints have streaks", "print quality is bad"], "ur": ["پرنٹ دھندلا آتا ہے"]},
    "ink_toner": {"ru": ["toner khatam ho gaya hai", "ink refill karwani hai", "cartridge change karna hai"], "en": ["needs a toner refill", "is out of ink", "needs a new cartridge"], "ur": ["ٹونر ختم ہو گیا ہے"]},
    "wifi": {"ru": ["wifi connect nahi hota", "internet nahi chalta"], "en": ["won't connect to wifi", "has no internet"], "ur": ["وائی فائی کنیکٹ نہیں ہوتا"]},
    "data_recovery": {"ru": ["data recover karwana hai", "hard disk se files nikalni hain", "photos delete ho gayi hain wapas chahiye"], "en": ["I need my data recovered", "need files recovered from the hard disk"], "ur": ["ڈیٹا ریکور کروانا ہے"]},
    "charging": {"ru": ["charge nahi hota", "charging port dheela hai", "charger lagao to charge nahi hota"], "en": ["won't charge", "the charging port is loose"], "ur": ["چارج نہیں ہوتا"]},
    "water_damage": {"ru": ["is par pani gir gaya tha", "chai gir gayi thi"], "en": ["got water spilled on it", "had tea spilled on it"], "ur": ["اس پر پانی گر گیا تھا"]},
    "noise": {"ru": ["bohat awaz karta hai", "fan ki tez awaz aati hai"], "en": ["makes a loud noise", "the fan is very loud"], "ur": ["بہت آواز کرتا ہے"]},
    "camera_offline": {"ru": ["camera offline dikha raha hai", "DVR pe video nahi aa rahi", "2 camera band ho gaye hain"], "en": ["cameras show offline", "no video on the DVR"], "ur": ["کیمرہ آف لائن دکھا رہا ہے"]},
    "other": {"ru": ["kuch masla hai", "theek kaam nahi kar raha"], "en": ["isn't working properly", "has a problem"], "ur": ["ٹھیک کام نہیں کر رہا"]},
}

NAMES = ["Ahmed", "Ali", "Bilal", "Usman", "Hamza", "Zain", "Faisal", "Imran", "Kashif", "Asad", "Saad", "Hassan", "Waqas", "Junaid", "Tariq",
         "Sana", "Ayesha", "Fatima", "Hira", "Maryam", "Zara", "Nida", "Rabia", "Amna", "Saima", "Iqra", "Mehwish", "Sadia",
         "Muhammad Arif", "Rizwan Khan", "Nadeem Abbasi", "Sajid Mehmood", "Uzma Bibi", "Raja Naveed", "Shahid Iqbal"]
NAMES_UR = ["احمد", "علی", "بلال", "عثمان", "حمزہ", "فیصل", "عمران", "ثنا", "عائشہ", "فاطمہ", "مریم", "ندا"]
AREAS = ["G-11", "G-9", "F-10", "F-7", "I-8", "E-11", "Blue Area", "Saddar", "Satellite Town", "Bahria Town", "DHA Phase 2", "Chaklala",
         "PWD", "Gulberg Greens", "Westridge", "Committee Chowk", "Commercial Market", "Tench Bhatta", "Peshawar Road", "Adiala Road", "Banigala", "Tarnol"]

GREET = {"ru": ["Assalam o alaikum", "AoA", "Salam", "Hello bhai", "Sir g"], "en": ["Hi", "Hello", "Good morning", "Hi there"], "ur": ["السلام علیکم"]}
NAME_T = {"ru": ["Mera naam {n} hai", "{n} bol raha hoon", "main {n}"], "en": ["This is {n}", "I am {n}", "{n} here"], "ur": ["میرا نام {n} ہے"]}
SIGN_T = {"ru": ["- {n}", "{n}"], "en": ["Regards, {n}", "Thanks, {n}"], "ur": ["{n}"]}
PHONE_T = {"ru": ["mera number {p} hai", "{p} pe call kar dein", "whatsapp {p}", "contact {p}"], "en": ["call me at {p}", "my number is {p}", "WhatsApp: {p}"], "ur": ["میرا نمبر {p} ہے"]}
AREA_T = {"ru": ["{a} se hoon", "{a} mein rehta hoon", "pickup {a} se ho jaye ga?", "{a} mein hai"], "en": ["I'm in {a}", "pickup from {a} please", "located in {a}"], "ur": ["{a} سے ہوں"]}
BUDGET_T = {"ru": ["budget {b} hai", "{b} tak", "{b} se zyada nahi", "zyada se zyada {b}"], "en": ["budget is {b}", "under {b}", "max {b}"], "ur": ["بجٹ {b} ہے"]}
URG_HIGH = {"ru": ["urgent hai", "jaldi chahiye", "aaj hi chahiye", "kal subah tak chahiye please", "bohat zaroori hai"], "en": ["it's urgent", "need it ASAP", "need it back today"], "ur": ["جلدی چاہیے", "بہت ضروری ہے"]}
URG_LOW = {"ru": ["koi jaldi nahi", "araam se kar dein", "agle hafte bhi chalega"], "en": ["no rush", "whenever you have time"], "ur": ["کوئی جلدی نہیں"]}

REQ_T = {
    "repair": {"ru": ["theek karwana hai", "repair karna hai", "check karwa dein", "dekh lein please"], "en": ["can you fix it?", "need it repaired", "please check it"], "ur": ["ٹھیک کروانا ہے"]},
    "price_inquiry": {"ru": ["kitne paise lagenge?", "kitna kharcha aaye ga?", "rate kya hai?"], "en": ["how much will it cost?", "what's the price to fix it?"], "ur": ["کتنے پیسے لگیں گے؟"]},
    "purchase": {"ru": ["naya {d} lena hai", "{d} khareedna hai", "koi acha {d} bata dein"], "en": ["I want to buy a {d}", "looking for a new {d}"], "ur": ["نیا {d} لینا ہے"]},
    "installation": {"ru": ["{d} lagwana hai", "{d} install karwana hai", "{d} ka setup karwana hai"], "en": ["need a {d} installed", "want to get a {d} set up"], "ur": ["{d} لگوانا ہے"]},
}
TYPOS = {"hai": ["he", "hy", "h"], "nahi": ["nai", "nhi", "nahin"], "please": ["plz", "pls"], "kar": ["kr"], "raha": ["rha"], "rahi": ["rhi"],
         "bohat": ["bht", "bohot"], "kya": ["kia"], "mein": ["me", "main"], "hain": ["hn"], "chahiye": ["chahye", "chaiye"]}


def phone_number(rng):
    digits = "03" + str(rng.choice([0, 1, 2, 3, 4])) + "".join(str(rng.randint(0, 9)) for _ in range(8))
    a, b = digits[:4], digits[4:]
    fmt = rng.choice([digits, f"{a}-{b}", f"{a} {b}", f"+92 {digits[1:4]} {b}", f"+92{digits[1:]}", f"92-{digits[1:4]}-{b}"])
    return digits, fmt


def money(rng, lang):
    k = rng.choice([3, 5, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 120, 150, 180, 250])
    v = k * 1000
    if lang == "ur":
        return v, rng.choice([f"{k} ہزار", f"{v} روپے"])
    forms = [f"{k}k", f"{k} k", f"{v:,}", f"{v}", f"Rs {v:,}", f"Rs. {v}", f"PKR {v}"]
    if lang == "ru":
        forms += [f"{k} hazar", f"{k} hazaar", f"{k} hazar rupay"]
    if v >= 100000 and v % 10000 == 0:
        lakh = v / 100000
        forms.append(f"{lakh:g} lakh")
    return v, rng.choice(forms)


def typo(text, rng, p=0.35):
    return " ".join(rng.choice(TYPOS[w]) if w in TYPOS and rng.random() < p else w for w in text.split(" "))


def make_example(rng):
    lang = rng.choices(["ru", "en", "ur", "mix"], [0.5, 0.2, 0.12, 0.18])[0]
    base = "ru" if lang == "mix" else lang
    t = blank()
    t["request"] = rng.choices(["repair", "price_inquiry", "purchase", "installation"], [0.58, 0.16, 0.13, 0.13])[0]
    if t["request"] == "purchase":
        t["device"] = rng.choice(["laptop", "laptop", "desktop", "printer", "ups", "monitor", "mobile", "cctv"])
    elif t["request"] == "installation":
        t["device"] = rng.choice(["cctv", "cctv", "cctv", "printer", "ups", "desktop"])
    else:
        t["device"] = rng.choices(list(DEVICE_ISSUES), [0.32, 0.12, 0.2, 0.12, 0.04, 0.08, 0.05, 0.04, 0.03])[0]
    dev = t["device"]
    if t["request"] in ("repair", "price_inquiry"):
        t["issues"] = sorted(rng.sample(DEVICE_ISSUES[dev], k=min(len(DEVICE_ISSUES[dev]), rng.choice([1, 1, 1, 2]))), key=ISSUES.index)
    if BRANDS[dev] and rng.random() < 0.65:
        t["brand"] = rng.choice(list(BRANDS[dev]))
        if rng.random() < 0.45:
            t["model"] = rng.choice(BRANDS[dev][t["brand"]])
    if rng.random() < 0.42:
        t["name"] = rng.choice(NAMES_UR if base == "ur" and rng.random() < 0.6 else NAMES)
    if rng.random() < 0.4:
        t["phone"], phone_txt = phone_number(rng)
    if rng.random() < 0.35:
        t["area"] = rng.choice(AREAS)
    p_budget = {"purchase": 0.8, "installation": 0.4, "repair": 0.12, "price_inquiry": 0.1}[t["request"]]
    if rng.random() < p_budget:
        t["budget_pkr"], budget_txt = money(rng, base)
    t["urgency"] = rng.choices(["normal", "high", "low"], [0.68, 0.22, 0.1])[0]

    # ---- write the message
    dw = rng.choice(DEVICE_WORDS[dev][base])
    brand_txt = (t["brand"] if rng.random() < 0.8 else t["brand"].lower()) if t["brand"] else None
    # customers often name only a distinctive model ("ThinkPad T480", "iPhone 11"); the brand is still known
    if t["model"] and any(t["model"].startswith(m) for m in DISTINCTIVE_MODELS) and rng.random() < 0.3:
        brand_txt = None
    thing = " ".join(x for x in [brand_txt, t["model"], dw] if x) if base != "ur" else " ".join(x for x in [brand_txt, t["model"], dw] if x)
    if t["request"] in ("purchase", "installation"):
        if dev == "cctv" and t["request"] == "installation" and base == "ru" and rng.random() < 0.5:
            core = f"{rng.choice([2, 4, 6, 8])} {thing} lagwane hain"
        else:
            core = rng.choice(REQ_T[t["request"]][base]).format(d=thing)
    else:
        lang_issue = "en" if lang == "mix" and rng.random() < 0.6 else base
        issue_txt = " aur " if base == "ru" else (" and " if base == "en" else " اور ")
        issue_txt = issue_txt.join(rng.choice(ISSUE_TEXT[i][lang_issue]) for i in t["issues"])
        if base == "ru":
            subj = rng.choice([f"mera {thing}", f"hamara {thing}", f"{thing}"])
        elif base == "en":
            subj = rng.choice([f"my {thing}", f"our office {thing}", f"the {thing}"])
        else:
            subj = f"میرا {thing}"
        core = f"{subj} {issue_txt}"
        tail = rng.choice(REQ_T[t["request"]][base])
        core = f"{core}, {tail}" if rng.random() < 0.85 or t["request"] == "price_inquiry" else core

    parts = [core]
    if t["budget_pkr"] is not None:
        parts.append(rng.choice(BUDGET_T[base]).format(b=budget_txt))
    if t["urgency"] == "high":
        parts.append(rng.choice(URG_HIGH[base] + (URG_HIGH["en"] if lang == "mix" else [])))
    elif t["urgency"] == "low":
        parts.append(rng.choice(URG_LOW[base]))
    if t["area"]:
        parts.append(rng.choice(AREA_T[base]).format(a=t["area"]))
    rng.shuffle(parts[1:]) if len(parts) > 2 else None
    extra = parts[1:]; rng.shuffle(extra); parts = [parts[0]] + extra
    if t["phone"]:
        parts.append(rng.choice(PHONE_T[base]).format(p=phone_txt))

    head = []
    if rng.random() < 0.5:
        head.append(rng.choice(GREET[base]))
    sign = None
    if t["name"]:
        if rng.random() < 0.7:
            head.append(rng.choice(NAME_T[base]).format(n=t["name"]))
        else:
            sign = rng.choice(SIGN_T[base]).format(n=t["name"])
    sep = rng.choice([". ", ", ", " ", "\n"]) if base != "ur" else rng.choice(["۔ ", "، ", " "])
    text = sep.join(head + parts) + (("\n" if rng.random() < 0.5 else " ") + sign if sign else "")
    if base != "ur":
        if base == "ru":
            text = typo(text, rng)
        if rng.random() < 0.3:
            text = text.lower()
        if rng.random() < 0.15:
            text += rng.choice([" 🙏", " 😢", " thanks", " shukriya", "??"])
    return {"text": text, "label": {k: t[k] for k in KEYS}, "lang": lang}


def to_chat(ex):
    return {"messages": [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ex["text"]},
        {"role": "assistant", "content": json.dumps(ex["label"], ensure_ascii=False)},
    ]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    seen, rows = set(), []
    while len(rows) < a.n + a.val:
        ex = make_example(rng)
        if ex["text"] in seen:
            continue
        seen.add(ex["text"]); rows.append(ex)
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    for name, part in [("train", rows[: a.n]), ("val", rows[a.n:])]:
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for ex in part:
                f.write(json.dumps({**to_chat(ex), "label": ex["label"], "lang": ex["lang"]}, ensure_ascii=False) + "\n")
    print(f"wrote {a.n} train and {a.val} val examples to {out}")
