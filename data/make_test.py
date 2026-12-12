"""Hand-written test set (100 messages), labelled by hand.

Written independently of the training templates: different phrasings, slang, numbers in
words, implied urgency, Urdu script, typos, and messages that leave fields out. A model that
only memorised the generator's templates will do worse here, which is the point.
Run: python data/make_test.py  -> data/test.jsonl
"""
import json
from pathlib import Path

N = None


def T(text, device, request, issues=(), name=N, phone=N, brand=N, model=N, urgency="normal", budget=N, area=N):
    return {"text": text, "label": {"name": name, "phone": phone, "device": device, "brand": brand, "model": model,
                                    "issues": list(issues), "request": request, "urgency": urgency, "budget_pkr": budget, "area": area}}


CASES = [
    T("bhai mera laptop subah se on hi nahi ho raha. kal presentation hai, aaj shaam tak ho sakta hai?", "laptop", "repair", ["no_power"], urgency="high"),
    T("Salam. HP printer se print pe kaali lakeeren aa rahi hain. kitna kharcha hoga theek karne ka", "printer", "price_inquiry", ["print_quality"], brand="HP"),
    T("Need 4 cctv cameras for my shop in Saddar, budget around 60k. Call 0321-5558123", "cctv", "installation", phone="03215558123", budget=60000, area="Saddar"),
    T("dell latitude 5490 ki battery 20 min bhi nahi chalti. replace ho jaye gi?", "laptop", "repair", ["battery"], brand="Dell", model="Latitude 5490"),
    T("میرا کمپیوٹر بہت سلو ہو گیا ہے اور بار بار ہینگ ہوتا ہے۔ کب لے کر آؤں؟", "desktop", "repair", ["slow"]),
    T("Assalam o alaikum, Fatima here. My MacBook Air M1 fell and the screen cracked. What will it cost?", "laptop", "price_inquiry", ["screen"], name="Fatima", brand="Apple", model="MacBook Air M1"),
    T("canon lbp 2900 mein kaghaz phans jata hai har dafa. G-10 me hoon. 0333 7845120", "printer", "repair", ["paper_jam"], brand="Canon", model="LBP 2900", phone="03337845120", area="G-10"),
    T("koi acha sa second hand laptop chahiye students ke liye, pachees hazar tak", "laptop", "purchase", budget=25000),
    T("UPS beep beep kar raha hai aur backup 5 minute bhi nahi deta", "ups", "repair", ["battery", "noise"]),
    T("My son spilled juice on the keyboard of our lenovo thinkpad, some keys are dead now", "laptop", "repair", ["keyboard", "water_damage"], brand="Lenovo", model="ThinkPad"),
    T("Sir DVR pe 2 cameras ki video nahi aa rahi, baqi chal rahe hain. Bahria Town phase 4.", "cctv", "repair", ["camera_offline"], area="Bahria Town phase 4"),
    T("toner refill kitne ka hai HP LaserJet M404dn ka?", "printer", "price_inquiry", ["ink_toner"], brand="HP", model="LaserJet M404dn"),
    T("Pc start hota hai magar windows pe blue screen aa jati hai. data bhi important hai us me", "desktop", "repair", ["not_booting", "data_recovery"]),
    T("i need a new printer for office, colour, under 45000. epson preferred", "printer", "purchase", brand="Epson", budget=45000),
    T("infinix hot 30 charge nahi ho raha, port shayad kharab hai", "mobile", "repair", ["charging"], brand="Infinix", model="Hot 30"),
    T("Office ke 3 computers mein virus hai, ads khud khul jate hain. jaldi aa jayen please, Blue Area", "desktop", "repair", ["virus"], urgency="high", area="Blue Area"),
    T("laptop garam bohot hota hai or fan ki awaz bhi tez hai. koi jaldi nahi weekend pe dekh lena", "laptop", "repair", ["overheating", "noise"], urgency="low"),
    T("Hi I'm Hassan. Looking to buy a gaming laptop, budget 2.5 lakh. Can you suggest?", "laptop", "purchase", name="Hassan", budget=250000),
    T("hard disk se purani photos nikalni hain, disk ab detect nahi hoti", "other", "repair", ["data_recovery"]),
    T("Monitor pe display nahi aata, power light jal rahi hai. Samsung 24 inch", "monitor", "repair", ["screen"], brand="Samsung", model="24 inch"),
    T("میرے پرنٹر کی سیاہی ختم ہو گئی ہے، ریفل کروانی ہے۔ ستلائٹ ٹاؤن", "printer", "repair", ["ink_toner"], area="ستلائٹ ٹاؤن"),
    T("ghar pe 2 camera lagwane hain mobile pe dekh sakoon. kitne ka padega? Westridge 3", "cctv", "installation", area="Westridge 3"),
    T("my wifi printer suddenly stopped connecting to the network, it prints by usb fine", "printer", "repair", ["wifi"]),
    T("Samsung tab a7 ki screen pe touch kaam nahi karta", "tablet", "repair", ["screen"], brand="Samsung", model="Tab A7"),
    T("bhai iPhone 11 pani me gir gaya tha ab on nahi ho raha. bohot urgent hai", "mobile", "repair", ["water_damage", "no_power"], brand="Apple", model="iPhone 11", urgency="high"),
    T("Good evening. Our office needs a UPS for 2 computers and a router. Budget Rs 30,000. - Nadia, F-11", "ups", "purchase", name="Nadia", budget=30000, area="F-11"),
    T("computer chalte chalte khud band ho jata hai, garam bhi bohat hota hai", "desktop", "repair", ["overheating"]),
    T("Epson L3110 ka print bilkul halka aa raha hai, head cleaning bhi ki", "printer", "repair", ["print_quality"], brand="Epson", model="L3110"),
    T("Asus VivoBook display flicker karta hai, kitne paise lagein ge", "laptop", "price_inquiry", ["screen"], brand="Asus", model="VivoBook"),
    T("Can someone come install a network printer at our office in I-9 tomorrow morning? Its urgent. 03005551234", "printer", "installation", phone="03005551234", urgency="high", area="I-9"),
    T("لیپ ٹاپ کی بیٹری پھول گئی ہے، نئی لگوانی ہے۔ ایچ پی کا ہے", "laptop", "repair", ["battery"], brand="ایچ پی"),
    T("Need a desktop for accounting work, 80 thousand max. Name: Rizwan, 0345 1122334", "desktop", "purchase", name="Rizwan", phone="03451122334", budget=80000),
    T("mobile slow ho gaya hai aur battery bhi jaldi drain hoti hai, vivo y21", "mobile", "repair", ["slow", "battery"], brand="Vivo", model="Y21"),
    T("CCTV ka DVR on nahi ho raha light off hai", "cctv", "repair", ["no_power"]),
    T("Projector ka bulb shayad gaya hai, picture nahi aa rahi", "other", "repair", ["other"]),
    T("printer kuch bhi print nahi karta, bas awaz karta hai aur paper atak jata hai", "printer", "repair", ["noise", "paper_jam"]),
    T("Hello, can you recover deleted files from a USB? It's not urgent. Thanks, Sana", "other", "repair", ["data_recovery"], name="Sana", urgency="low"),
    T("laptop ka charger lagao to charging nahi dikhata. dell inspiron 3542. Chaklala scheme 3", "laptop", "repair", ["charging"], brand="Dell", model="Inspiron 3542", area="Chaklala scheme 3"),
    T("Naya mobile lena hai camera acha ho 40 hazaar tak", "mobile", "purchase", budget=40000),
    T("mera pc ka keyboard aur mouse dono kaam nahi kar rahe", "desktop", "repair", ["keyboard"]),
    T("ہمیں دکان کے لیے چار کیمرے لگوانے ہیں۔ بجٹ پچاس ہزار۔ صدر راولپنڈی", "cctv", "installation", budget=50000, area="صدر راولپنڈی"),
    T("windows 11 install karni hai aur sab software bhi. kitne paise", "laptop", "price_inquiry", ["other"]),
    T("Laptop screen pe lines aa rahi hain or 1 side pe black spot hai. HP Pavilion. kal tak mil sakta hai? exam hai", "laptop", "repair", ["screen"], brand="HP", model="Pavilion", urgency="high"),
    T("brother printer setup karna hai naye laptop ke saath", "printer", "installation", brand="Brother"),
    T("APC ups 650 continuous beep, no backup at all. Commercial Market Rawalpindi", "ups", "repair", ["noise", "battery"], brand="APC", model="650", area="Commercial Market Rawalpindi"),
    T("bhai tecno spark 10 ki screen tooti hai original lagani hai rate batao", "mobile", "price_inquiry", ["screen"], brand="Tecno", model="Spark 10"),
    T("system restart pe atak jata hai, logo ke baad black screen. Usman, 0300-9988776", "desktop", "repair", ["not_booting"], name="Usman", phone="03009988776"),
    T("I want to buy a 22 inch LG monitor, budget 25k", "monitor", "purchase", brand="LG", model="22 inch", budget=25000),
    T("Our Hikvision cameras show offline on the app since yesterday's storm. Bahria phase 7", "cctv", "repair", ["camera_offline"], brand="Hikvision", area="Bahria phase 7"),
    T("laptop wifi se connect hi nahi hota, baqi sab theek hai", "laptop", "repair", ["wifi"]),
    T("Assalamualaikum. Ammi ka mobile on nahi ho raha. Oppo a57. jab time mile dekh lijiye", "mobile", "repair", ["no_power"], brand="Oppo", model="A57", urgency="low"),
    T("Apke paas HP EliteBook 840 G5 available hai? price kya hai", "laptop", "purchase", brand="HP", model="EliteBook 840 G5"),
    T("کمپیوٹر میں وائرس ہے اور فائلیں نہیں کھلتیں۔ علی", "desktop", "repair", ["virus"], name="علی"),
    T("ThinkPad T480 bohat heat hota hai aur fan shor karta hai, servicing karwani hai", "laptop", "repair", ["overheating", "noise"], brand="Lenovo", model="ThinkPad T480"),
    T("printer cartridge change karwana hai Canon Pixma G2010. Tench Bhatta. jaldi", "printer", "repair", ["ink_toner"], brand="Canon", model="Pixma G2010", area="Tench Bhatta", urgency="high"),
    T("hi, my dad's desktop is super slow and has popups everywhere. we're in E-11. call 0312 4455667", "desktop", "repair", ["slow", "virus"], phone="03124455667", area="E-11"),
    T("redmi note 10 me photos delete ho gayi hain wapis aa sakti hain?", "mobile", "repair", ["data_recovery"], brand="Xiaomi", model="Redmi Note 10"),
    T("UPS lagwana hai ghar ke liye, 1 fan 2 bulb, 35k tak. Gulberg Greens", "ups", "installation", budget=35000, area="Gulberg Greens"),
    T("Macbook pro charge nahi hota, magsafe pe light nahi jalti", "laptop", "repair", ["charging"], brand="Apple", model="MacBook Pro"),
    T("4mp dahua cameras 8 qty chahiye with installation, rate send karen. Raja, 0301-2233445", "cctv", "installation", name="Raja", phone="03012233445", brand="Dahua", model="4MP"),
    T("printer bilkul on nahi ho raha light bhi nahi jalti, HP DeskJet", "printer", "repair", ["no_power"], brand="HP", model="DeskJet"),
    T("Tablet ki battery phool gayi hai screen upar uth gayi hai", "tablet", "repair", ["battery"]),
    T("Office laptops ke liye 5 naye chahiye i5 10th gen, 70k per piece budget", "laptop", "purchase", budget=70000),
    T("pc me awaz bohot aati hai jaise kuch ghoom raha ho, aur slow bhi hai", "desktop", "repair", ["noise", "slow"]),
    T("ہارڈ ڈسک کریش ہو گئی ہے، ڈیٹا واپس چاہیے۔ بہت ضروری ہے", "other", "repair", ["data_recovery"], urgency="high"),
    T("Hello, I'm Ayesha from DHA 2. My Acer Aspire 5 keyboard has stopped typing some letters", "laptop", "repair", ["keyboard"], name="Ayesha", brand="Acer", model="Aspire 5", area="DHA 2"),
    T("LCD ki screen pe kuch nahi aata bas power ki light jalti hai", "monitor", "repair", ["screen"]),
    T("laptop ka display toot gaya hai ThinkPad X260 kitne ka lage ga screen change", "laptop", "price_inquiry", ["screen"], brand="Lenovo", model="ThinkPad X260"),
    T("dukan pe 6 camera lagwane hain DVR samet. budget 1 lakh. Peshawar road", "cctv", "installation", budget=100000, area="Peshawar road"),
    T("mobile pani me gira tha ab screen pe dhabbe hain", "mobile", "repair", ["water_damage", "screen"]),
    T("Hi, the Dell monitor on my desk randomly turns off. P2219H. no hurry", "monitor", "repair", ["no_power"], brand="Dell", model="P2219H", urgency="low"),
    T("naya printer chahiye jo scan bhi kare, budget bees hazar", "printer", "purchase", budget=20000),
    T("windows load nahi hoti, repair karna hai. Hamza, PWD", "desktop", "repair", ["not_booting"], name="Hamza", area="PWD"),
    T("samsung a52 bohot garam hota hai charging pe", "mobile", "repair", ["overheating"], brand="Samsung", model="A52"),
    T("I'd like a quote for repairing a laptop hinge and the screen behind it is also broken", "laptop", "price_inquiry", ["screen", "other"]),
    T("کیمرے آن لائن نہیں دکھا رہے، ڈی وی آر چیک کرنا ہے۔ نمبر 03214567890", "cctv", "repair", ["camera_offline"], phone="03214567890"),
    T("printer ka print tircha aur dhundla aata hai, Brother HL-L2321D", "printer", "repair", ["print_quality"], brand="Brother", model="HL-L2321D"),
    T("my laptop is fine but I need a new battery and charger, how much? Inspiron 15", "laptop", "price_inquiry", ["battery", "charging"], brand="Dell", model="Inspiron 15"),
    T("ghar k liye ek desktop chahiye bachon ki online classes k liye, 50k", "desktop", "purchase", budget=50000),
    T("Bhai jaan computer chalu karte hi 3 beep aati hain aur kuch nahi hota. Tarnol se", "desktop", "repair", ["no_power"], area="Tarnol"),
    T("plz call me 0346-7788990 regarding cctv repair, 1 camera ki picture nahi aa rahi", "cctv", "repair", ["camera_offline"], phone="03467788990"),
    T("Laptop slow hai, SSD dalwani hai. kitna kharcha? Lenovo IdeaPad 3", "laptop", "price_inquiry", ["slow"], brand="Lenovo", model="IdeaPad 3"),
    T("The office printer jams every few pages and the prints come out faded", "printer", "repair", ["paper_jam", "print_quality"]),
    T("mera tab on to hota hai magar charging nahi leta, lenovo tab m10", "tablet", "repair", ["charging"], brand="Lenovo", model="Tab M10"),
    T("Kya aap router install kar dete hain? Ghar F-6 me hai", "other", "installation", area="F-6"),
    T("ٹیبلٹ کی سکرین ٹوٹ گئی ہے، کتنے پیسے لگیں گے؟", "tablet", "price_inquiry", ["screen"]),
    T("Toshiba laptop ka hard disk kharab, data nikal do aur nayi SSD laga do. Shahid 0331-6677889", "laptop", "repair", ["data_recovery"], name="Shahid", brand="Toshiba", phone="03316677889"),
    T("CCTV system chahiye 4 camera wala ghar ke liye, kitne ka hoga total?", "cctv", "purchase"),
    T("mobile ka touch khud se chalne lagta hai, ghost touch. Infinix Note 12", "mobile", "repair", ["screen"], brand="Infinix", model="Note 12"),
    T("bhai dell optiplex 7010 on hota hai display nahi deta, ram check kar lena", "desktop", "repair", ["not_booting"], brand="Dell", model="OptiPlex 7010"),
    T("printer ka driver install karna hai naye pc me, koi aake kar de? Committee chowk", "printer", "installation", area="Committee chowk"),
    T("Hi, quick one: do you replace swollen batteries for iPhone 13? price?", "mobile", "price_inquiry", ["battery"], brand="Apple", model="iPhone 13"),
    T("laptop par chai gir gai thi, ab on nahi hota. HP probook. bht urgent!!", "laptop", "repair", ["water_damage", "no_power"], brand="HP", model="ProBook", urgency="high"),
    T("UPS ki battery change karni hai, inverex wala hai", "ups", "repair", ["battery"], brand="Inverex"),
    T("Need a monitor for my CCTV DVR, cheap one under 15000", "monitor", "purchase", budget=15000),
    T("system on hota hai lekin internet nahi chalta wifi adapter shayad kharab", "desktop", "repair", ["wifi"]),
    T("اسلام علیکم، میرا نام بلال ہے۔ نیا لیپ ٹاپ لینا ہے ایک لاکھ تک۔", "laptop", "purchase", name="بلال", budget=100000),
    T("laptop ka fan band hai aur garam ho ke shut down ho jata hai, ROG Strix G15", "laptop", "repair", ["overheating", "no_power"], brand="Asus", model="ROG Strix G15"),
    T("Printer per ink ki bottle khatam, Epson L805. refill ho jaye gi? Adiala road", "printer", "repair", ["ink_toner"], brand="Epson", model="L805", area="Adiala road"),
    T("can you check my laptop, it's just not working right. — Kashif, 0302 1234987", "laptop", "repair", ["other"], name="Kashif", phone="03021234987"),
]

if __name__ == "__main__":
    out = Path(__file__).with_name("test.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for c in CASES:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(CASES)} hand-written test cases -> {out}")
