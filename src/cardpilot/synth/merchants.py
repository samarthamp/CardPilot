"""The curated merchant list (hand-written, not generated), with MCCs and messy descriptors.

About 300 merchants: national online brands (including the co-brand partners Swiggy, Amazon,
Flipkart and the IndianOil, HPCL and BPCL pumps), city-level offline merchants for twelve
cities, hotels, and foreign merchants for international spend. Every category in
``CATEGORIES`` except the reward-only ``partner_merchant`` has merchants: partner merchants
keep their natural category and are matched to reward rules by brand.

Descriptor templates use ``{n4}``/``{n6}`` (digits), ``{ord}`` (an order code) and ``{city}``
(the merchant's city code, or the cardholder's for online merchants).
"""

from __future__ import annotations

from dataclasses import dataclass

from cardpilot.catalog.schema import CATEGORIES
from cardpilot.synth.rules import merchant_brand


@dataclass(frozen=True)
class City:
    name: str
    code: str
    tier: int
    areas: tuple[str, str, str]
    weight: float  # share of users


CITIES: tuple[City, ...] = (
    City("Bengaluru", "BLR", 1, ("Koramangala", "Indiranagar", "Whitefield"), 14),
    City("Mumbai", "BOM", 1, ("Andheri", "Bandra", "Powai"), 14),
    City("Delhi", "DEL", 1, ("Connaught Place", "Saket", "Dwarka"), 14),
    City("Hyderabad", "HYD", 1, ("Gachibowli", "Banjara Hills", "Kukatpally"), 10),
    City("Chennai", "MAA", 1, ("T Nagar", "Adyar", "Velachery"), 9),
    City("Pune", "PNQ", 1, ("Kothrud", "Baner", "Viman Nagar"), 8),
    City("Jaipur", "JAI", 2, ("Malviya Nagar", "C Scheme", "Vaishali Nagar"), 6),
    City("Kochi", "COK", 2, ("Edappally", "Kakkanad", "MG Road"), 5),
    City("Lucknow", "LKO", 2, ("Hazratganj", "Gomti Nagar", "Aliganj"), 6),
    City("Indore", "IDR", 2, ("Vijay Nagar", "Palasia", "Rajwada"), 5),
    City("Mysuru", "MYS", 3, ("Kuvempunagar", "Saraswathipuram", "VV Mohalla"), 4),
    City("Nashik", "NSK", 3, ("College Road", "Gangapur Road", "Panchavati"), 5),
)
CITY_CODES = {c.name: c.code for c in CITIES}


@dataclass(frozen=True)
class Merchant:
    name: str
    category: str
    mcc: str
    is_online: bool
    city: str | None  # None for online merchants
    descriptors: tuple[str, ...]
    weight: float = 1.0  # popularity within its category
    scale: float = 1.0  # ticket-size multiplier against the category median
    serves: tuple[str, ...] = ()  # online billers that serve only these cities ("" = all)
    currency: str = "INR"

    @property
    def brand(self) -> str:
        return merchant_brand(self.name)


def _online(
    name: str,
    category: str,
    mcc: str,
    descriptors: tuple[str, ...],
    weight: float = 1.0,
    scale: float = 1.0,
    serves: tuple[str, ...] = (),
) -> Merchant:
    return Merchant(name, category, mcc, True, None, descriptors, weight, scale, serves)


# (name, category, mcc, descriptors, weight, scale[, serves]); the brand is the name's part
# before " - " (see rules.merchant_brand)
_ONLINE: tuple[Merchant, ...] = (
    # food delivery
    _online(
        "Swiggy",
        "food_delivery",
        "5812",
        ("SWIGGY*FOOD {city}", "SWIGGY BANGALORE", "SWIGGY*ORDER {n6}"),
        5,
    ),
    _online(
        "Zomato",
        "food_delivery",
        "5812",
        ("ZOMATO*ORDER {n6}", "ZOMATO LTD GURGAON", "ZOMATO ONLINE ORDER"),
        5,
    ),
    _online(
        "EatSure", "food_delivery", "5812", ("EATSURE*REBEL FOODS", "REBEL FOODS PVT LTD"), 0.7
    ),
    _online("Box8", "food_delivery", "5814", ("BOX8*EATCLUB {city}", "EATCLUB BRANDS"), 0.5),
    # grocery (online)
    _online(
        "Swiggy - Instamart", "grocery", "5411", ("SWIGGY*INSTAMART {city}", "SWIGGY INSTAMART"), 3
    ),
    _online("Zepto", "grocery", "5411", ("ZEPTO*KIRANAKART {city}", "ZEPTO MARKETPLACE"), 3),
    _online("Blinkit", "grocery", "5411", ("BLINKIT*GROFERS {city}", "BLINK COMMERCE PVT"), 3),
    _online("BigBasket", "grocery", "5411", ("BIGBASKET*SUPERMARKET", "INNOVATIVE RETAIL CONC"), 2),
    _online("JioMart", "grocery", "5411", ("JIOMART RELIANCE RETAIL", "JIOMART*{ord}"), 1),
    _online(
        "Amazon - Fresh", "grocery", "5411", ("AMAZON FRESH*{ord}", "AMAZON PAY INDIA PRIVA"), 1
    ),
    # online shopping
    _online(
        "Amazon",
        "online_shopping",
        "5399",
        ("AMAZON PAY INDIA PRIVA", "AMZN MKTP IN*{ord}", "WWW.AMAZON.IN"),
        8,
    ),
    _online(
        "Flipkart",
        "online_shopping",
        "5399",
        ("FLIPKART INTERNET PVT L", "FKRT*{ord} BLR", "FLIPKART PAYMENTS"),
        7,
    ),
    _online("Myntra", "online_shopping", "5651", ("MYNTRA DESIGNS PVT LTD", "MYNTRA*{ord}"), 3),
    _online("Ajio", "online_shopping", "5651", ("AJIO RELIANCE RETAIL", "AJIO.COM*{ord}"), 1.5),
    _online("Nykaa", "online_shopping", "5977", ("NYKAA E RETAIL PVT", "NYKAA*{ord} MUMBAI"), 1.5),
    _online("Tata CLiQ", "online_shopping", "5311", ("TATA CLIQ*{ord}", "TATA UNISTORE LTD"), 0.8),
    _online("Meesho", "online_shopping", "5399", ("MEESHO*FASHNEAR TECH", "MEESHO {ord}"), 1.5),
    _online(
        "FirstCry", "online_shopping", "5641", ("FIRSTCRY*BRAINBEES", "FIRSTCRY.COM PUNE"), 0.8
    ),
    _online(
        "Lenskart", "online_shopping", "8043", ("LENSKART SOLUTIONS", "LENSKART*{ord}"), 0.5, 1.8
    ),
    _online(
        "Pepperfry", "online_shopping", "5712", ("PEPPERFRY*TRENDSUTRA", "PEPPERFRY.COM"), 0.4, 4
    ),
    _online(
        "Croma", "online_shopping", "5732", ("CROMA*INFINITI RETAIL", "CROMA ONLINE {city}"), 1, 4
    ),
    _online(
        "Reliance Digital",
        "online_shopping",
        "5732",
        ("RELIANCE DIGITAL*{ord}", "RELIANCE DIGITAL RETAIL"),
        1,
        4,
    ),
    _online(
        "Decathlon",
        "online_shopping",
        "5941",
        ("DECATHLON SPORTS INDIA", "DECATHLON*{ord}"),
        0.7,
        1.5,
    ),
    _online("Snapdeal", "online_shopping", "5399", ("SNAPDEAL*{ord}", "ACEVECTOR LTD"), 0.4),
    _online(
        "boAt Lifestyle",
        "online_shopping",
        "5732",
        ("BOAT LIFESTYLE*IMAGINE", "IMAGINE MARKETING"),
        0.6,
    ),
    _online("Mamaearth", "online_shopping", "5977", ("MAMAEARTH*HONASA", "HONASA CONSUMER"), 0.5),
    _online(
        "Marks & Spencer",
        "online_shopping",
        "5651",
        ("MARKS AND SPENCER RELIA", "M&S INDIA ONLINE"),
        0.4,
        2,
    ),
    _online("Bewakoof", "online_shopping", "5651", ("BEWAKOOF BRANDS", "BEWAKOOF*{ord}"), 0.4),
    # travel (cabs, rail, bus, agencies)
    _online(
        "Uber",
        "travel",
        "4121",
        ("UBER *TRIP {city}", "UBER INDIA SYSTEMS", "UBER*TRIP HELP.UBER.COM"),
        6,
        0.8,
    ),
    _online(
        "Ola",
        "travel",
        "4121",
        ("OLA CABS*ANI TECH", "OLACABS {city}", "ANI TECHNOLOGIES PVT"),
        4,
        0.8,
    ),
    _online("Rapido", "travel", "4121", ("RAPIDO*ROPPEN TRANSPORT", "RAPIDO BIKE TAXI"), 2, 0.4),
    _online("Namma Yatri", "travel", "4121", ("NAMMA YATRI*JUSPAY", "NAMMAYATRI {city}"), 0.6, 0.6),
    _online(
        "IRCTC",
        "travel",
        "4112",
        ("IRCTC E-TICKETING", "IRCTC*{n6} NEW DELHI", "INDIAN RAILWAY CATERING"),
        2.5,
        4,
    ),
    _online("RedBus", "travel", "4131", ("REDBUS*IBIBO GROUP", "REDBUS.IN {ord}"), 1, 3),
    _online("MakeMyTrip", "travel", "4722", ("MAKEMYTRIP INDIA PVT", "MMT*{ord} GURGAON"), 1.5, 9),
    _online("Cleartrip", "travel", "4722", ("CLEARTRIP PVT LTD", "CLEARTRIP*{ord}"), 1, 9),
    _online("Yatra", "travel", "4722", ("YATRA ONLINE LTD", "YATRA.COM*{ord}"), 0.6, 9),
    _online("Goibibo", "travel", "4722", ("GOIBIBO*IBIBO GROUP", "GOIBIBO {ord}"), 0.8, 8),
    _online("EaseMyTrip", "travel", "4722", ("EASEMYTRIP*{ord}", "EASY TRIP PLANNERS"), 0.5, 8),
    _online(
        "Delhi Metro",
        "travel",
        "4111",
        ("DMRC SMART CARD RECHG", "DELHI METRO RAIL CORP"),
        0.5,
        0.8,
        ("Delhi",),
    ),
    _online(
        "Namma Metro",
        "travel",
        "4111",
        ("BMRCL TRAVEL CARD", "NAMMA METRO RECHARGE"),
        0.5,
        0.8,
        ("Bengaluru",),
    ),
    # airlines
    _online(
        "IndiGo",
        "airline",
        "3203",
        ("INDIGO*6E {ord}", "INTERGLOBE AVIATION", "INDIGO AIRLINES WEB"),
        5,
    ),
    _online("Air India", "airline", "3098", ("AIR INDIA*{ord}", "AIR INDIA LTD WEB"), 3, 1.3),
    _online("Akasa Air", "airline", "3301", ("AKASA AIR*SNV AVIATION", "AKASA AIR {ord}"), 1.2),
    _online("SpiceJet", "airline", "3075", ("SPICEJET LTD*{ord}", "SPICEJET WEB GURGAON"), 1),
    _online(
        "Air India Express", "airline", "3098", ("AIX CONNECT*{ord}", "AIR INDIA EXPRESS"), 1, 0.8
    ),
    # utilities (city-specific billers)
    _online(
        "BESCOM",
        "utilities",
        "4900",
        ("BESCOM ELECTRICITY BILL", "BESCOM*BBPS {n6}"),
        1,
        1,
        ("Bengaluru",),
    ),
    _online(
        "CESC Mysore",
        "utilities",
        "4900",
        ("CESC MYSORE ELEC BILL", "CESCOM*BBPS {n6}"),
        1,
        0.8,
        ("Mysuru",),
    ),
    _online(
        "Adani Electricity",
        "utilities",
        "4900",
        ("ADANI ELECTRICITY MUM", "AEML*BBPS {n6}"),
        1,
        1.2,
        ("Mumbai",),
    ),
    _online(
        "MSEDCL",
        "utilities",
        "4900",
        ("MSEDCL ELECTRICITY", "MAHADISCOM*{n6}"),
        1,
        1,
        ("Pune", "Nashik"),
    ),
    _online(
        "BSES Rajdhani",
        "utilities",
        "4900",
        ("BSES RAJDHANI POWER", "BRPL*BBPS {n6}"),
        1,
        1.1,
        ("Delhi",),
    ),
    _online(
        "TGSPDCL",
        "utilities",
        "4900",
        ("TGSPDCL ELECTRICITY", "TSSPDCL*BBPS {n6}"),
        1,
        1,
        ("Hyderabad",),
    ),
    _online(
        "TANGEDCO",
        "utilities",
        "4900",
        ("TNEB TANGEDCO BILL", "TANGEDCO*{n6}"),
        1,
        0.9,
        ("Chennai",),
    ),
    _online(
        "KSEB", "utilities", "4900", ("KSEB ELECTRICITY BILL", "KSEBL*{n6}"), 1, 0.9, ("Kochi",)
    ),
    _online(
        "JVVNL",
        "utilities",
        "4900",
        ("JAIPUR VIDYUT VITRAN", "JVVNL*BBPS {n6}"),
        1,
        0.9,
        ("Jaipur",),
    ),
    _online(
        "MPPKVVCL",
        "utilities",
        "4900",
        ("MP PASCHIM KSHETRA VVC", "MPPKVVCL*{n6}"),
        1,
        0.9,
        ("Indore",),
    ),
    _online(
        "UPPCL", "utilities", "4900", ("UPPCL ELECTRICITY", "UPPCL*BBPS {n6}"), 1, 0.9, ("Lucknow",)
    ),
    _online(
        "Mahanagar Gas",
        "utilities",
        "4900",
        ("MAHANAGAR GAS LTD", "MGL*BBPS {n6}"),
        0.6,
        0.4,
        ("Mumbai", "Pune"),
    ),
    _online(
        "Indraprastha Gas",
        "utilities",
        "4900",
        ("INDRAPRASTHA GAS LTD", "IGL*BBPS {n6}"),
        0.6,
        0.4,
        ("Delhi", "Lucknow"),
    ),
    _online(
        "ACT Fibernet", "utilities", "4899", ("ACT FIBERNET {city}", "ATRIA CONVERGENCE"), 0.8, 0.6
    ),
    _online(
        "Airtel Xstream Fiber",
        "utilities",
        "4899",
        ("AIRTEL BROADBAND {city}", "AIRTEL XSTREAM FIBER"),
        0.8,
        0.6,
    ),
    # telecom
    _online(
        "Airtel",
        "telecom",
        "4814",
        ("AIRTEL PREPAID RECHG", "BHARTI AIRTEL*{n6}", "AIRTEL POSTPAID BILL"),
        4,
    ),
    _online(
        "Jio", "telecom", "4814", ("RELIANCE JIO INFOCOMM", "JIO*RECHARGE {n6}", "JIO PREPAID"), 5
    ),
    _online("Vi", "telecom", "4814", ("VODAFONE IDEA LTD", "VI*RECHARGE {n6}"), 2),
    _online("BSNL", "telecom", "4814", ("BSNL PORTAL PAYMENT", "BSNL*{n6}"), 0.5),
    _online("Tata Play", "telecom", "4899", ("TATA PLAY DTH RECHG", "TATAPLAY*{n6}"), 1.2),
    # entertainment
    _online(
        "BookMyShow",
        "entertainment",
        "7832",
        ("BOOKMYSHOW*BIGTREE", "BIGTREE ENTERTAINMENT", "BMS*{ord}"),
        4,
    ),
    _online(
        "Netflix", "entertainment", "4899", ("NETFLIX.COM MUMBAI", "NETFLIX ENTERTAINMENT"), 2, 0.9
    ),
    _online("Spotify", "entertainment", "4899", ("SPOTIFY INDIA", "SPOTIFY P{n6}"), 1.5, 0.25),
    _online(
        "JioHotstar", "entertainment", "4899", ("JIOHOTSTAR*STAR INDIA", "DISNEY HOTSTAR"), 1.5, 0.6
    ),
    _online(
        "Sony LIV",
        "entertainment",
        "4899",
        ("SONY LIV*CULVER MAX", "SONYLIV SUBSCRIPTION"),
        0.6,
        0.8,
    ),
    _online(
        "Prime Video",
        "entertainment",
        "4899",
        ("PRIME VIDEO CHANNELS", "PRIMEVIDEO*{ord}"),
        0.6,
        0.5,
    ),
    _online(
        "YouTube Premium",
        "entertainment",
        "4899",
        ("GOOGLE*YOUTUBE PREMIUM", "YOUTUBEPREMIUM IN"),
        0.6,
        0.3,
    ),
    _online(
        "District",
        "entertainment",
        "7922",
        ("DISTRICT*ZOMATO LIVE", "DISTRICT EVENTS {ord}"),
        0.8,
        1.5,
    ),
    # insurance
    _online("LIC", "insurance", "6300", ("LIC OF INDIA PREMIUM", "LIC*{n6} MUMBAI"), 3),
    _online("HDFC Life", "insurance", "6300", ("HDFC LIFE INSURANCE", "HDFCLIFE*{n6}"), 1.5),
    _online(
        "ICICI Lombard", "insurance", "6300", ("ICICI LOMBARD GIC", "ICICILOMBARD*{n6}"), 1.5, 0.6
    ),
    _online("Star Health", "insurance", "6300", ("STAR HEALTH AND ALLIED", "STARHEALTH*{n6}"), 1.5),
    _online("Policybazaar", "insurance", "6300", ("POLICYBAZAAR*{ord}", "PB FINTECH LTD"), 1.5),
    _online("Acko", "insurance", "6300", ("ACKO GENERAL INSURANCE", "ACKO*{ord}"), 1, 0.4),
    _online("Tata AIG", "insurance", "6300", ("TATA AIG GENERAL INS", "TATAAIG*{n6}"), 0.8, 0.6),
    # rent
    _online("NoBroker", "rent", "6513", ("NOBROKER*RENT PAY", "NOBROKER TECHNOLOGIES"), 1.5),
    _online("RedGiraffe", "rent", "6513", ("REDGIRAFFE*RENT", "RED GIRAFFE TECH"), 1),
    _online("CRED RentPay", "rent", "6513", ("CRED*RENTPAY {n6}", "DREAMPLUG TECH RENT"), 1.5),
    _online("Housing.com", "rent", "6513", ("HOUSING.COM*PAY RENT", "LOCON SOLUTIONS RENT"), 0.8),
    # wallet loads
    _online("Paytm Wallet", "wallet", "6540", ("PAYTM*ADD MONEY", "ONE97 COMMUNICATIONS"), 3),
    _online("MobiKwik", "wallet", "6540", ("MOBIKWIK*WALLET LOAD", "ONE MOBIKWIK SYSTEMS"), 1.5),
    _online("PhonePe Wallet", "wallet", "6540", ("PHONEPE*WALLET TOPUP", "PHONEPE PVT LTD"), 2),
    _online("Freecharge", "wallet", "6540", ("FREECHARGE*ADD MONEY", "FREECHARGE PAYMENT TE"), 0.5),
    # government
    _online(
        "Income Tax e-Pay",
        "government",
        "9311",
        ("INCOME TAX DEPT EPAY", "ITD*CHALLAN {n6}", "TIN NSDL TAX PAYMENT"),
        2,
        3,
    ),
    _online("Passport Seva", "government", "9399", ("PASSPORT SEVA MEA", "PSK*FEE {n6}"), 0.8, 0.4),
    _online(
        "Parivahan Sewa", "government", "9399", ("PARIVAHAN*MORTH", "VAHAN SARATHI FEE"), 1.2, 0.3
    ),
    _online(
        "GST Portal", "government", "9311", ("GSTN*CHALLAN {n6}", "GOODS AND SERVICES TAX"), 1, 2
    ),
    _online(
        "BBMP Property Tax",
        "government",
        "9399",
        ("BBMP PROPERTY TAX", "BBMP*{n6}"),
        1,
        2,
        ("Bengaluru",),
    ),
    _online(
        "MCGM Property Tax",
        "government",
        "9399",
        ("MCGM PROPERTY TAX", "MCGM*{n6}"),
        1,
        2,
        ("Mumbai",),
    ),
    # education
    _online("Coursera", "education", "8299", ("COURSERA INDIA", "COURSERA*{ord}"), 1, 0.3),
    _online("BYJU'S", "education", "8299", ("BYJUS*THINK AND LEARN", "THINK AND LEARN PVT"), 0.8),
    _online(
        "Unacademy", "education", "8299", ("UNACADEMY*SORTING HAT", "UNACADEMY {ord}"), 0.8, 0.5
    ),
    _online("upGrad", "education", "8299", ("UPGRAD EDUCATION PVT", "UPGRAD*{ord}"), 0.6, 2),
    _online("Physics Wallah", "education", "8299", ("PHYSICSWALLAH PVT LTD", "PW*{ord}"), 0.8, 0.3),
    _online(
        "Delhi Public School",
        "education",
        "8211",
        ("DPS SCHOOL FEES {city}", "DELHI PUBLIC SCHOOL FEE"),
        1.5,
        1.5,
    ),
    _online("Manipal Academy", "education", "8220", ("MANIPAL ACADEMY FEES", "MAHE*{n6}"), 0.6, 4),
    _online(
        "Allen Career Institute",
        "education",
        "8299",
        ("ALLEN CAREER INSTITUTE", "ALLEN*{n6} KOTA"),
        0.6,
        2,
    ),
    # EMI
    _online(
        "Bajaj Finserv EMI", "emi", "6012", ("BAJAJ FINSERV EMI {n6}", "BAJAJ FINANCE LTD EMI"), 2
    ),
    _online("HDB Financial EMI", "emi", "6012", ("HDB FINANCIAL SVCS EMI", "HDBFS*{n6}"), 1),
    _online("Home Credit EMI", "emi", "6012", ("HOME CREDIT INDIA EMI", "HOMECREDIT*{n6}"), 0.6),
    _online("Snapmint", "emi", "6012", ("SNAPMINT*EMI {n6}", "SNAPMINT FINANCIAL"), 0.6, 0.5),
    # jewellery (online)
    _online("CaratLane", "jewellery", "5944", ("CARATLANE TRADING PVT", "CARATLANE*{ord}"), 1, 0.6),
    _online("BlueStone", "jewellery", "5944", ("BLUESTONE JEWELLERY", "BLUESTONE*{ord}"), 0.6, 0.6),
    _online("Melorra", "jewellery", "5944", ("MELORRA*{ord}", "MELORRA ONLINE"), 0.4, 0.4),
    # everything else
    _online(
        "Urban Company",
        "all_other",
        "7349",
        ("URBANCLAP TECHNOLOGIES", "URBAN COMPANY*{ord}"),
        2,
        1.3,
    ),
    _online("Cult.fit", "all_other", "7997", ("CULTFIT*CUREFIT HEALTH", "CURE FIT {city}"), 1.2, 2),
    _online("PharmEasy", "all_other", "5912", ("PHARMEASY*AXELIA", "PHARMEASY {ord}"), 1),
    _online("Tata 1mg", "all_other", "5912", ("TATA 1MG HEALTHCARE", "1MG*{ord}"), 1),
    _online("Apollo 24|7", "all_other", "5912", ("APOLLO 247*{ord}", "APOLLO HEALTHCO"), 0.8),
    _online("Practo", "all_other", "8011", ("PRACTO TECHNOLOGIES", "PRACTO*CONSULT {n6}"), 0.6),
    _online(
        "Google Play",
        "all_other",
        "5818",
        ("GOOGLE PLAY APP PURCHASE", "GOOGLE*PLAY {ord}"),
        1,
        0.3,
    ),
)

# Hotels: offline, in their own city; cardholders from any city stay in them.
_HOTELS: tuple[tuple[str, str, str, float], ...] = (
    ("Taj Mahal Palace", "Mumbai", "TAJ MAHAL PALACE MUMBAI", 2.0),
    ("Taj Coromandel", "Chennai", "TAJ COROMANDEL CHENNAI", 1.6),
    ("ITC Gardenia", "Bengaluru", "ITC GARDENIA BANGALORE", 1.6),
    ("ITC Maurya", "Delhi", "ITC MAURYA NEW DELHI", 1.8),
    ("Taj Falaknuma Palace", "Hyderabad", "TAJ FALAKNUMA HYD", 2.5),
    ("JW Marriott Pune", "Pune", "JW MARRIOTT HOTEL PUNE", 1.4),
    ("Rambagh Palace", "Jaipur", "RAMBAGH PALACE JAIPUR", 2.5),
    ("Lemon Tree Jaipur", "Jaipur", "LEMON TREE HOTEL JAIPUR", 0.6),
    ("Grand Hyatt Kochi", "Kochi", "GRAND HYATT KOCHI BOLGA", 1.3),
    ("Lemon Tree Lucknow", "Lucknow", "LEMON TREE HOTEL LKO", 0.6),
    ("Radisson Blu Indore", "Indore", "RADISSON BLU HOTEL IDR", 0.9),
    ("Radisson Blu Mysore", "Mysuru", "RADISSON BLU PLAZA MYS", 0.9),
    ("OYO Townhouse", "Delhi", "OYO*TOWNHOUSE {n4} DEL", 0.4),
    ("Treebo Trend", "Bengaluru", "TREEBO*TREND {n4} BLR", 0.4),
)

# Per-city offline merchants: (local restaurants x3, local supermarket, chain restaurant).
_LOCAL: dict[str, tuple[tuple[str, str, str], str, str]] = {
    "Bengaluru": (
        ("Meghana Foods", "Truffles", "Vidyarthi Bhavan"),
        "Namdhari's Fresh",
        "Starbucks",
    ),
    "Mumbai": (("Cafe Madras", "Britannia & Co", "Bademiya"), "Nature's Basket", "McDonald's"),
    "Delhi": (("Karim's", "Big Chill Cafe", "Saravana Bhavan"), "Modern Bazaar", "Haldiram's"),
    "Hyderabad": (("Paradise Biryani", "Chutneys", "Shah Ghouse"), "Ratnadeep", "Domino's"),
    "Chennai": (("Murugan Idli Shop", "Anjappar", "Ratna Cafe"), "Nilgiris", "KFC"),
    "Pune": (("Vaishali", "Shabree", "Malaka Spice"), "Dorabjee's", "Cafe Coffee Day"),
    "Jaipur": (
        ("Laxmi Mishthan Bhandar", "Rawat Mishthan", "Peacock Rooftop"),
        "Reliance Smart",
        "Haldiram's",
    ),
    "Kochi": (("Kayees Rahmathulla", "Grand Pavilion", "Fort House"), "Lulu Hypermarket", "KFC"),
    "Lucknow": (("Tunday Kababi", "Royal Cafe", "Dastarkhwan"), "Spencer's", "Domino's"),
    "Indore": (("Joshi Dahi Bada", "Shreemaya", "Apna Sweets"), "Vishal Mega Mart", "McDonald's"),
    "Mysuru": (
        ("Mylari Hotel", "Hotel RRR", "Vinayaka Mylari"),
        "More Supermarket",
        "Cafe Coffee Day",
    ),
    "Nashik": (
        ("Sadhana Misal", "Hotel Panchavati", "Shree Krishna Vijay"),
        "Star Bazaar",
        "Starbucks",
    ),
}
_JEWELLERS = ("Tanishq", "Kalyan Jewellers", "Malabar Gold", "Joyalukkas")
_FUEL: tuple[tuple[str, str], ...] = (
    ("IndianOil", "IOCL COCO {area} {city}"),
    ("HPCL", "HPCL {area} FUEL STN {city}"),
    ("BPCL", "BPCL {area} PETRO {city}"),
)


def _city_merchants(city: City) -> list[Merchant]:
    restaurants, supermarket, chain = _LOCAL[city.name]
    code = city.code
    a1, a2, a3 = city.areas
    out: list[Merchant] = []
    for i, name in enumerate(restaurants):
        upper = name.upper().replace("'", "")
        out.append(
            Merchant(
                f"{name} - {city.name}",
                "dining",
                "5812",
                False,
                city.name,
                (f"{upper[:18]} {code}", f"{upper[:14]}*{city.areas[i].upper()[:8]}"),
            )
        )
    out.append(
        Merchant(
            f"{chain} - {a1}",
            "dining",
            "5814",
            False,
            city.name,
            (f"{chain.upper().replace(chr(39), '')} {a1.upper()[:10]} {code}",),
            1.3,
            0.6,
        )
    )
    out.append(
        Merchant(
            f"DMart - {a2}",
            "grocery",
            "5411",
            False,
            city.name,
            (f"AVENUE SUPERMARTS {code}", f"DMART {a2.upper()[:12]}"),
            2,
        )
    )
    out.append(
        Merchant(
            f"{supermarket} - {a3}",
            "grocery",
            "5411",
            False,
            city.name,
            (f"{supermarket.upper().replace(chr(39), '')[:16]} {code}",),
            1.5,
        )
    )
    for (brand_name, template), area in zip(_FUEL, city.areas, strict=True):
        out.append(
            Merchant(
                f"{brand_name} - {area}",
                "fuel",
                "5541",
                False,
                city.name,
                (
                    template.format(area=area.upper()[:10], city=code),
                    f"{brand_name.upper()} {code} {{n4}}",
                ),
            )
        )
    out.append(
        Merchant(
            f"PVR INOX - {a1}",
            "entertainment",
            "7832",
            False,
            city.name,
            (f"PVR INOX {a1.upper()[:10]} {code}", "PVR LTD*{n6}"),
            1.5,
        )
    )
    jeweller = _JEWELLERS[CITIES.index(city) % len(_JEWELLERS)]
    out.append(
        Merchant(
            f"{jeweller} - {a2}",
            "jewellery",
            "5944",
            False,
            city.name,
            (f"{jeweller.upper()[:16]} {a2.upper()[:8]}", f"{jeweller.upper()[:12]} {code}"),
            2,
        )
    )
    out.append(
        Merchant(
            f"Apollo Pharmacy - {a3}",
            "all_other",
            "5912",
            False,
            city.name,
            (f"APOLLO PHARMACY {code}", "APOLLO PHARMACIES LTD"),
            1.5,
            0.7,
        )
    )
    out.append(
        Merchant(
            f"Lifestyle - {a1}",
            "all_other",
            "5651",
            False,
            city.name,
            (f"LIFESTYLE INTL {code}", f"LIFESTYLE {a1.upper()[:10]}"),
            1,
            2.5,
        )
    )
    return out


# Foreign merchants: (name, city or None if online, currency, mcc, descriptor, weight, scale)
_FOREIGN: tuple[tuple[str, str | None, str, str, str, float, float], ...] = (
    ("Apple Services", None, "USD", "5818", "APPLE.COM/BILL ITUNES.COM IE", 3, 0.05),
    ("Google Cloud", None, "USD", "7372", "GOOGLE*CLOUD {ord} US", 1, 0.3),
    ("Adobe", None, "USD", "5734", "ADOBE *CREATIVE CLD IE", 1, 0.25),
    ("Steam", None, "USD", "5816", "STEAMGAMES.COM 4259522985 US", 1, 0.2),
    ("Booking.com", None, "EUR", "4722", "BOOKING.COM AMSTERDAM NL", 2, 2),
    ("Airbnb", None, "USD", "7011", "AIRBNB * {ord} IE", 1.5, 2),
    ("Etsy", None, "USD", "5999", "ETSY.COM*{ord} US", 0.6, 0.4),
    ("Emirates", "Dubai", "AED", "3026", "EMIRATES AIRLINE DXB AE", 1, 5),
    ("Singapore Airlines", "Singapore", "SGD", "3075", "SINGAPORE AIRLINES SG", 0.8, 5),
    ("Marriott Marquis Dubai", "Dubai", "AED", "7011", "JW MARRIOTT MARQUIS DXB", 0.8, 3),
    ("Dubai Duty Free", "Dubai", "AED", "5309", "DUBAI DUTY FREE DXB AE", 1.5, 0.8),
    ("Lulu Hypermarket Dubai", "Dubai", "AED", "5411", "LULU HYPERMARKET AL BARSHA", 0.8, 0.4),
    ("Changi Airport Shops", "Singapore", "SGD", "5309", "CHANGI AIRPORT T3 SG", 0.8, 0.6),
    ("Mustafa Centre", "Singapore", "SGD", "5311", "MUSTAFA CENTRE SINGAPORE", 0.8, 0.6),
    ("Uniqlo Orchard", "Singapore", "SGD", "5651", "UNIQLO ORCHARD CENTRAL SG", 0.6, 0.5),
    ("7-Eleven Bangkok", "Bangkok", "THB", "5499", "7-ELEVEN {n4} BANGKOK TH", 1, 0.03),
    ("Central World", "Bangkok", "THB", "5311", "CENTRAL WORLD BANGKOK TH", 0.6, 0.6),
    ("Harrods", "London", "GBP", "5311", "HARRODS LTD LONDON GB", 0.5, 1.5),
    ("Boots", "London", "GBP", "5912", "BOOTS {n4} LONDON GB", 0.5, 0.1),
    ("Transport for London", "London", "GBP", "4111", "TFL TRAVEL CH LONDON GB", 0.6, 0.03),
    ("Galeries Lafayette", "Paris", "EUR", "5311", "GALERIES LAFAYETTE PARIS FR", 0.4, 1.5),
    ("Starbucks Seattle", "Seattle", "USD", "5814", "STARBUCKS STORE {n4} SEATTLE", 0.4, 0.02),
    ("Walmart", "Seattle", "USD", "5311", "WAL-MART #{n4} SEATTLE WA", 0.4, 0.5),
    ("Udemy", None, "USD", "8299", "UDEMY.COM SAN FRANCISCO US", 0.8, 0.05),
    ("Shopify Store", None, "USD", "5999", "SHOPIFY*{ord} OTTAWA CA", 0.6, 0.3),
)

# Daily INR rate per unit of foreign currency (base; a small seasonal drift is applied).
FX_BASE: dict[str, float] = {
    "USD": 84.5,
    "EUR": 92.0,
    "GBP": 109.5,
    "AED": 23.0,
    "SGD": 64.0,
    "THB": 2.45,
}


def _foreign_merchants() -> list[Merchant]:
    out = []
    for name, city, currency, mcc, descriptor, weight, scale in _FOREIGN:
        out.append(
            Merchant(
                name,
                "international",
                mcc,
                city is None,
                city,
                (descriptor,),
                weight,
                scale,
                (),
                currency,
            )
        )
    return out


def build_merchants() -> list[Merchant]:
    merchants: list[Merchant] = list(_ONLINE)
    for name, hotel_city, descriptor, scale in _HOTELS:
        merchants.append(
            Merchant(
                name,
                "hotel",
                "7011",
                False,
                hotel_city,
                (descriptor, f"{descriptor[:18]} FOLIO {{n6}}"),
                1.0,
                scale,
            )
        )
    for city in CITIES:
        merchants.extend(_city_merchants(city))
    merchants.extend(_foreign_merchants())
    names = [m.name for m in merchants]
    if len(set(names)) != len(names):  # pragma: no cover - guards the hand-written list
        raise ValueError("duplicate merchant names")
    bad = {m.category for m in merchants} - set(CATEGORIES)
    if bad:  # pragma: no cover
        raise ValueError(f"unknown categories {bad}")
    return merchants
