"""Model ciktilarinin Turkce karsiliklari.

Iki ayri sozluk var, cunku iki ayri model kullaniliyor:

  COCO_TR      - EfficientDet'in 80 sinifi. Hepsi cevrildi.
  IMAGENET_TR  - EfficientNet'in 1000 sinifindan ele alinabilecek olanlar.
                 Bu sozluk ayni zamanda bir *beyaz liste* gorevi gorur:
                 siniflandirici "kapi pasparasi" gibi alakasiz bir sinifi one
                 cikardiginda, ilk 5 tahmin icinde buradaki bir sinif varsa o
                 tercih edilir. Boylece elde tutulabilecek seylere yogunlasilir.

Sozlukteki anahtarlar modelin ingilizce etiketleriyle birebir ayni olmali;
etiket listeleri .tflite dosyasinin icindeki labels.txt'ten alindi.
"""

# --- EfficientDet / COCO (80 sinif) ------------------------------------------

COCO_TR = {
    "person": "kişi",
    "bicycle": "bisiklet",
    "car": "araba",
    "motorcycle": "motosiklet",
    "airplane": "uçak",
    "bus": "otobüs",
    "train": "tren",
    "truck": "kamyon",
    "boat": "tekne",
    "traffic light": "trafik ışığı",
    "fire hydrant": "yangın musluğu",
    "stop sign": "dur tabelası",
    "parking meter": "parkmetre",
    "bench": "bank",
    "bird": "kuş",
    "cat": "kedi",
    "dog": "köpek",
    "horse": "at",
    "sheep": "koyun",
    "cow": "inek",
    "elephant": "fil",
    "bear": "ayı",
    "zebra": "zebra",
    "giraffe": "zürafa",
    "backpack": "sırt çantası",
    "umbrella": "şemsiye",
    "handbag": "el çantası",
    "tie": "kravat",
    "suitcase": "valiz",
    "frisbee": "frizbi",
    "skis": "kayak",
    "snowboard": "snowboard",
    "sports ball": "top",
    "kite": "uçurtma",
    "baseball bat": "beyzbol sopası",
    "baseball glove": "beyzbol eldiveni",
    "skateboard": "kaykay",
    "surfboard": "sörf tahtası",
    "tennis racket": "tenis raketi",
    "bottle": "şişe",
    "wine glass": "kadeh",
    "cup": "bardak",
    "fork": "çatal",
    "knife": "bıçak",
    "spoon": "kaşık",
    "bowl": "kase",
    "banana": "muz",
    "apple": "elma",
    "sandwich": "sandviç",
    "orange": "portakal",
    "broccoli": "brokoli",
    "carrot": "havuç",
    "hot dog": "sosisli",
    "pizza": "pizza",
    "donut": "donut",
    "cake": "pasta",
    "chair": "sandalye",
    "couch": "koltuk",
    "potted plant": "saksı bitkisi",
    "bed": "yatak",
    "dining table": "masa",
    "toilet": "klozet",
    "tv": "televizyon",
    "laptop": "dizüstü bilgisayar",
    "mouse": "bilgisayar faresi",
    "remote": "kumanda",
    "keyboard": "klavye",
    "cell phone": "cep telefonu",
    "microwave": "mikrodalga",
    "oven": "fırın",
    "toaster": "ekmek kızartma makinesi",
    "sink": "lavabo",
    "refrigerator": "buzdolabı",
    "book": "kitap",
    "clock": "saat",
    "vase": "vazo",
    "scissors": "makas",
    "teddy bear": "oyuncak ayı",
    "hair drier": "saç kurutma makinesi",
    "toothbrush": "diş fırçası",
}

# Elde tutulmasi mumkun olmayanlar. Dedektor bunlari bulsa da "elindeki nesne"
# adayi sayilmaz; masasinda oturan birinin arkasindaki mobilya elini yanlislikla
# etiketlemesin diye.
ELDE_OLMAZ = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "chair", "couch", "bed", "dining table",
    "toilet", "tv", "microwave", "oven", "sink", "refrigerator", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "potted plant",
    "skis", "snowboard", "surfboard", "skateboard",
}

# --- EfficientNet / ImageNet (elde tutulabilir siniflar) ---------------------

IMAGENET_TR = {
    # yazi gerecleri, ofis
    "ballpoint": "tükenmez kalem",
    "fountain pen": "dolma kalem",
    "quill": "tüy kalem",
    "rubber eraser": "silgi",
    "pencil sharpener": "kalemtıraş",
    "pencil box": "kalem kutusu",
    "binder": "klasör",
    "envelope": "zarf",
    "menu": "menü",
    "book jacket": "kitap",
    "comic book": "çizgi roman",
    "rule": "cetvel",
    "paintbrush": "fırça",
    "safety pin": "çengelli iğne",
    "thimble": "yüksük",
    "packet": "paket",
    "carton": "karton kutu",
    "crate": "kasa",
    "plastic bag": "poşet",
    "mailbag": "posta çantası",
    "abacus": "abaküs",
    # elektronik
    "cellular telephone": "cep telefonu",
    "dial telephone": "telefon",
    # ImageNet 1000'de akilli telefon sinifi yok; elde tutulan bir telefona
    # model pratikte hep "iPod" ya da "hand-held computer" diyor. Ikisini de
    # "cep telefonu"ya baglamak hem dogru cevabi verir hem de dedektorun
    # "cell phone" sinifiyla ust uste dusup tespiti kesinlestirir.
    "hand-held computer": "cep telefonu",
    "iPod": "cep telefonu",
    "remote control": "kumanda",
    "laptop": "dizüstü bilgisayar",
    "notebook": "dizüstü bilgisayar",   # ImageNet'te "notebook computer" demek
    "desktop computer": "bilgisayar",
    "computer keyboard": "klavye",
    "typewriter keyboard": "klavye",
    "space bar": "klavye",
    "mouse": "bilgisayar faresi",
    "joystick": "oyun kolu",
    "microphone": "mikrofon",
    "loudspeaker": "hoparlör",
    "cassette": "kaset",
    "cassette player": "kasetçalar",
    "CD player": "CD çalar",
    "tape player": "teyp",
    "radio": "radyo",
    "modem": "modem",
    "projector": "projeksiyon",
    "switch": "elektrik anahtarı",
    "reflex camera": "fotoğraf makinesi",
    "Polaroid camera": "fotoğraf makinesi",
    "lens cap": "objektif kapağı",
    "loupe": "büyüteç",
    # saat, olcum
    "digital watch": "kol saati",
    "analog clock": "saat",
    "digital clock": "dijital saat",
    "wall clock": "duvar saati",
    "stopwatch": "kronometre",
    "hourglass": "kum saati",
    "magnetic compass": "pusula",
    "barometer": "barometre",
    "odometer": "kilometre saati",
    "scale": "terazi",
    # icecek, mutfak
    "water bottle": "su şişesi",
    "pop bottle": "içecek şişesi",
    "beer bottle": "şişe",
    "wine bottle": "şarap şişesi",
    "whiskey jug": "sürahi",
    "pill bottle": "ilaç kutusu",
    "bottlecap": "şişe kapağı",
    "coffee mug": "kupa",
    "cup": "fincan",
    "beer glass": "bardak",
    "goblet": "kadeh",
    "measuring cup": "ölçü kabı",
    "water jug": "sürahi",
    "pitcher": "sürahi",
    "beaker": "beher",
    "coffeepot": "cezve",
    "teapot": "demlik",
    "cocktail shaker": "shaker",
    "saltshaker": "tuzluk",
    "espresso": "kahve",
    "red wine": "şarap",
    "eggnog": "içecek",
    "consomme": "çorba",
    "plate": "tabak",
    "soup bowl": "kase",
    "mixing bowl": "karıştırma kabı",
    "tray": "tepsi",
    "wooden spoon": "tahta kaşık",
    "ladle": "kepçe",
    "spatula": "spatula",
    "strainer": "süzgeç",
    "frying pan": "tava",
    "wok": "wok tava",
    "caldron": "tencere",
    "pot": "saksı",          # ImageNet'te bu sinif "pot, flowerpot"
    "Dutch oven": "tencere",
    "cleaver": "satır",
    "letter opener": "mektup açacağı",
    "can opener": "konserve açacağı",
    "corkscrew": "tirbuşon",
    "toaster": "ekmek kızartma makinesi",
    "bucket": "kova",
    "mortar": "havan",
    # yiyecek
    "banana": "muz",
    "orange": "portakal",
    "lemon": "limon",
    "Granny Smith": "elma",
    "strawberry": "çilek",
    "pineapple": "ananas",
    "pomegranate": "nar",
    "fig": "incir",
    "custard apple": "meyve",
    "bell pepper": "biber",
    "cucumber": "salatalık",
    "zucchini": "kabak",
    "broccoli": "brokoli",
    "cauliflower": "karnabahar",
    "head cabbage": "lahana",
    "artichoke": "enginar",
    "acorn squash": "kabak",
    "butternut squash": "balkabağı",
    "mushroom": "mantar",
    "corn": "mısır",
    "mashed potato": "patates püresi",
    "French loaf": "ekmek",
    "bagel": "simit",
    "pretzel": "kraker",
    "dough": "hamur",
    "cheeseburger": "hamburger",
    "hotdog": "sosisli",
    "pizza": "pizza",
    "burrito": "dürüm",
    "carbonara": "makarna",
    "meat loaf": "köfte",
    "trifle": "tatlı",
    "ice cream": "dondurma",
    "ice lolly": "dondurma",
    "chocolate sauce": "çikolata",
    # kisisel esya
    "sunglasses": "güneş gözlüğü",
    "sunglass": "gözlük",
    "wallet": "cüzdan",
    "purse": "cüzdan",
    "backpack": "sırt çantası",
    "umbrella": "şemsiye",
    "lipstick": "ruj",
    "face powder": "pudra",
    "hair spray": "sprey",
    "lotion": "losyon",
    "sunscreen": "güneş kremi",
    "perfume": "parfüm",
    "hair slide": "toka",
    "necklace": "kolye",
    "buckle": "toka",
    "padlock": "asma kilit",
    "combination lock": "şifreli kilit",
    "handkerchief": "mendil",
    "toilet tissue": "tuvalet kağıdı",
    "paper towel": "kağıt havlu",
    "swab": "pamuklu çubuk",
    "syringe": "şırınga",
    "stethoscope": "stetoskop",
    "Band Aid": "yara bandı",
    "whistle": "düdük",
    "torch": "meşale",          # ImageNet'te alevli mesale, el feneri degil
    "candle": "mum",
    "lighter": "çakmak",
    "matchstick": "kibrit",
    "crash helmet": "kask",
    "football helmet": "kask",
    "mask": "maske",
    "oxygen mask": "maske",
    # alet
    "screwdriver": "tornavida",
    "hammer": "çekiç",
    "power drill": "matkap",
    "hatchet": "balta",
    "shovel": "kürek",
    "broom": "süpürge",
    "plunger": "pompa",
    "screw": "vida",
    "nail": "çivi",
    "hook": "kanca",
    "spindle": "iğ",
    "plane": "rende",
    "iron": "ütü",
    "sewing machine": "dikiş makinesi",
    "mousetrap": "fare kapanı",
    "vacuum": "elektrikli süpürge",
    "hand blower": "saç kurutma makinesi",
    # oyun, spor, muzik
    "soccer ball": "futbol topu",
    "basketball": "basketbol topu",
    "volleyball": "voleybol topu",
    "tennis ball": "tenis topu",
    "baseball": "beyzbol topu",
    "golf ball": "golf topu",
    "ping-pong ball": "pinpon topu",
    "rugby ball": "ragbi topu",
    "croquet ball": "top",
    "puck": "hokey diski",
    "racket": "raket",
    "balloon": "balon",
    "teddy": "oyuncak ayı",
    "jigsaw puzzle": "yapboz",
    "flute": "flüt",
    "violin": "keman",
    "cello": "çello",
    "acoustic guitar": "gitar",
    "electric guitar": "elektro gitar",
    "banjo": "banço",
    "harmonica": "mızıka",
    "ocarina": "okarina",
    "panpipe": "pan flüt",
    "maraca": "marakas",
    "drumstick": "baget",
    "drum": "davul",
    "accordion": "akordeon",
    "oboe": "obua",
    "sax": "saksofon",
    "trombone": "trombon",
    "cornet": "kornet",
    "French horn": "korno",
    "chime": "çan",
    "gong": "gong",
    "revolver": "tabanca",
    # ev
    "vase": "vazo",
    "table lamp": "masa lambası",
    "lampshade": "abajur",
    "shopping basket": "sepet",
}

# Bos elin/ten renginin siklikla yanlislikla eslestigi siniflar. Bunlar icin
# guven esigi yukseltilir, yoksa "elimde hicbir sey yok" derken model surekli
# "corap" ya da "yara bandi" der.
SUPHELI = {
    "Band Aid", "sock", "mitten", "wool", "velvet", "dishrag", "handkerchief",
    "swab", "nail", "screw", "hook", "thimble", "bottlecap", "buckle",
    "face powder", "lotion",
}


def coco_tr(ad):
    """COCO sinif adinin Turkcesi; bilinmiyorsa ingilizcesi doner."""
    return COCO_TR.get(ad, ad)


def imagenet_tr(ad):
    """ImageNet sinif adinin Turkcesi; listede yoksa None doner."""
    return IMAGENET_TR.get(ad)


def uyusuyor(tr1, tr2):
    """Iki modelin verdigi Turkce adlar ayni seyi mi soyluyor?

    Iki sozluk de ayni terimlerle yazildigi icin cogu durumda adlar birebir
    esitlenir ("cell phone" ve "cellular telephone" -> "cep telefonu"). Biri
    digerinin ozellesmis hali oldugunda da uyum sayilir: "su sisesi" icinde
    "sise" gecer. Bu, iki bagimsiz modelin ayni sonuca varmasini -- yani
    guvenilir bir tespiti -- ucretsiz tespit etmenin yolu.
    """
    if not tr1 or not tr2:
        return False
    if tr1 == tr2:
        return True
    k1, k2 = tr1.split(), tr2.split()
    return k1[-1] == k2[-1]        # "su şişesi" ~ "şişe", "el çantası" ~ "çanta"


def daha_ozgul(tr1, tr2):
    """Uyusan iki addan daha bilgi vereni ("su sisesi" > "sise")."""
    return tr1 if len(tr1) >= len(tr2) else tr2
