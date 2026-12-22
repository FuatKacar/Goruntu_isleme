"""Acik sozluk: SigLIP'in arayacagi nesneler ve Turkce adlari.

EfficientNet'in 1000 sinifi sabittir; ImageNet'te "kalem" diye bir sinif yoktur,
"kumanda" vardir ama "sarj kablosu" yoktur. SigLIP zero-shot calistigi icin
sozluk artik *bu dosya*: buraya yazdigin her sey aranabilir hale gelir.

Yeni bir nesne eklemek:

  1. Asagidaki NESNELER'e bir satir ekle:  "kalem": ("a pen", "a ballpoint pen")
  2. .venv\\Scripts\\python.exe gomu_uret.py       (metin gomulerini yeniden uretir)
  3. .venv\\Scripts\\python.exe olcum.py           (ise yaradi mi bak)

Iki kural onemli:

- **Turkce adlar etiketler.py ile ayni yazilmali.** Dedektorle uzlasma kontrolu
  (etiketler.uyusuyor) Turkce adlari karsilastirir; "cep telefonu" burada da
  COCO_TR'deki gibi yazilirsa iki model ucretsiz olarak ust uste duser.
- **Ingilizce taraf bir isim obegi olmali** ("a pen"), cumle degil. Kaliplar
  (KALIPLAR) cumleyi kendisi kurar.

Ayni Turkce ada birden fazla Ingilizce obek verilebilir; hepsinin gomusu
ortalanir. Bu, tek bir ifadenin sansina kalmayi onler ("a remote control" ile
"a TV remote" ayni seye bakar ama model birini digerinden daha iyi tanir).
"""

# --- Kaliplar ----------------------------------------------------------------

# Her isim obegi bu kaliplarin hepsine yerlestirilir ve gomuler ortalanir
# (prompt ensemble). Tek kalipla calismak SigLIP'te olculebilir sekilde daha
# kotu: kalibin kendisi de goruntuye "benziyor" ve skorlari kaydiriyor.
#
# Ilk kalip SigLIP'in kendi egitiminde kullandigi bicim. Digerleri bizim
# sahnemizi anlatir: goruntu her zaman elde tutulan bir nesnenin yakin cekimi.
KALIPLAR = (
    "This is a photo of {}.",
    "a close-up photo of {}.",
    "a photo of a hand holding {}.",
    "a cropped photo of {} held in a person's hand.",
)


# --- Elde tutulabilecek nesneler ---------------------------------------------

# Turkce ad -> Ingilizce isim obekleri.
#
# Liste iki kaynaktan derlendi: (1) COCO + ImageNet'te zaten olan ve elde
# tutulabilen her sey -- Turkce adlari etiketler.py ile ayni tutuldu ki
# dedektorle uzlasma calissin; (2) iki modelin de sozlugunde OLMAYAN ama insanin
# eline surekli aldigi seyler -- kalem, sarj kablosu, kulaklik, kart, anahtar...
# Ikinci grup bu dosyanin varlik sebebi.
NESNELER = {
    # -- yazi gerecleri, ofis (ImageNet'te cogu yok) --
    "kalem": ("a pen", "a ballpoint pen", "a pen held in a hand"),
    "kurşun kalem": ("a pencil", "a wooden pencil"),
    "keçeli kalem": ("a marker pen", "a felt-tip marker", "a whiteboard marker"),
    "fosforlu kalem": ("a highlighter pen",),
    "silgi": ("a rubber eraser", "a pencil eraser"),
    "kalemtıraş": ("a pencil sharpener",),
    "cetvel": ("a ruler", "a measuring ruler"),
    "makas": ("a pair of scissors", "scissors"),
    "zımba": ("a stapler",),
    "yapıştırıcı": ("a glue stick", "a tube of glue"),
    "bant": ("a roll of adhesive tape", "a roll of sticky tape"),
    "defter": ("a notebook", "a spiral notebook", "a paper notebook"),
    "kitap": ("a book", "a hardcover book", "a closed book"),
    "dergi": ("a magazine",),
    "kağıt": ("a sheet of paper", "a piece of paper"),
    "zarf": ("an envelope",),
    "klasör": ("a ring binder", "a document folder"),
    "not kağıdı": ("a sticky note", "a post-it note"),

    # -- elektronik --
    "cep telefonu": ("a smartphone", "a mobile phone", "a cell phone"),
    "tablet": ("a tablet computer", "an iPad"),
    "kumanda": ("a remote control", "a TV remote control"),
    # Tek bir kulakici, kulaklik kadar sik tutuluyor ve bambaska gorunuyor:
    # kucuk, yuvarlak, koyu bir cisim. "a pair of headphones" bunu hic
    # tutturmuyordu (olcumde "bez" ve "sapka" cikiyordu).
    "kulaklık": ("a wireless earbud", "a single small earphone",
                 "a pair of headphones", "earphones", "a wireless earbud case"),
    "şarj kablosu": ("a charging cable", "a USB cable", "a coiled cable",
                     "a bundle of black cable", "a hanging loop of cable"),
    "şarj aleti": ("a phone charger", "a power adapter"),
    "usb bellek": ("a USB flash drive", "a memory stick"),
    "powerbank": ("a power bank", "a portable battery charger"),
    "bilgisayar faresi": ("a computer mouse", "a wireless mouse"),
    "klavye": ("a computer keyboard",),
    "hoparlör": ("a bluetooth speaker", "a loudspeaker"),
    "mikrofon": ("a microphone",),
    "fotoğraf makinesi": ("a camera", "a digital camera"),
    "el feneri": ("a flashlight", "a torch light"),
    "pil": ("a battery", "an AA battery"),
    "hesap makinesi": ("a pocket calculator",),
    "oyun kolu": ("a game controller", "a joystick gamepad"),

    # -- saat, gozluk, kisisel --
    "kol saati": ("a wristwatch", "a digital watch"),
    "gözlük": ("a pair of eyeglasses", "spectacles"),
    "güneş gözlüğü": ("a pair of sunglasses",),
    "cüzdan": ("a wallet", "a leather wallet"),
    "kart": ("a credit card", "a plastic card", "an ID card"),
    "para": ("a banknote", "paper money", "a coin"),
    "anahtar": ("a key", "a bunch of keys", "a keyring with keys"),
    "anahtarlık": ("a keychain",),
    "mendil": ("a tissue", "a paper handkerchief"),
    "maske": ("a face mask", "a surgical mask"),
    "tarak": ("a comb", "a hairbrush"),
    "diş fırçası": ("a toothbrush",),
    "diş macunu": ("a tube of toothpaste",),
    "sabun": ("a bar of soap",),
    "krem": ("a tube of cream", "a bottle of lotion"),
    "parfüm": ("a perfume bottle",),
    "ruj": ("a lipstick",),
    "ilaç": ("a pill", "a blister pack of pills", "a medicine box"),
    "şırınga": ("a syringe",),
    "yara bandı": ("an adhesive bandage",),
    "çakmak": ("a cigarette lighter",),
    "kibrit": ("a matchstick", "a box of matches"),
    "sigara": ("a cigarette",),
    "mum": ("a candle",),
    "saç kurutma makinesi": ("a hair dryer",),
    "şemsiye": ("an umbrella",),
    "eldiven": ("a glove",),
    "çorap": ("a sock",),
    "şapka": ("a cap", "a hat"),
    "kemer": ("a belt",),
    "kolye": ("a necklace",),
    "yüzük": ("a ring", "a finger ring"),

    # -- mutfak, icecek --
    "şişe": ("a bottle", "a plastic bottle"),
    "su şişesi": ("a water bottle", "a bottle of water"),
    "içecek şişesi": ("a soda bottle", "a soft drink bottle"),
    "kutu içecek": ("a drink can", "a soda can", "an aluminium can"),
    "bardak": ("a drinking glass", "a glass of water"),
    "kupa": ("a coffee mug", "a ceramic mug"),
    "fincan": ("a teacup", "a small cup"),
    "kadeh": ("a wine glass", "a goblet"),
    "termos": ("a thermos flask", "an insulated travel mug"),
    "tabak": ("a plate", "a dinner plate"),
    "kase": ("a bowl",),
    "kaşık": ("a spoon",),
    "çatal": ("a fork",),
    "bıçak": ("a knife", "a kitchen knife"),
    "açacak": ("a bottle opener", "a can opener"),
    "tirbuşon": ("a corkscrew",),
    "tencere": ("a cooking pot", "a saucepan"),
    "tava": ("a frying pan",),
    "spatula": ("a spatula",),
    "kepçe": ("a ladle",),
    "süzgeç": ("a strainer", "a sieve"),
    "tuzluk": ("a salt shaker",),
    "çaydanlık": ("a teapot", "a kettle"),
    "sürahi": ("a jug", "a pitcher"),
    "poşet": ("a plastic bag",),
    "karton kutu": ("a cardboard box", "a carton"),
    "konserve": ("a tin can", "a canned food tin"),
    "paket": ("a package", "a wrapped packet"),

    # -- yiyecek --
    "muz": ("a banana",),
    "elma": ("an apple",),
    "portakal": ("an orange",),
    "limon": ("a lemon",),
    "mandalina": ("a tangerine",),
    "çilek": ("a strawberry",),
    "üzüm": ("a bunch of grapes",),
    "armut": ("a pear",),
    "şeftali": ("a peach",),
    "domates": ("a tomato",),
    "salatalık": ("a cucumber",),
    "biber": ("a bell pepper",),
    "havuç": ("a carrot",),
    "patates": ("a potato",),
    "soğan": ("an onion",),
    "yumurta": ("an egg",),
    "ekmek": ("a loaf of bread", "a slice of bread"),
    "simit": ("a bagel", "a sesame bread ring"),
    "sandviç": ("a sandwich",),
    "pizza": ("a slice of pizza",),
    "hamburger": ("a hamburger",),
    "çikolata": ("a chocolate bar",),
    "bisküvi": ("a biscuit", "a cookie"),
    "cips": ("a bag of potato chips",),
    "dondurma": ("an ice cream cone",),
    "şeker": ("a piece of candy",),

    # -- alet --
    "tornavida": ("a screwdriver",),
    "çekiç": ("a hammer",),
    "pense": ("a pair of pliers",),
    "ingiliz anahtarı": ("a wrench", "a spanner"),
    "matkap": ("a power drill",),
    "metre": ("a tape measure",),
    "vida": ("a screw",),
    "çivi": ("a nail",),
    "testere": ("a saw",),
    "maket bıçağı": ("a utility knife", "a box cutter"),
    "fırça": ("a paintbrush",),
    "rulo": ("a paint roller",),
    "süpürge": ("a broom",),
    "bez": ("a cleaning cloth", "a rag"),
    "sprey": ("a spray bottle", "an aerosol can"),
    "kova": ("a bucket",),
    "makara": ("a spool of thread",),
    "ip": ("a piece of rope", "a coil of string"),

    # -- oyun, spor, muzik --
    "top": ("a ball",),
    "futbol topu": ("a soccer ball",),
    "basketbol topu": ("a basketball",),
    "tenis topu": ("a tennis ball",),
    "raket": ("a tennis racket", "a ping pong paddle"),
    "oyun kağıdı": ("a playing card", "a deck of cards"),
    "zar": ("a dice", "a pair of dice"),
    "oyuncak ayı": ("a teddy bear",),
    "oyuncak araba": ("a toy car",),
    "yapboz": ("a jigsaw puzzle piece",),
    "balon": ("a balloon",),
    "gitar": ("an acoustic guitar",),
    "keman": ("a violin",),
    "flüt": ("a flute",),
    "mızıka": ("a harmonica",),
    "davul bagetı": ("a drumstick",),

    # -- ev, digerleri --
    "vazo": ("a vase",),
    "saksı": ("a flower pot",),
    "çiçek": ("a flower", "a single rose"),
    "ayna": ("a hand mirror",),
    "çerçeve": ("a picture frame",),
    "saat": ("a clock", "an alarm clock"),
    "lamba": ("a table lamp",),
    "ampul": ("a light bulb",),
    "priz": ("a power strip", "an electrical plug"),
    "kilit": ("a padlock",),
    "makbuz": ("a receipt", "a paper receipt"),
    "bilet": ("a ticket",),
    "sırt çantası": ("a backpack",),
    "el çantası": ("a handbag",),
    "valiz": ("a suitcase",),
}


# --- Negatif siniflar --------------------------------------------------------

# Bunlar "nesne" degil. SigLIP softmax'i listedeki en iyi adayi secer -- yani
# bos ele de mutlaka bir isim verir. Cozum, bos elin gercekten benzedigi seyleri
# listeye koymak: kazanan bunlardan biriyse "elde bir sey yok" denir.
#
# Bu, etiketler.ELDE_OLMAZ listesinin acik sozlukteki karsiligi. Fark su: orada
# dedektorun bulduklarini eliyorduk, burada modelin kendi "hicbir sey" cevabini
# verebilmesini sagliyoruz.
BOSTA = {
    "bos el": (
        "an empty human hand",
        "a bare hand with nothing in it",
        "an open empty palm",
    ),
    # Yumruk ayri bir negatif: acik elden bambaska gorunuyor ve olcumde en cok
    # yanlis pozitifi o uretti (bos el 20/20 dogruyken yumruk 12/20'ye
    # dusuyordu; "mendil", "civi", "lamba", "kolye" cikiyordu). Tek bir
    # "a closed empty fist" ifadesi yetmedi, yumrugun farkli gorunumleri ayri
    # ayri yazildi.
    "yumruk": (
        "a clenched fist",
        "a closed empty fist",
        "a fist with the knuckles facing the camera",
        "the back of a closed hand",
        "a raised fist",
    ),
    "parmak": ("a human finger", "pointing fingers", "a human thumb"),
    "kol": ("a human arm", "a wrist", "a human face"),
    # Arkadan isik: el patlamis beyaz bir pencerenin onunde koyu bir siluet
    # oluyor. Bu goruntuler sozlukteki koyu ince cisimlere (civi, kalem) ve
    # kumaslara benziyordu; siluetin kendisini bir sinif yapmak dogru cevabi
    # "hicbir sey" tarafina cekiyor.
    "siluet": (
        "a dark silhouette of a hand against a bright window",
        "a backlit hand with no visible detail",
        "an overexposed bright background",
    ),
    "arka plan": (
        "a blurry background",
        "an empty wall",
        "an out of focus room",
        "a piece of furniture",
        "a ceiling lamp",
    ),
    "kumas": ("a piece of clothing", "a shirt sleeve", "a textile fabric"),
    "masa": ("a desk surface", "a wooden table top"),
}


# --- Turetilmis tablolar -----------------------------------------------------


def girdiler():
    """Sozlugun tamami: (turkce_ad, ingilizce_obekler, negatif_mi) uclulari.

    gomu_uret.py bunu gezip metin gomulerini uretir; sira gomu dosyasindaki
    satir sirasiyla ayni olmak zorunda oldugu icin tek yerden veriliyor.
    """
    for tr, obekler in NESNELER.items():
        yield tr, obekler, False
    for tr, obekler in BOSTA.items():
        yield tr, obekler, True


def adlar():
    """Gomu dosyasindaki satir sirasiyla Turkce adlar."""
    return [tr for tr, _, _ in girdiler()]


def negatif_maskesi():
    """adlar() ile ayni sirada: bu satir negatif (elde bir sey yok) mi?"""
    return [neg for _, _, neg in girdiler()]


def imza():
    """Sozlugun icerik imzasi.

    gomu.npz'nin hangi sozlukten uretildigini isaretler; sozluk degisip de gomu
    yenilenmediginde acik_sozluk.py bunu fark edip uyarir (yoksa etiketler
    sessizce kayar ve hata bulunmasi cok zor olur).
    """
    import hashlib

    ozet = hashlib.sha256()
    for tr, obekler, neg in girdiler():
        ozet.update(f"{tr}|{'|'.join(obekler)}|{neg}\n".encode("utf-8"))
    for kalip in KALIPLAR:
        ozet.update(f"{kalip}\n".encode("utf-8"))
    return ozet.hexdigest()[:16]
