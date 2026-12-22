"""Adim 3: Elde tutulan nesneyi tanima.

Kamerada eli bulur, elin *tuttugu* nesneyi kutu icine alir, adini yazar ve
istenirse sesli soyler.

Nasil calisiyor
---------------
Uc model birlikte kullaniliyor:

  1. HandLandmarker (21 nokta) -> el kutusu, kavrama noktasi, kac parmagin
     kivrik oldugu. Ana dongude her karede calisir (~12 ms).
  2. EfficientDet (80 COCO sinifi) -> nesnenin NEREDE oldugunu onerir.
  3. Isimlendirici -> NE oldugunu soyler. Iki secenek var:
       SigLIP2 (acik sozluk, varsayilan)  sozluk.py'deki liste, ~17/78 ms
       EfficientNet (1000 ImageNet sinifi) eski yol, --acik yok ile

Isbolumu onemli. Ilk surumde ismi de dedektor koyuyordu ve elde ne olursa olsun
"dis fircasi" ya da "cep telefonu" cikiyordu: EfficientDet'in siniflandirma
basligi, karenin cogunu elin kapladigi bir goruntude COCO'nun "elle tutulan
sey" siniflarina kayiyor. Isimlendirme ayri bir modele verilince bu kayma bitti.

Neden acik sozluk
-----------------
EfficientNet'in 1000 sinifi sabit: "kalem" diye bir sinif yok, "sarj kablosu"
yok, "kart" yok. Bu nesneler yapisal olarak taninamiyordu -- esik ayariyla
duzelecek bir sey degil, sozlukte karsiligi yok. SigLIP zero-shot calisiyor,
yani sozluk sozluk.py'deki liste; oraya bir satir yazmak yeni bir nesneyi
taninabilir kilmaya yetiyor.

Olcum (bkz. PROJE.md "Acik sozluge gecis"): iki ayri kalem karesinde eski boru
hatti sessiz kalirken SigLIP "kalem" %88 ve %97 dedi. Ustelik base boyu eski
kurulumdan daha da hizli (~85 ms / ~105 ms), cunku SigLIP acikken EfficientNet
hic calistirilmiyor -- olcumde tek bir karar bile degistirmedi.

Dedektor tam kareyle degil, elin etrafindan alinan *kare* bir odak bolgesiyle
beslenir. Olcumde fark buyuk: elde tutulan bir telefon tam karede %23 guvenle
(yani esigin altinda) gorunurken, 2,8 kat odak kirpimiyla %79'a cikiyor. Kirpim
ayrica arka plandaki esyalarin yanlislikla "elde" sayilmasini da onluyor.

Odaktaki kutular su uc olcunun toplamiyla siralanir: kavrama noktasina yakinlik
+ el kutusuyla ortusme + modelin guveni. Elden cok buyuk kutular ve tutulmasi
mumkun olmayan siniflar (masa, sandalye, kisi) bastan elenir. Ilk birkac aday
sirayla siniflandiriciya goturulur; iki model ayni Turkce ada varinca durulur.

Isim koyma kurallari (bkz. PROJE.md "Iki modelin uzlasmasi"):
  - Iki model uyusuyorsa      -> kesin sonuc
  - Siniflandirici hem kendi esigini hem dedektorun guvenini asiyorsa -> onun adi
  - Dedektor cok eminse (>= %55) -> onun adi (makas, catal gibi ImageNet'te
    olmayan nesnelerin tek sansi)
  - Ikisi de zayifsa          -> "belki: ..." (gri yazilir, sesli soylenmez) ya
    da hicbir sey. Dedektorun zayif tahminine tek basina hic itibar edilmez.

Acik sozluk acikken kurallar _acikla_karar'da; ek olarak SigLIP "elde bir sey
yok" cevabini kendisi verebiliyor (sozlukte bos el / parmak / arka plan gibi
negatif siniflar yarisiyor). EfficientNet'in yapamadigi sey buydu: her zaman
bir isim uretmek zorundaydi, sessizlige ancak esikle karar verebiliyorduk.

Hiz
---
Tanima (2 + 3) ayri bir is parcaciginda doner. Goruntu kameranin hizinda
(~30 FPS) akmaya devam ederken tanima ~12-16 Hz calisir; ana dongu son sonucu
kullanir. Iki el varken eller sirayla islenir. Etiket, ust uste birkac tanima
turunda ayni cikmadan ekrana yazilmaz -- isim titremesin, ses tekrar tekrar
okunmasin diye.

Tuslar
------
  q / ESC : cikis
  s       : sesi ac / kapat
  d       : ayrintili gorunum (tum kutular, ham skorlar, kirpma bolgesi)
  b       : ust bilgi cubugunu gizle / goster
"""

import argparse
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

import etiketler
import ortak
from ortak import yazici
from seslendirme import Seslendirici

# acik_sozluk onnxruntime cekiyor (~1 sn import); yalniz --acik verilince yuklenir.
acik_sozluk = None

PENCERE = "Elde Ne Var? - Adim 3 (q: cikis)"

# --- Ayarlar -----------------------------------------------------------------

MAKS_EL = 2

# El algilama guveni. 0.5 -> 0.2 OLCULDU: 164 karelik kumede el bulunamayan
# kare 37'den 29'a indi (%23 -> %18), yanlis el tespiti gorulmedi. Kalan
# kayiplarin sebebi esik degil cekim: kamera tavana bakiyor, el patlamis bir
# pencerenin onunde siluet oluyor ve cogu karede cerceveden tasiyor. Goruntu
# on islemesi (CLAHE, gama, otomatik parlatma) denendi, HICBIRI KAZANDIRMADI --
# hepsi notr ya da daha kotu (bkz. PROJE.md "Denenip vazgecilenler").
EL_GUVENI = 0.2

# Odak bolgesi: dedektore tam kare degil, elin etrafindan kirpilmis bolge
# verilir. Olcum (bkz. PROJE.md "Neden odak kirpimi"): tam karede kacirilan bir
# telefon, 2,8 kat kirpimla %77 guvenle bulunuyor. Kirpim ayrica arka plandaki
# nesnelerin yanlislikla "elde" sayilmasini da onluyor.
ODAK_KAT = 2.8               # kirpimin kenari = bu kat * el boyu
ODAK_EN_AZ = 200             # px: cok uzaktaki el icin alt sinir
ODAK_HEDEF = 320             # px: kirpim hep bu boya olceklenir (modelin girdisi)
# Kirpim *kare* olmali ve sabit boya getirilmeli. Olcumde dedektor ayni sahneyi
# 640x480 verildiginde kaciriyor, 480x360 verildiginde buluyordu; kare girdide
# bu kararsizlik kayboluyor (dikdortgen girdi model icinde bozularak
# olcekleniyor). Kenara denk gelen kirpim kirpilmaz, cerceve icine kaydirilir.
# Kat degeri de olculdu: 2.4 nesneyi kesiyor (%0), 2.8 en iyisi (%77),
# 3.4 zayifliyor (%69).

# Dedektor artik ismi koymaz, yalnizca NEREDE oldugunu onerir. Ilk surumde
# etiketi de ondan aliyorduk ve elde ne varsa "dis fircasi" ya da "cep telefonu"
# cikiyordu: EfficientDet'in siniflandirma basligi, elin bastirdigi bir goruntude
# COCO'nun "el aleti" siniflarina kayiyor. Isimlendirme artik 1000 sinifli
# EfficientNet'e ait; o da nesnenin kendi kutusuna bakiyor, ele degil.
DEDEKTOR_ESIGI = 0.15        # bolge onerisi icin dusuk esik yeter
ELDE_PUAN_ESIGI = 0.34       # yakinlik + ortusme + guven bilesigi
KUTU_EL_ORANI = 9.0          # kutu, el kutusunun bu katindan buyukse elde degildir
KUTU_ODAK_ORANI = 0.75       # odak bolgesinin bu kadarindan buyuk kutular elenir
KUTU_PAYI = 0.14             # siniflandirmadan once kutunun etrafina eklenen pay

# Isimlendirme esikleri
SINIF_ESIGI = 0.30           # siniflandirici tek basina karar verebilir
SINIF_BELKI_ESIGI = 0.20     # bu aralik "belki" diye yazilir, sesli soylenmez
SINIF_USTUNLUK = 0.60        # siniflandirici, dedektorun guveninin bu katini
                             # gecmeden onun onune gecemez. Olcumde bir telefonu
                             # dedektor %80 ile "cep telefonu" derken
                             # siniflandirici %38 ile "muzik calar" diyordu;
                             # bu carpan olmadan zayif tahmin kazaniyordu.
DEDEKTOR_TEK_BASINA = 0.55   # siniflandirici desteklemezse dedektorun tek basina
                             # isim koyabilmesi icin gereken guven. Bunun altini
                             # kabul etmek "her seye dis fircasi/cep telefonu"
                             # demenin ta kendisiydi.
SINIF_SUPHELI_ESIGI = 0.50   # bos elin sik karistirdigi siniflar icin
SINIF_HAM_ESIGI = 0.55       # sozlukte olmayan sinifi ingilizce yazmak icin
ADAY_SAYISI = 3              # kac dedektor kutusu denenir (erken cikisli)

# El cevresi kirpimi (dedektor hicbir kutu onermediginde kullanilir). Bu yol en
# zayifi -- goruntunun cogu el -- o yuzden esigi daha yuksek.
KIRPMA_KAT = 1.7             # kirpilan karenin kenari = bu kat * el boyu
KIRPMA_EN_AZ = 112           # px
ELSIZ_SINIF_ESIGI = 0.38

# --- Acik sozluk (SigLIP) esikleri -------------------------------------------
#
# SigLIP acikken isim koyma isi ona gecer: sozlugu sabit degil, sozluk.py'de
# yazdigimiz liste (bkz. acik_sozluk.py). EfficientNet kapatilmadiysa ikinci oy
# olarak calismaya devam eder ve uyusma esikleri dusurur.
#
# Bu esikler SigLIP'in softmax olasiliklari icin; EfficientNet'inkilerle ayni
# olcekte degiller, o yuzden ayri sabitler. Hepsi ayar_tara.py ile taranabilir.
ACIK_ADAY_SAYISI = 2         # acik sozlukte dedektor adaylarindan kac tanesi
                             # denenir. 3 yerine 2: el cevresi kirpimi artik
                             # tam yetkili bir aday oldugundan ucuncu dedektor
                             # kutusu nadiren kazaniyor, maliyeti ise her karede
                             # bir SigLIP cagrisi.
ACIK_ERKEN_CIKIS = 0.60      # bir aday bu kadar eminse geri kalanlara bakilmaz
                             # (el cevresi kirpimi da dahil). Tipik karede tek
                             # cagriyla bitiyor.
ACIK_ESIGI = 0.35            # tek basina kesin karar verebilir
ACIK_UYUSMA_ESIGI = 0.15     # baska bir model ayni seyi diyorsa bu kadari yeter
ACIK_BELKI_ESIGI = 0.35      # bu aralik "belki" diye yazilir, seslendirilmez.
                             # 0.18 -> 0.35 ayar_tara.py'den: 164 karelik kumede
                             # bos el yanlis pozitifleri 14'ten 0'a indi, diger
                             # gruplardan kayip bir kare. base ve so400m ayni
                             # degerde bulustu.
ACIK_DEDEKTOR_TEK = 0.75     # SigLIP kararsizken dedektorun tek basina isim
                             # koyabilmesi icin gereken guven. Kapali sozlukteki
                             # karsiligi (DEDEKTOR_TEK_BASINA) 0.55'ti, cunku
                             # ImageNet'in bosluklarini kapatan tek yol oydu.
                             # SigLIP o bosluklari zaten dolduruyor, buna karsilik
                             # dedektor bos yumruga %75 guvenle "saat" diyebiliyor
                             # (olcumde sessizlik grubundaki yanlislarin yarisi).
                             # 1.0 verilirse kural tamamen kapanir.
ACIK_NEGATIF_ESIGI = 0.40    # negatif siniflarin toplami bunu gecerse sessizlik.
                             # 0.55 -> 0.40 ayar_tara.py'den (base'de kazandirdi,
                             # so400m'de fark etmedi).
                             # SigLIP'in EfficientNet'te olmayan yetenegi:
                             # "elde bir sey yok" cevabini kendisi verebiliyor.
ACIK_MASKE = False           # el piksellerini soldurmak: OLCULDU, ZARARLI.
                             # Ten dokusunun siniflandiriciyi saptirdigi
                             # dusuncesiyle denendi. Ince cisimlerde tam ters
                             # etki yapiyor, cunku yumrukla tutulan bir kalem
                             # elin disbukey zarfinin *icinde* kaliyor: maske
                             # gormek istedigimiz seyi siliyor.
                             #   kalem_1  maskesiz "kalem" %88 -> maskeli %28
                             #   kalem_2  maskesiz "kalem" %96 -> maskeli sessiz
                             # Kod acik_sozluk.el_maskele'de duruyor; buyuk
                             # nesnelerde ise yarayabilir, ayar_tara.py taras1n.

# Kararlilik: tanima tek elde ~12 Hz doner, 8'lik pencere ~0,7 saniye demek.
ISTIKRAR_PENCERE = 8
ISTIKRAR_ORANI = 0.5
ISTIKRAR_UNUTMA = 1.2        # sn: bu sureden eski tahminler sayilmaz
SES_TEKRAR_BEKLEME = 2.5     # sn: ayni nesne bu sureden once tekrar soylenmez
KUTU_YUMUSATMA = 0.45        # cizilen kutunun yeni olcume yaklasma hizi

# Renkler (BGR)
ANA = (120, 224, 0)
VURGU = (0, 200, 255)
BELIRSIZ = (150, 150, 150)
SOLUK = (170, 170, 170)
ZEMIN = (28, 28, 28)
UYARI = (60, 60, 220)

# Landmark indeksleri
BILEK = 0
BASPARMAK_UC = 4
ISARET_PIP, ISARET_UC = 6, 8
ORTA_MCP, ORTA_PIP, ORTA_UC = 9, 10, 12
YUZUK_PIP, YUZUK_UC = 14, 16
SERCE_PIP, SERCE_UC = 18, 20

EL_BAGLANTI = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


# --- Veri yapilari -----------------------------------------------------------


@dataclass
class El:
    """Bir elin, nesne aramasi icin gereken ozeti."""
    taraf: str                    # "Sag" / "Sol"
    kutu: tuple                   # piksel (x1, y1, x2, y2)
    kavrama: tuple                # piksel (x, y) - nesnenin durdugu nokta
    olcek: float                  # piksel - elin buyuklugu
    kivrik: int                   # kac parmak kapali (0-4)
    noktalar: list = field(repr=False, default_factory=list)


@dataclass
class Bulgu:
    """Bir elde tespit edilen nesne."""
    kutu: tuple
    tr: str                       # ekranda yazilan ad
    en: str                       # modelin ham etiketi
    skor: float
    kaynak: str                   # "dedektor" | "siniflandirici" | "acik" | "acik+..."
    emin: bool = True             # False ise "belki" diye yazilir, seslendirilmez
    # Acik sozluk aciksa ilk 5 sinif: [(ad | None, olasilik)]. EtiketIstikrari
    # bunlari pencere boyunca toplar: tek karenin argmax'ini oylamak yerine
    # olasiliklari biriktirmek, kararsiz karelerdeki ikinci-ucuncu seceneklerin
    # bilgisini de kullanir. None negatif sinif ("elde bir sey yok") demek.
    ilk: list = field(default=None, repr=False)


# --- Geometri ----------------------------------------------------------------


def _alan(kutu):
    return max(0.0, kutu[2] - kutu[0]) * max(0.0, kutu[3] - kutu[1])


def _kesisim_alani(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _noktanin_kutuya_uzakligi(nokta, kutu):
    """Nokta kutunun icindeyse 0, disindaysa en kisa mesafe (piksel)."""
    dx = max(kutu[0] - nokta[0], 0.0, nokta[0] - kutu[2])
    dy = max(kutu[1] - nokta[1], 0.0, nokta[1] - kutu[3])
    return math.hypot(dx, dy)


def _bulgu_agirligi(bulgu):
    """Adaylar arasi kiyas: once kesinlik, sonra uzlasma, sonra guven.

    Uzlasma ("+" iceren kaynak) guvenden once gelir: iki bagimsiz modelin ayni
    ada varmasi, tek bir modelin biraz daha yuksek skorundan daha guclu bir
    kanit. Yoksa el cevresi kirpiminin yuksek softmax'i, dedektorle dogrulanmis
    bir sonucu ezebiliyor.
    """
    return (1.0 if bulgu.emin else 0.0,
            1.0 if "+" in bulgu.kaynak else 0.0,
            bulgu.skor)


def _mesafe3(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def kivrik_parmak_sayisi(dunya):
    """Kac parmagin kapali oldugu. 3B "world" noktalar kullanilir.

    2B goruntu koordinatlari el kameraya dogru donunce yaniltiyor (asagi bakan
    bir elde butun parmaklar kapali gorunuyordu); 3B geometri yonelimden
    bagimsiz calisir. Ayni yontem hand_mouse.py'de de kullaniliyor.
    """
    kivrik = 0
    for uc, pip in ((ISARET_UC, ISARET_PIP), (ORTA_UC, ORTA_PIP),
                    (YUZUK_UC, YUZUK_PIP), (SERCE_UC, SERCE_PIP)):
        if _mesafe3(dunya[BILEK], dunya[uc]) <= _mesafe3(dunya[BILEK], dunya[pip]) * 1.05:
            kivrik += 1
    return kivrik


def elleri_coz(sonuc, genislik, yukseklik):
    """HandLandmarker ciktisini El listesine cevirir."""
    eller = []
    kullanilan = set()
    for i, noktalar in enumerate(sonuc.hand_landmarks):
        xs = [n.x * genislik for n in noktalar]
        ys = [n.y * yukseklik for n in noktalar]
        kutu = (min(xs), min(ys), max(xs), max(ys))
        olcek = max(kutu[2] - kutu[0], kutu[3] - kutu[1], 1.0)

        # Kavrama noktasi: basparmak ucu, isaret/orta parmak uclari ve avuc
        # ortasinin ortalamasi. Tutulan nesne pratikte tam buraya oturuyor.
        secilen = (BASPARMAK_UC, ISARET_UC, ORTA_UC, ORTA_MCP)
        kavrama = (
            sum(noktalar[j].x for j in secilen) / len(secilen) * genislik,
            sum(noktalar[j].y for j in secilen) / len(secilen) * yukseklik,
        )

        taraf = "El"
        if i < len(sonuc.handedness) and sonuc.handedness[i]:
            # Goruntu aynalandigi icin model "Left" derken kullanicinin sag eli
            # kastediliyor; kullaniciya gore isimlendiriyoruz.
            taraf = "Sag" if sonuc.handedness[i][0].category_name == "Left" else "Sol"

        # Taraf adi hem sozluk anahtari hem ekran etiketi; model iki eli de ayni
        # tarafa koyarsa birbirlerinin sonucunu ezmesinler.
        if taraf in kullanilan:
            taraf = f"{taraf} {i + 1}"
        kullanilan.add(taraf)

        kivrik = 0
        if i < len(sonuc.hand_world_landmarks):
            kivrik = kivrik_parmak_sayisi(sonuc.hand_world_landmarks[i])

        eller.append(El(taraf=taraf, kutu=kutu, kavrama=kavrama, olcek=olcek,
                        kivrik=kivrik, noktalar=noktalar))
    return eller


def _kare_pencere(el, genislik, yukseklik, kat, en_az):
    """Kavrama noktasi merkezli KARE pencere.

    Cerceve kenarina denk geldiginde pencere kirpilmaz, iceri kaydirilir:
    modele hep kare bir goruntu gitsin diye (dikdortgen girdi olceklenirken
    bozuluyor ve algilama isabeti dusuyor).
    """
    kenar = int(min(max(en_az, kat * el.olcek), genislik, yukseklik))
    x1 = int(min(max(0, el.kavrama[0] - kenar / 2), genislik - kenar))
    y1 = int(min(max(0, el.kavrama[1] - kenar / 2), yukseklik - kenar))
    return x1, y1, x1 + kenar, y1 + kenar


def odak_bolgesi(el, genislik, yukseklik):
    """Dedektore verilecek bolge: el + etrafinda nesneye yetecek kadar pay."""
    return _kare_pencere(el, genislik, yukseklik, ODAK_KAT, ODAK_EN_AZ)


def kirpma_bolgesi(el, genislik, yukseklik):
    """Siniflandiriciya verilecek daha dar bolge."""
    return _kare_pencere(el, genislik, yukseklik, KIRPMA_KAT, KIRPMA_EN_AZ)


# --- Tanima motoru -----------------------------------------------------------


@dataclass
class TanimaSonucu:
    """Motorun son turundan cikanlar."""
    bulgular: dict = field(default_factory=dict)     # taraf -> Bulgu
    algilamalar: list = field(default_factory=list)  # (kutu, ad, skor) - ayrinti
    odak: tuple = None                               # islenen kirpma bolgesi
    islenen: str = None                              # bu turda bakilan el
    sayac: int = 0
    hz: float = 0.0


class TanimaMotoru:
    """Nesne algilama + siniflandirmayi ayri bir is parcaciginda yurutur.

    Ana dongu her karede `gonder()` cagirir; motor mesgulse kare sessizce
    atlanir (kuyruk birikmez, hep en yeni kare islenir). Sonuclar `oku()` ile
    alinir.

    Bir turda tek bir el islenir. Dedektor cagrisi girdi boyundan bagimsiz
    olarak ~45 ms surdugunden, iki eli ayni turda islemek tanima hizini yariya
    dusururdu; siraya koymak tek el varken tam hizi korur.
    """

    def __init__(self, dedektor_yolu, sinif_yolu, acik=None, eski_sinif=False):
        # acik: AcikSozlukSiniflandirici ya da None. Verilirse ismi o koyar.
        #
        # eski_sinif: acik sozluk varken EfficientNet de calissin mi. OLCULDU,
        # KATKI VERMIYOR: uc deneme goruntusunde, iki model boyunda ve dort
        # kurulumda cikan isim ve skor birebir ayni kaldi; maliyeti aday basina
        # ~30 ms. Sebep basit -- SigLIP'in sozlugu ImageNet'in elde tutulabilir
        # siniflarini zaten kapsiyor ve bu sahnede daha iyi kalibre. Varsayilan
        # kapali, --iki-sinif ile acilir.
        self.acik = acik
        self.eski_sinif = eski_sinif or acik is None

        # IMAGE kipi, VIDEO degil: dedektorun girdisi elle birlikte kayan ve
        # yeniden olceklenen bir kirpim, yani tutarli bir video akisi degil.
        # VIDEO kipinde ardisik kareler arasinda kurulan baglanti burada yarar
        # yerine zarar veriyor (ayni sahne bazi turlarda kaciriliyordu).
        self._dedektor = vision.ObjectDetector.create_from_options(
            vision.ObjectDetectorOptions(
                base_options=BaseOptions(model_asset_path=str(dedektor_yolu)),
                running_mode=vision.RunningMode.IMAGE,
                score_threshold=DEDEKTOR_ESIGI,
                max_results=12,
            )
        )
        self._siniflandirici = vision.ImageClassifier.create_from_options(
            vision.ImageClassifierOptions(
                base_options=BaseOptions(model_asset_path=str(sinif_yolu)),
                running_mode=vision.RunningMode.IMAGE,
                max_results=5,
            )
        )

        self._giris = None
        self._giris_kilit = threading.Lock()
        self._olay = threading.Event()

        self._sonuc_kilit = threading.Lock()
        self._sonuc = TanimaSonucu()
        self._bulgular = {}          # taraf -> Bulgu (turlar arasi korunur)
        self._sira = 0               # iki el varken sirayla isle

        self._calisiyor = True
        self._is = threading.Thread(target=self._dongu, daemon=True)
        self._is.start()

    # --- ana dongu ile alisveris ---

    def gonder(self, rgb, eller):
        with self._giris_kilit:
            self._giris = (rgb, eller)
        self._olay.set()

    def oku(self):
        with self._sonuc_kilit:
            return self._sonuc

    def kapat(self):
        self._calisiyor = False
        self._olay.set()
        if self._is.is_alive():
            self._is.join(timeout=1.5)
        for kaynak in (self._dedektor, self._siniflandirici):
            try:
                kaynak.close()
            except Exception:
                pass

    # --- is parcacigi ---

    def _dongu(self):
        while self._calisiyor:
            if not self._olay.wait(timeout=0.2):
                continue
            self._olay.clear()
            with self._giris_kilit:
                giris, self._giris = self._giris, None
            if giris is None:
                continue

            baslangic = time.time()
            try:
                sonuc = self._isle(*giris)
            except Exception:
                # Tek bir karedeki hata uygulamayi dusurmesin; bir sonraki tur
                # zaten yeniden dener.
                continue
            gecen = time.time() - baslangic

            with self._sonuc_kilit:
                sonuc.sayac = self._sonuc.sayac + 1
                # El yokken tur bos gecer; o turlar tanima hizini sisirmesin.
                sonuc.hz = (0.8 * self._sonuc.hz + 0.2 * (1.0 / max(1e-6, gecen))
                            if sonuc.islenen else self._sonuc.hz)
                self._sonuc = sonuc

    def _isle(self, rgb, eller):
        yukseklik, genislik = rgb.shape[:2]
        if not eller:
            self._bulgular = {}
            return TanimaSonucu()

        # Sirayla tek el: iki el varken her tur digerine gecer.
        self._sira = (self._sira + 1) % len(eller)
        el = eller[self._sira]
        acik_taraflar = {e.taraf for e in eller}
        self._bulgular = {t: b for t, b in self._bulgular.items() if t in acik_taraflar}

        bulgu, odak, ham = self.tek_el_tani(rgb, el)

        if bulgu is None:
            self._bulgular.pop(el.taraf, None)
        else:
            self._bulgular[el.taraf] = bulgu

        return TanimaSonucu(bulgular=dict(self._bulgular), algilamalar=ham,
                            odak=odak, islenen=el.taraf)

    def tek_el_tani(self, rgb, el):
        """Bir el icin bastan sona tanima. Doner: (bulgu, odak, ham_algilamalar).

        Hem canli dongu hem olcum araclari bunu cagirir; boylece olculen sey ile
        calisan sey ayni kod olur. (Eskiden olcum.py motorun ic metotlarini tek
        tek cagiriyordu ve iki yol birbirinden kayabiliyordu.)
        """
        yukseklik, genislik = rgb.shape[:2]
        odak = odak_bolgesi(el, genislik, yukseklik)
        ham = self._odakta_algila(rgb, odak)

        adaylar = self._adaylari_sirala(el, ham, odak)
        bulgu = self._adaylari_tani(rgb, adaylar, el)

        # El cevresi kirpimi. EfficientNet'te bu yalnizca dedektor hicbir sey
        # onermediginde denenen son careydi; acik sozlukte tam yetkili bir aday.
        #
        # Sebep olcumden: dedektorun COCO'da karsiligi olmayan bir nesne icin
        # onerdigi kutu genelde yanlis yerde oluyor (kalem icin "toothbrush",
        # "scissors"). O kutuya bakan SigLIP dogal olarak sacmaliyor; ama elin
        # kendi cevresine bakinca "kalem %88" diyor. Yani kotu bir aday varken
        # el cevresini hic denememek, tam da sozlukte olmayan nesneleri --
        # asil kazanmak istedigimiz durumu -- kaybettiriyordu.
        #
        # Yanlis pozitif riski eskisi kadar buyuk degil: SigLIP'in sozlugunde
        # negatif siniflar var, bos ele "bos el" diyebiliyor.
        yeterli = (bulgu is not None and bulgu.emin
                   and bulgu.skor >= ACIK_ERKEN_CIKIS)
        if (self.acik is not None and not yeterli) or bulgu is None:
            cevre = self._el_cevresini_tani(el, rgb, genislik, yukseklik)
            if cevre is not None and (
                    bulgu is None
                    or _bulgu_agirligi(cevre) > _bulgu_agirligi(bulgu)):
                bulgu = cevre
        return bulgu, odak, ham

    def _odakta_algila(self, rgb, odak):
        """Odak bolgesini kirp, sabit boya olcekle, algila, kutulari kareye tasi."""
        x1, y1, x2, y2 = odak
        kenar = x2 - x1
        if kenar < 32:
            return []
        bolge = rgb[y1:y2, x1:x2]

        oran = ODAK_HEDEF / kenar
        yorum = cv2.INTER_LINEAR if oran >= 1.0 else cv2.INTER_AREA
        bolge = np.ascontiguousarray(
            cv2.resize(bolge, (ODAK_HEDEF, ODAK_HEDEF), interpolation=yorum))

        algilama = self._dedektor.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=bolge))

        ham = []
        for d in algilama.detections:
            if not d.categories:
                continue
            k = d.bounding_box
            kutu = (x1 + k.origin_x / oran, y1 + k.origin_y / oran,
                    x1 + (k.origin_x + k.width) / oran,
                    y1 + (k.origin_y + k.height) / oran)
            ham.append((kutu, d.categories[0].category_name,
                        float(d.categories[0].score)))
        return ham

    def _adaylari_sirala(self, el, ham, odak):
        """Odak bolgesindeki kutulari "elde olma" puanina gore siralar.

        Tek bir kutu secmek yetmiyor: olcumde bir bardagi tutan elde dedektor
        hem "cell phone" (%34) hem "cup" (%15) oneriyordu; yalniz en yuksek
        puanli aday denenince yanlis kutuya bakilmis oluyordu. Bu yuzden ilk
        birkac aday sirayla siniflandiriciya goturulur.
        """
        el_alan = max(1.0, _alan(el.kutu))
        odak_alan = max(1.0, _alan(odak))

        adaylar = []
        for kutu, ad, skor in ham:
            if ad in etiketler.ELDE_OLMAZ or ad == "???":
                continue
            kutu_alan = _alan(kutu)
            if kutu_alan <= 1.0:
                continue
            # Elden cok buyuk ya da odagin tamamini kaplayan sey elde olamaz.
            if kutu_alan > KUTU_EL_ORANI * el_alan or kutu_alan > KUTU_ODAK_ORANI * odak_alan:
                continue

            uzaklik = _noktanin_kutuya_uzakligi(el.kavrama, kutu)
            yakinlik = max(0.0, 1.0 - uzaklik / (0.9 * el.olcek))
            ortusme = _kesisim_alani(el.kutu, kutu) / min(el_alan, kutu_alan)
            if yakinlik <= 0.02 and ortusme < 0.12:
                continue

            puan = 0.40 * skor + 0.35 * yakinlik + 0.25 * min(1.0, ortusme)
            if puan >= ELDE_PUAN_ESIGI:
                adaylar.append((puan, kutu, ad, skor))

        adaylar.sort(key=lambda a: -a[0])
        sinir = ACIK_ADAY_SAYISI if self.acik is not None else ADAY_SAYISI
        return [(kutu, ad, skor) for _, kutu, ad, skor in adaylar[:sinir]]

    # --- 2. asama: adayin adini koy ---

    def _siniflandir(self, rgb, kutu):
        """Verilen kutuyu (kare hale getirip pay ekleyerek) siniflandirir.

        Doner: (kategoriler, sozlukteki_en_iyi) -- ikincisi (ad, tr, skor) ya da
        None. "Sozlukteki" derken elde tutulabilecek siniflar listesi kastediliyor
        (etiketler.IMAGENET_TR); model alakasiz bir sinifi one cikardiginda ilk
        bes icinde tutulabilir bir sey varsa o tercih edilir.
        """
        yukseklik, genislik = rgb.shape[:2]
        cx = (kutu[0] + kutu[2]) / 2
        cy = (kutu[1] + kutu[3]) / 2
        kenar = max(kutu[2] - kutu[0], kutu[3] - kutu[1]) * (1 + KUTU_PAYI)
        kenar = int(min(max(48, kenar), genislik, yukseklik))
        x1 = int(min(max(0, cx - kenar / 2), genislik - kenar))
        y1 = int(min(max(0, cy - kenar / 2), yukseklik - kenar))
        bolge = np.ascontiguousarray(rgb[y1:y1 + kenar, x1:x1 + kenar])

        sonuc = self._siniflandirici.classify(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=bolge))
        if not sonuc.classifications or not sonuc.classifications[0].categories:
            return [], None
        kategoriler = sonuc.classifications[0].categories

        for kategori in kategoriler:
            tr = etiketler.imagenet_tr(kategori.category_name)
            if tr is not None:
                return kategoriler, (kategori.category_name, tr,
                                     float(kategori.score))
        return kategoriler, None

    def _acik_tani(self, rgb, kutu, el):
        """Kutuyu acik sozlukle (SigLIP) tanir. Doner: AcikSonuc ya da None."""
        if self.acik is None:
            return None
        maske = (acik_sozluk.el_maskesi(rgb.shape, el)
                 if ACIK_MASKE and el is not None else None)
        return self.acik.kutuyu_tani(rgb, kutu, maske)

    def _adaylari_tani(self, rgb, adaylar, el=None):
        """Adaylari sirayla siniflandirir, en iyi sonucu dondurur.

        Iki model ust uste dustugu anda durulur; o durumdan daha iyisi yok.
        Cogu karede ilk aday zaten dogru cikar, yani ek siniflandirma cagrisi
        nadiren yapilir. (Toplu cagri bir secenek degil: DirectML'de 3'lu batch
        goruntu basina 125 ms, tek tek 78 ms -- bkz. acik_sozluk.py.)
        """
        en_iyi = None
        for kutu, coco_ad, coco_skor in adaylar:
            bulgu = self._kutuyu_tani(rgb, kutu, coco_ad, coco_skor, el)
            if bulgu is None:
                continue
            if "+" in bulgu.kaynak:                  # iki model uyustu
                return bulgu
            if bulgu.emin and bulgu.skor >= ACIK_ERKEN_CIKIS:
                return bulgu                         # zaten cok emin
            if en_iyi is None or _bulgu_agirligi(bulgu) > _bulgu_agirligi(en_iyi):
                en_iyi = bulgu
        return en_iyi

    def _acikla_karar(self, kutu, acik, coco_tr, coco_skor, sinif_tr):
        """Acik sozluk aciksa ismi bu koyar.

        SigLIP burada birincil isimlendiricidir: sozlugu sabit degil, bizim
        yazdigimiz liste. Dedektor ve (kapatilmadiysa) EfficientNet destekleyici
        oy olur; uyustuklarinda esik duser.
        """
        def yap(tr, skor, kaynak, emin=True):
            return Bulgu(kutu=kutu, tr=tr, en=acik.en, skor=skor, kaynak=kaynak,
                         emin=emin, ilk=acik.ilk)

        # 1) Model "elde bir sey yok" diyor. EfficientNet'in yapamadigi sey bu:
        #    bos elin benzedigi siniflar (bos el, parmak, arka plan) sozlukte
        #    yarisiyor, kazanirlarsa sessiz kaliriz.
        if acik.tr is None or acik.negatif >= ACIK_NEGATIF_ESIGI:
            return None

        # 2) Baska bir model ayni seyi soyluyor -> esik duser, ad daha ozgul
        #    olandan secilir ("su sisesi" > "sise").
        for diger, kaynak in ((coco_tr, "acik+dedektor"), (sinif_tr, "acik+sinif")):
            if diger and etiketler.uyusuyor(acik.tr, diger):
                if acik.skor >= ACIK_UYUSMA_ESIGI:
                    return yap(etiketler.daha_ozgul(acik.tr, diger),
                               max(acik.skor, coco_skor if "dedektor" in kaynak
                                   else acik.skor), kaynak)

        # 3) Tek basina yeterince emin
        if acik.skor >= ACIK_ESIGI:
            return yap(acik.tr, acik.skor, "acik")

        # 4) SigLIP kararsiz ama dedektor cok emin. Sozluge yazmayi unuttugumuz
        #    bir nesne icin son sans.
        if coco_tr and coco_skor >= ACIK_DEDEKTOR_TEK:
            return Bulgu(kutu=kutu, tr=coco_tr, en=coco_tr, skor=coco_skor,
                         kaynak="dedektor")

        # 5) Zayif ama tamamen bos da degil -> "belki", seslendirilmez
        if acik.skor >= ACIK_BELKI_ESIGI:
            return yap(acik.tr, acik.skor, "acik", emin=False)
        return None

    def _kutuyu_tani(self, rgb, kutu, coco_ad, coco_skor, el=None):
        """Dedektorun onerdigi kutuya isim verir.

        Sira onemli. Once iki modelin ayni seyi soyleyip soylemedigine bakilir;
        soyluyorlarsa sonuc kesin. Soylemiyorlarsa iki guven karsilastirilir --
        ama siniflandiricinin dedektoru gecmesi icin onun guveninin belirli bir
        katini asmasi gerekir (SINIF_USTUNLUK), yoksa zayif bir tahmin guclu bir
        tespiti eziyor.
        """
        coco_tr = etiketler.coco_tr(coco_ad) if coco_ad in etiketler.COCO_TR else None
        if coco_ad in etiketler.ELDE_OLMAZ:
            coco_tr = None

        if self.acik is not None:
            acik = self._acik_tani(rgb, kutu, el)
            sinif_tr = None
            if self.eski_sinif:
                _, sozlukte = self._siniflandir(rgb, kutu)
                sinif_tr = sozlukte[1] if sozlukte else None
            return self._acikla_karar(kutu, acik, coco_tr, coco_skor, sinif_tr)

        kategoriler, sozlukte = self._siniflandir(rgb, kutu)

        def yap(tr, en, skor, emin=True, kaynak="dedektor+sinif"):
            return Bulgu(kutu=kutu, tr=tr, en=en, skor=skor, kaynak=kaynak, emin=emin)

        if sozlukte is not None:
            sinif_ad, sinif_tr, sinif_skor = sozlukte
            supheli = sinif_ad in etiketler.SUPHELI

            # 1) Iki model ayni seyi soyluyor -> en guvenilir durum
            if etiketler.uyusuyor(coco_tr, sinif_tr):
                return yap(etiketler.daha_ozgul(coco_tr, sinif_tr), sinif_ad,
                           max(coco_skor, sinif_skor))

            # 2) Siniflandirici hem kendi esigini hem dedektoru geciyor
            esik = SINIF_SUPHELI_ESIGI if supheli else SINIF_ESIGI
            if sinif_skor >= max(esik, SINIF_USTUNLUK * coco_skor):
                return yap(sinif_tr, sinif_ad, sinif_skor, kaynak="siniflandirici")

            # 3) Dedektor cok emin. Siniflandiricinin sozlugunde olmayan
            #    nesneler (makas, dis fircasi, catal, klozet...) icin tek yol.
            if coco_tr and coco_skor >= DEDEKTOR_TEK_BASINA:
                return yap(coco_tr, coco_ad, coco_skor, kaynak="dedektor")

            # 4) Ikisi de zayif -> yalniz siniflandirici "belki" diyebilir.
            #    Dedektorun zayif tahminine hic itibar edilmez.
            if not supheli and sinif_skor >= SINIF_BELKI_ESIGI:
                return yap(sinif_tr, sinif_ad, sinif_skor, False, "siniflandirici")
            return None

        # Siniflandiricinin tutulabilir sinif sozlugunde hicbir sey yok
        if coco_tr and coco_skor >= DEDEKTOR_TEK_BASINA:
            return yap(coco_tr, coco_ad, coco_skor, kaynak="dedektor")
        if kategoriler and kategoriler[0].score >= SINIF_HAM_ESIGI:
            return yap(kategoriler[0].category_name, kategoriler[0].category_name,
                       float(kategoriler[0].score), kaynak="siniflandirici")
        return None

    def _el_cevresini_tani(self, el, rgb, genislik, yukseklik):
        """Dedektor hicbir kutu onermediginde elin etrafini siniflandirir.

        En zayif yol: goruntunun cogu el oldugu icin model kolayca yaniliyor.
        Bu yuzden hem en az bir parmagin kivrik olmasi hem de yuksek bir guven
        araniyor.
        """
        if el.kivrik < 1:
            return None      # tamamen acik el: bir sey tutmuyor

        x1, y1, x2, y2 = kirpma_bolgesi(el, genislik, yukseklik)
        if x2 - x1 < 32:
            return None

        if self.acik is not None:
            acik = self._acik_tani(rgb, (x1, y1, x2, y2), el)
            if acik.tr is None or acik.negatif >= ACIK_NEGATIF_ESIGI:
                return None
            # Dedektor hicbir sey onermedi: elin kendisi karenin cogunu
            # kapliyor, yani en zayif yol. Esik bir tik yukseltilir.
            if acik.skor >= ACIK_ESIGI:
                return Bulgu(kutu=(x1, y1, x2, y2), tr=acik.tr, en=acik.en,
                             skor=acik.skor, kaynak="acik", ilk=acik.ilk)
            if acik.skor >= ACIK_BELKI_ESIGI:
                return Bulgu(kutu=(x1, y1, x2, y2), tr=acik.tr, en=acik.en,
                             skor=acik.skor, kaynak="acik", emin=False,
                             ilk=acik.ilk)
            return None

        _, sozlukte = self._siniflandir(rgb, (x1, y1, x2, y2))
        if sozlukte is None:
            return None

        ad, tr, skor = sozlukte
        esik = SINIF_SUPHELI_ESIGI if ad in etiketler.SUPHELI else ELSIZ_SINIF_ESIGI
        if skor >= esik:
            return Bulgu(kutu=(x1, y1, x2, y2), tr=tr, en=ad, skor=skor,
                         kaynak="siniflandirici")
        if ad not in etiketler.SUPHELI and skor >= SINIF_ESIGI:
            return Bulgu(kutu=(x1, y1, x2, y2), tr=tr, en=ad, skor=skor,
                         kaynak="siniflandirici", emin=False)
        return None


# --- Kararlilik --------------------------------------------------------------


class EtiketIstikrari:
    """Ard arda gelen tahminlerden cogunlugu secer.

    Tek bir karede parlayip sonen tahminler ekrana yazilmaz; bir isim ancak
    pencerenin yarisinda ust uste cikarsa "kararli" sayilir. Nesne elden
    birakildiginda eski tahminler zaman asimiyla dusulur.
    """

    def __init__(self, pencere=ISTIKRAR_PENCERE, oran=ISTIKRAR_ORANI,
                 unutma=ISTIKRAR_UNUTMA):
        self.gecmis = deque(maxlen=pencere)
        self.oran = oran
        self.unutma = unutma
        self.cizilen_kutu = None

    def ekle(self, bulgu, simdi):
        self.gecmis.append((simdi, bulgu))

    def kararli(self, simdi):
        taze = [(t, b) for t, b in self.gecmis if simdi - t <= self.unutma]
        if len(taze) < 3:
            return None

        ad = (self._dagilimla_sec(taze) if self._dagilim_var(taze)
              else self._oylayarak_sec(taze))
        if ad is None:
            return None

        # Kazanan ismin en yeni olcumu (kutusu guncel olsun diye)
        for _, bulgu in reversed(taze):
            if bulgu is not None and bulgu.tr == ad:
                return self._kutuyu_yumusat(bulgu)
        return None

    @staticmethod
    def _dagilim_var(taze):
        return any(b is not None and b.ilk for _, b in taze)

    def _oylayarak_sec(self, taze):
        """Cogunluk oyu: bir isim pencerenin yarisinda cikmali."""
        sayim = {}
        for _, bulgu in taze:
            if bulgu is not None:
                sayim[bulgu.tr] = sayim.get(bulgu.tr, 0) + 1
        if not sayim:
            return None
        ad, adet = max(sayim.items(), key=lambda p: p[1])
        return ad if adet >= max(2, self.oran * len(taze)) else None

    def _dagilimla_sec(self, taze):
        """Olasilik toplama: argmax'lari oylamak yerine dagilimlari biriktirir.

        Oylama her kareden yalniz kazanani alir; ikinci-ucuncu seceneklerin
        bilgisi cope gider. Uc karede "kalem %30 / tornavida %28" cikan bir
        sahnede oylama beraberlik gorup susarken, olasiliklari toplamak kalemi
        ortaya cikarir. Cikmayan karelerde (bulgu None) hicbir sey eklenmez ama
        pencere uzunlugu ayni kalir, yani kararsizlik yine sessizlik uretir.
        """
        toplam = {}
        katki = 0
        for _, bulgu in taze:
            if bulgu is None or not bulgu.ilk:
                continue
            for ad, olasilik in bulgu.ilk:
                toplam[ad] = toplam.get(ad, 0.0) + olasilik
            katki += 1
        if katki < max(2, self.oran * len(taze)):
            return None

        ad, _ = max(toplam.items(), key=lambda p: p[1])
        return ad          # None ise negatif siniflar kazandi -> sessizlik

    def _kutuyu_yumusat(self, bulgu):
        """Kutuyu 12 Hz'de degil, akici sekilde tasi."""
        if self.cizilen_kutu is None:
            self.cizilen_kutu = bulgu.kutu
        else:
            k = KUTU_YUMUSATMA
            self.cizilen_kutu = tuple(
                onceki + k * (yeni - onceki)
                for onceki, yeni in zip(self.cizilen_kutu, bulgu.kutu)
            )
        return Bulgu(kutu=self.cizilen_kutu, tr=bulgu.tr, en=bulgu.en,
                     skor=bulgu.skor, kaynak=bulgu.kaynak, emin=bulgu.emin,
                     ilk=bulgu.ilk)

    def temizle(self):
        self.gecmis.clear()
        self.cizilen_kutu = None


class Anonscu:
    """Ayni nesneyi tekrar tekrar soylemeyi engeller."""

    def __init__(self, ses, bekleme=SES_TEKRAR_BEKLEME):
        self.ses = ses
        self.bekleme = bekleme
        self.son_ad = None
        self.son_gorulme = 0.0

    def guncelle(self, ad, simdi):
        """Yeni bir nesne kararli hale geldiyse soyler; soyledi mi doner."""
        if ad is None:
            # Nesne yeterince uzun sure kaybolduysa adi unut: geri gelince
            # yeniden soylensin.
            if self.son_ad and simdi - self.son_gorulme > self.bekleme:
                self.son_ad = None
            return False

        yeni = ad != self.son_ad
        self.son_ad = ad
        self.son_gorulme = simdi
        if yeni:
            self.ses.soyle(ad)
        return yeni


# --- Cizim -------------------------------------------------------------------


def bulgu_rengi(bulgu):
    """Kesin sonuc yesil, dedektor disi kaynak turuncu, belirsiz tahmin gri."""
    if not bulgu.emin:
        return BELIRSIZ
    return ANA if bulgu.kaynak == "dedektor" else VURGU


def bulgu_yazisi(bulgu):
    return bulgu.tr if bulgu.emin else f"belki: {bulgu.tr}"


def el_ciz(kare, el, tutuyor):
    renk = (70, 140, 30) if tutuyor else (110, 110, 110)
    yukseklik, genislik = kare.shape[:2]

    def piksel(i):
        return (int(el.noktalar[i].x * genislik), int(el.noktalar[i].y * yukseklik))

    for a, b in EL_BAGLANTI:
        cv2.line(kare, piksel(a), piksel(b), renk, 1, cv2.LINE_AA)
    for i in range(21):
        cv2.circle(kare, piksel(i), 2, renk, -1, cv2.LINE_AA)
    cv2.circle(kare, (int(el.kavrama[0]), int(el.kavrama[1])), 5, VURGU, 1, cv2.LINE_AA)


def etiket_ciz(kare, kutu, metin, alt_metin, renk):
    """Kutunun ustune ad + guven yazan bir serit koyar."""
    x1, y1, x2, y2 = [int(v) for v in kutu]
    ortak.kose_kutusu(kare, (x1, y1, x2, y2), renk, 2)

    boy = 19
    g1, y_ad = yazici.olc(metin, boy, kalin=True)
    g2, y_alt = yazici.olc(alt_metin, 13) if alt_metin else (0, 0)
    serit_g = max(g1, g2) + 14
    serit_y = y_ad + (y_alt + 2 if alt_metin else 0) + 8

    sx = min(max(0, x1), kare.shape[1] - serit_g)
    sy = y1 - serit_y - 4
    if sy < 0:                      # kutu ekranin tepesindeyse serit ice alinir
        sy = min(y2 + 4, kare.shape[0] - serit_y)

    ortak.saydam_dikdortgen(kare, (sx, sy), (sx + serit_g, sy + serit_y), ZEMIN, 0.65)
    cv2.line(kare, (sx, sy), (sx, sy + serit_y), renk, 2)
    yazici.yaz(kare, metin, (sx + 8, sy + 4), boy, renk, kalin=True)
    if alt_metin:
        yazici.yaz(kare, alt_metin, (sx + 8, sy + 4 + y_ad), 13, SOLUK)


def ust_cubuk(kare, fps, hz, ses, ayrintili, model_adi):
    genislik = kare.shape[1]
    ortak.saydam_dikdortgen(kare, (0, 0), (genislik, 30), ZEMIN, 0.72)
    yazici.yaz(kare, "Elde Ne Var?", (10, 5), 17, ANA, kalin=True)

    ses_yazi = "Ses: açık" if ses.acik else "Ses: kapalı"
    ses_renk = ANA if ses.acik else SOLUK
    if ses.acik and not ses.calisir:
        ses_yazi, ses_renk = "Ses: yok", UYARI
    yazici.yaz(kare, ses_yazi, (int(genislik * 0.42), 7), 14, ses_renk)

    sag = f"{model_adi} · tanıma {hz:.0f} Hz · {fps:.0f} FPS"
    g, _ = yazici.olc(sag, 13)
    yazici.yaz(kare, sag, (genislik - g - 10, 8), 13, SOLUK)

    if ayrintili:
        yazici.yaz(kare, "ayrıntılı", (int(genislik * 0.42) - 78, 7), 13, VURGU)


def alt_serit(kare, bulgular):
    """Ekranin altinda buyuk puntoyla sonucu yazar."""
    yukseklik, genislik = kare.shape[:2]
    ortak.saydam_dikdortgen(kare, (0, yukseklik - 46), (genislik, yukseklik), ZEMIN, 0.72)

    if not bulgular:
        yazici.yaz(kare, "Elinde bir şey görünmüyor", (12, yukseklik - 34), 20, SOLUK)
        yazici.yaz(kare, "s: ses · d: ayrıntı · q: çıkış", (12, yukseklik - 14), 12,
                   (130, 130, 130))
        return

    x = 12
    for taraf, bulgu in bulgular.items():
        metin = bulgu_yazisi(bulgu)
        g, _ = yazici.olc(metin, 22, kalin=True)
        yazici.yaz(kare, metin, (x, yukseklik - 38), 22, bulgu_rengi(bulgu), kalin=True)
        alt = f"{taraf} el · %{bulgu.skor * 100:.0f} · {bulgu.en}"
        g2, _ = yazici.olc(alt, 12)
        yazici.yaz(kare, alt, (x, yukseklik - 16), 12, SOLUK)
        x += max(g, g2) + 28


def ayrinti_ciz(kare, eller, sonuc):
    """d tusu: odak bolgesi, dedektorun tum kutulari, parmak durumu."""
    if sonuc.odak:
        x1, y1, x2, y2 = [int(v) for v in sonuc.odak]
        cv2.rectangle(kare, (x1, y1), (x2, y2), (90, 90, 90), 1)
        yazici.yaz(kare, f"odak ({sonuc.islenen})", (x1 + 3, y1 + 3), 12, (140, 140, 140))

    for kutu, ad, skor in sonuc.algilamalar:
        x1, y1, x2, y2 = [int(v) for v in kutu]
        renk = (90, 90, 90) if ad in etiketler.ELDE_OLMAZ else (200, 160, 60)
        cv2.rectangle(kare, (x1, y1), (x2, y2), renk, 1)
        yazici.yaz(kare, f"{etiketler.coco_tr(ad)} %{skor * 100:.0f}", (x1 + 2, y1 + 2),
                   12, renk)

    yukseklik, genislik = kare.shape[:2]
    for el in eller:
        x1, y1, x2, y2 = kirpma_bolgesi(el, genislik, yukseklik)
        cv2.rectangle(kare, (x1, y1), (x2, y2), VURGU, 1)
        yazici.yaz(kare, f"kıvrık: {el.kivrik}", (x1 + 3, y2 - 18), 12, VURGU)


# --- Ana dongu ---------------------------------------------------------------


def secenekleri_oku():
    ayristirici = argparse.ArgumentParser(
        description="Elde tutulan nesneyi tanir ve isaretler.")
    ayristirici.add_argument("--kamera", type=int, default=0, help="kamera indeksi")
    ayristirici.add_argument("--genislik", type=int, default=640)
    ayristirici.add_argument("--yukseklik", type=int, default=480)
    ayristirici.add_argument("--model", choices=("lite0", "lite2"), default="lite0",
                             help="lite0 hizli, lite2 daha isabetli ama yavas")
    ayristirici.add_argument("--sessiz", action="store_true", help="sesi kapali baslat")
    ayristirici.add_argument("--el", type=int, default=MAKS_EL, help="en fazla el sayisi")
    ayristirici.add_argument("--acik", choices=("yok", "base", "so400m"), default=None,
                             help="acik sozluklu tanima (SigLIP). Varsayilan: "
                                  "dosyalari inmisse base, degilse yok")
    ayristirici.add_argument("--iki-sinif", action="store_true",
                             help="acik sozluk varken EfficientNet de calissin "
                                  "(olcumde katki vermedi, varsayilan kapali)")
    ayristirici.add_argument("--tta", action=argparse.BooleanOptionalAction,
                             default=None, help="yatay cevirmeyle iki kez tanima")
    return ayristirici.parse_args()


def acik_kur(secim, tta=None):
    """Acik sozluk siniflandiricisini kurar. Doner: (siniflandirici, ad).

    secim None ise dosyalar inmisse acilir, inmemisse sessizce kapali kalir --
    boylece SigLIP indirmemis biri icin uygulama eskisi gibi calismaya devam
    eder.
    """
    global acik_sozluk
    if secim == "yok":
        return None, "efficientnet"

    import acik_sozluk as modul
    acik_sozluk = modul

    if secim is None:
        secim = "base" if modul.hazir_mi("base") else None
        if secim is None:
            return None, "efficientnet"

    siniflandirici = modul.AcikSozlukSiniflandirici(secim, tta=tta)
    return siniflandirici, f"siglip-{secim}"


def main():
    secenek = secenekleri_oku()
    dedektor_yolu = ortak.NESNE_MODELLERI[secenek.model]
    ortak.modelleri_dogrula(ortak.EL_MODELI, dedektor_yolu, ortak.SINIF_MODELI)

    cv2.namedWindow(PENCERE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PENCERE, int(secenek.genislik * 1.4), int(secenek.yukseklik * 1.4))
    ortak.acilis_ekrani(PENCERE, "Kamera ve uc model yukleniyor, birkac saniye surer.")

    ses = Seslendirici(acik=not secenek.sessiz)
    anonscu = Anonscu(ses)

    el_secenekleri = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ortak.EL_MODELI)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=secenek.el,
        min_hand_detection_confidence=EL_GUVENI,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    acik, model_adi = acik_kur(secenek.acik, secenek.tta)
    if acik is not None:
        model_adi += f" · {acik.saglayici.replace('ExecutionProvider', '')}"
    motor = TanimaMotoru(dedektor_yolu, ortak.SINIF_MODELI, acik=acik,
                         eski_sinif=secenek.iki_sinif)
    kamera = ortak.kamera_ac(secenek.kamera, secenek.genislik, secenek.yukseklik)

    istikrar = {}          # taraf -> EtiketIstikrari
    fps = ortak.FpsSayaci()
    ayrintili = False
    cubuk = True
    son_tanima_sayaci = -1
    son_ts = 0

    try:
        with vision.HandLandmarker.create_from_options(el_secenekleri) as el_algilayici:
            while True:
                kare, yeni = kamera.oku()
                if not yeni:
                    tus = cv2.waitKey(1) & 0xFF
                    if tus in (ord("q"), 27):
                        break
                    if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    continue

                kare = cv2.flip(kare, 1)                 # ayna gorunumu
                yukseklik, genislik = kare.shape[:2]
                rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
                simdi = time.time()

                ts = max(son_ts + 1, int(simdi * 1000))
                son_ts = ts
                el_sonuc = el_algilayici.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                eller = elleri_coz(el_sonuc, genislik, yukseklik)

                # Tanima motoruna en yeni kareyi ver (mesgulse kendisi atlar).
                # El yokken de gonderilir: motor eski sonucunu boylece temizler.
                motor.gonder(rgb, eller)

                sonuc = motor.oku()

                # Yeni bir tanima turu geldiyse, o turda bakilan elin kararlilik
                # penceresine islenir (digerine bu turda bakilmadi).
                if sonuc.sayac != son_tanima_sayaci:
                    son_tanima_sayaci = sonuc.sayac
                    if sonuc.islenen:
                        istikrar.setdefault(sonuc.islenen, EtiketIstikrari()).ekle(
                            sonuc.bulgular.get(sonuc.islenen), simdi)

                # Ekrandan cikan ellerin gecmisini bosalt
                acik_taraflar = {el.taraf for el in eller}
                for taraf in list(istikrar):
                    if taraf not in acik_taraflar:
                        istikrar[taraf].temizle()

                kararli = {}
                for el in eller:
                    if el.taraf not in istikrar:
                        continue
                    bulgu = istikrar[el.taraf].kararli(simdi)
                    if bulgu is not None:
                        kararli[el.taraf] = bulgu

                # --- cizim ---
                if ayrintili:
                    ayrinti_ciz(kare, eller, sonuc)
                for el in eller:
                    el_ciz(kare, el, el.taraf in kararli)
                for taraf, bulgu in kararli.items():
                    alt = f"%{bulgu.skor * 100:.0f}"
                    if ayrintili:
                        alt += f"  ·  {bulgu.en}  ·  {bulgu.kaynak}"
                    etiket_ciz(kare, bulgu.kutu, bulgu_yazisi(bulgu), alt,
                               bulgu_rengi(bulgu))

                # --- ses: yalniz kesin sonuclar soylenir ---
                kesinler = [b for b in kararli.values() if b.emin]
                one_cikan = max(kesinler, key=lambda b: b.skor, default=None)
                anonscu.guncelle(one_cikan.tr if one_cikan else None, simdi)

                if cubuk:
                    ust_cubuk(kare, fps.tik(), sonuc.hz, ses, ayrintili, model_adi)
                else:
                    fps.tik()
                alt_serit(kare, kararli)

                cv2.imshow(PENCERE, kare)
                tus = cv2.waitKey(1) & 0xFF
                if tus in (ord("q"), 27):
                    break
                if tus == ord("s"):
                    ses.ac_kapat()
                if tus == ord("d"):
                    ayrintili = not ayrintili
                if tus == ord("b"):
                    cubuk = not cubuk
                if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        motor.kapat()
        kamera.kapat()
        ses.kapat()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ortak.guvenli_calistir(main, "Elde Ne Var? - Hata")
