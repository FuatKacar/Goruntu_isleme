"""SigLIP2 ile acik sozluklu siniflandirma (calisma ani).

EfficientNet'in 1000 sabit sinifi yerine sozluk.py'deki listeyi arar. Buraya
yeni bir nesne eklemek icin model egitmek gerekmez; bir satir yazip
gomu_uret.py'yi calistirmak yeter.

Nasil calisiyor
---------------
SigLIP goruntuleri ve metinleri *ayni* uzaya gomer. Metin tarafi sabit oldugu
icin bir kez, cevrimdisi hesaplanir (gomu_uret.py -> models/gomu_*.npz). Calisma
aninda yalniz goruntu kodlayicisi doner ve is tek bir matris carpimina iner:

    gomu (1, D)  @  sozluk_gomuleri (D, N)  ->  N benzerlik

Yani calisma aninda tokenizer, metin modeli, torch -- hicbiri gerekmez. Paket
maliyeti onnxruntime-directml + bir .onnx dosyasindan ibaret.

Neden DirectML
--------------
onnxruntime-gpu'nun CUDA saglayicisi CUDA 13 + cuDNN 9 DLL'leri istiyor; bu
kutuphanelerin Windows tekerlekleri PyPI'da yok (yer tutucu 0.0.0a0 paketleri
var). DirectML ayni GPU'yu hicbir CUDA bagimliligi olmadan kullaniyor. Olcum
(RTX 4060 Laptop):

    so400m-384   CPU 2175 ms  ->  DML 78 ms
    base-224                      DML 17 ms

Toplu (batch) cagri DML'de ise yaramiyor: 3'lu batch goruntu basina 125 ms
(so400m), tek tek cagirmak 78 ms. Bu yuzden adaylar sirayla, erken cikisla
islenir -- hand_object.py zaten boyle yapiyordu.

Negatif siniflar
----------------
Softmax listedeki en iyi adayi secer, yani bos ele de bir isim verir. sozluk.py
BOSTA bolumu bu yuzden var: "bos el", "parmak", "arka plan" gibi siniflar
listede yarisir. Kazanan bunlardan biriyse sonuc None olur -- yani "elde bir sey
yok" cevabi modelin kendisinden gelir.
"""

import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

import ortak
import sozluk

# --- Ayarlar -----------------------------------------------------------------

# Kosinus benzerligini olasiliga cevirirken kullanilan sicaklik. SigLIP sigmoid
# kaybiyla egitildigi icin ham benzerlikler dar bir araliga sikisir (~0.0-0.3);
# carpan olmadan softmax neredeyse duz cikar ve esikler anlamsizlasir.
# Deger ayar_tara.py ile taranabilir.
SICAKLIK = 100.0

# TTA: yatay cevirme, iki yonun gomusu ortalanir. OLCULDU, KAZANDIRMIYOR:
#
#   base    bardak %58->63   kalem_1 %69->72   kalem_2 %89->88   (+28 ms)
#   so400m  bardak %71->73   kalem_1 %82->77   kalem_2 %97->97   (+80 ms)
#
# so400m'de kalem_1'i dusuruyor. Kazanc gurultu duzeyinde, maliyet gercek --
# varsayilan kapali. --tta ile acilabilir, ayar_tara.py daha buyuk bir kumede
# tekrar bakabilir.
TTA_VARSAYILAN = {"base": False, "so400m": False}

# Kirpma payi: kutunun etrafina eklenen bosluk. Nesnenin kenarlari kesilince
# SigLIP belirgin sekilde kotulesiyor (kalem gibi ince cisimlerde ozellikle).
KUTU_PAYI = 0.18

MODELLER = {
    # ad -> (vision onnx, giris boyu, metin kulesi -- yalniz gomu_uret.py icin)
    "base": ("siglip2_base_vision_fp16.onnx", 224, "siglip2_base_text_fp16.onnx"),
    "so400m": ("siglip2_so400m_vision_fp16.onnx", 384, "siglip2_so400m_text_fp16.onnx"),
}

TOKENIZER = "siglip2_tokenizer.json"


def model_yolu(ad, hangi=0):
    return ortak.MODELLER / MODELLER[ad][hangi]


def gomu_yolu(ad):
    return ortak.MODELLER / f"gomu_{ad}.npz"


# --- Sonuc -------------------------------------------------------------------


@dataclass
class AcikSonuc:
    """SigLIP'in bir kirpim icin verdigi cevap."""
    tr: str | None                 # None: negatif sinif kazandi (elde bir sey yok)
    en: str                        # ingilizce obek (ayrinti ekrani icin)
    skor: float                    # kazananin olasiligi
    negatif: float = 0.0           # negatif siniflarin toplam olasiligi
    # Ilk 5 sinif: [(turkce_ad | None, olasilik)]. None negatif sinif demek.
    # EtiketIstikrari bunlari pencere boyunca toplar; tam dagilimi tasimaya
    # gerek yok, kuyruktaki 200 sinifin toplam agirligi zaten ihmal edilebilir.
    ilk: list = field(default_factory=list, repr=False)


# --- Siniflandirici ----------------------------------------------------------


class AcikSozlukSiniflandirici:
    """SigLIP goruntu kodlayicisi + onceden hesaplanmis sozluk gomuleri.

    Is parcacigi guvenli degil *degil*: tek bir tanima is parcacigindan
    cagrilmak uzere tasarlandi. Yine de oturum bir kilitle korunuyor, cunku
    olcum araclari ayni ornegi birden fazla yerden kullanabiliyor.
    """

    def __init__(self, model="base", tta=None, saglayici=None):
        if model not in MODELLER:
            raise ValueError(f"bilinmeyen model: {model} (secenekler: "
                             f"{', '.join(MODELLER)})")
        self.model = model
        self.boy = MODELLER[model][1]
        self.tta = TTA_VARSAYILAN[model] if tta is None else tta

        yol = model_yolu(model)
        gomu = gomu_yolu(model)
        _dosyalari_dogrula(yol, gomu)

        veri = np.load(gomu, allow_pickle=False)
        self.gomuler = veri["gomu"].astype(np.float32)        # (N, D), birim boy
        self.adlar = [str(a) for a in veri["adlar"]]
        self.negatif_maske = veri["negatif"].astype(bool)
        self.ingilizce = [str(a) for a in veri["ingilizce"]]

        imza = str(veri["imza"])
        if imza != sozluk.imza():
            raise RuntimeError(
                f"sozluk.py degismis ama models/gomu_{model}.npz eski.\n\n"
                "Gomuleri yenilemek icin:\n"
                f"    .venv\\Scripts\\python.exe gomu_uret.py --model {model}"
            )

        # onnxruntime import'u pahali (~1 sn); yalniz gercekten kullanilinca.
        import onnxruntime as ort

        secenek = ort.SessionOptions()
        secenek.log_severity_level = 3          # DML'in bilgi mesajlarini sustur
        saglayicilar = ([saglayici] if saglayici else
                        ["DmlExecutionProvider", "CPUExecutionProvider"])
        self._oturum = ort.InferenceSession(str(yol), secenek,
                                            providers=saglayicilar)
        self.saglayici = self._oturum.get_providers()[0]
        self._giris = self._oturum.get_inputs()[0].name
        self._kilit = threading.Lock()

        # Ilk cagri her zaman yavas (cekirdek derlemesi). Sahte bir kareyle
        # simdi odenirse ilk gercek karede takilma olmaz.
        self._calistir(np.zeros((1, 3, self.boy, self.boy), dtype=np.float32))

    # --- ic isler ---

    def _calistir(self, girdi):
        with self._kilit:
            cikti = self._oturum.run(None, {self._giris: girdi})
        return cikti[1]                  # pooler_output (B, D)

    def _hazirla(self, kirpim):
        """BGR/RGB kirpim -> (1, 3, boy, boy) float32, SigLIP normalizasyonu."""
        oran = self.boy / max(1, kirpim.shape[0])
        yorum = cv2.INTER_LINEAR if oran >= 1.0 else cv2.INTER_AREA
        kucuk = cv2.resize(kirpim, (self.boy, self.boy), interpolation=yorum)
        x = kucuk.astype(np.float32) * (1.0 / 127.5) - 1.0     # [-1, 1]
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    # --- disariya acik ---

    def kirpimi_gom(self, kirpim):
        """Kirpimi birim boylu gomuye cevirir (TTA uygulanmis)."""
        gomu = self._calistir(self._hazirla(kirpim))[0]
        if self.tta:
            gomu = gomu + self._calistir(self._hazirla(cv2.flip(kirpim, 1)))[0]
        return gomu / max(1e-6, np.linalg.norm(gomu))

    def tani(self, kirpim):
        """Kirpimi sozlukteki siniflarla karsilastirir."""
        gomu = self.kirpimi_gom(kirpim)
        benzerlik = self.gomuler @ gomu                     # (N,)

        us = np.exp(SICAKLIK * (benzerlik - benzerlik.max()))
        olasilik = us / us.sum()

        sira = np.argsort(-olasilik)[:5]
        ilk = [(None if self.negatif_maske[i] else self.adlar[i],
                float(olasilik[i])) for i in sira]
        kazanan = int(sira[0])

        return AcikSonuc(
            tr=None if self.negatif_maske[kazanan] else self.adlar[kazanan],
            en=self.ingilizce[kazanan],
            skor=float(olasilik[kazanan]),
            negatif=float(olasilik[self.negatif_maske].sum()),
            ilk=ilk,
        )

    def kutuyu_tani(self, rgb, kutu, maske=None):
        """Kare icindeki bir kutuyu kirpip tanir.

        Kirpim *kare* yapilir ve cerceve kenarina denk geldiginde kirpilmaz,
        iceri kaydirilir -- hand_object.py'deki odak kirpimiyla ayni sebep:
        dikdortgen girdi model icinde bozularak olcekleniyor ve sonuc girdi
        boyuna gore ziplayabiliyor.
        """
        yukseklik, genislik = rgb.shape[:2]
        cx = (kutu[0] + kutu[2]) / 2
        cy = (kutu[1] + kutu[3]) / 2
        kenar = max(kutu[2] - kutu[0], kutu[3] - kutu[1]) * (1 + KUTU_PAYI)
        kenar = int(min(max(48, kenar), genislik, yukseklik))
        x1 = int(min(max(0, cx - kenar / 2), genislik - kenar))
        y1 = int(min(max(0, cy - kenar / 2), yukseklik - kenar))

        kirpim = rgb[y1:y1 + kenar, x1:x1 + kenar]
        if maske is not None:
            kirpim = el_maskele(kirpim, maske[y1:y1 + kenar, x1:x1 + kenar])
        return self.tani(np.ascontiguousarray(kirpim))

    def kapat(self):
        self._oturum = None


# --- El maskeleme ------------------------------------------------------------


def el_maskele(kirpim, maske, karisim=0.75):
    """El piksellerini bulaniklastirip soldurur.

    Siniflandiriciya giden kirpimin cogunu el kapliyor ve model ten dokusuna
    kayabiliyor (EfficientNet'in "iPod"/"dis fircasi" sapmalarinin bir kismi
    buradan geliyordu). Eli tamamen silmek de kotu: nesnenin sinirlari
    kayboluyor. Bu yuzden el bolgesi bulaniklastirilip gri ile harmanlanir --
    nesne kalir, elin dokusu gider.
    """
    if maske is None or not maske.any():
        return kirpim
    bulanik = cv2.GaussianBlur(kirpim, (0, 0), max(2.0, kirpim.shape[0] / 40))
    gri = np.full_like(kirpim, 128)
    yumusak = cv2.addWeighted(bulanik, 1 - karisim, gri, karisim, 0)

    m = maske.astype(np.float32)[:, :, None]
    return (kirpim * (1 - m) + yumusak * m).astype(np.uint8)


def el_maskesi(sekil, el, buyutme=1.18):
    """El noktalarinin disbukey zarfindan ikili maske uretir."""
    yukseklik, genislik = sekil[:2]
    if not el.noktalar:
        return None
    noktalar = np.array([[n.x * genislik, n.y * yukseklik] for n in el.noktalar],
                        dtype=np.float32)
    merkez = noktalar.mean(axis=0)
    noktalar = merkez + (noktalar - merkez) * buyutme     # parmak kalinligi payi

    maske = np.zeros((yukseklik, genislik), dtype=np.uint8)
    cv2.fillConvexPoly(maske, cv2.convexHull(noktalar.astype(np.int32)), 1)
    return maske


# --- Yardimcilar -------------------------------------------------------------


def _dosyalari_dogrula(model, gomu):
    eksik = [str(y) for y in (model, gomu) if not Path(y).exists()]
    if not eksik:
        return
    raise RuntimeError(
        "Acik sozluk dosyasi bulunamadi:\n" + "\n".join(eksik) + "\n\n"
        "Sirasiyla:\n"
        "    .venv\\Scripts\\python.exe modelleri_indir.py --acik\n"
        "    .venv\\Scripts\\python.exe gomu_uret.py"
    )


def hazir_mi(model="base"):
    """Model ve gomu dosyalari yerinde mi (bayrak varsayilanini secmek icin)."""
    return model_yolu(model).exists() and gomu_yolu(model).exists()
