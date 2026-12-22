"""Ortak altyapi: yollar, hata yonetimi, kamera okuma, Turkce yazi cizimi.

hand_detect.py, hand_mouse.py ve hand_object.py bu modulu paylasir. Buradaki
seylerin hepsi "her uygulamada ayni sekilde lazim olan" parcalar:

  - model/varlik yollari tek yerden
  - pythonw.exe ile calisirken konsol olmadigi icin hatayi pencerede gosterme
  - kareleri arka planda okuyup hep en yenisini veren kamera sinifi
  - OpenCV'nin Hershey fontlari ASCII oldugu icin Turkce karakter (s, g, i, c,
    o, u) basamaz; PIL ile gercek bir Windows fontu kullanan yazi yardimcisi
"""

import ctypes
import functools
import threading
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

# --- Yollar ------------------------------------------------------------------

KOK = Path(__file__).parent
MODELLER = KOK / "models"
VARLIKLAR = KOK / "assets"

EL_MODELI = MODELLER / "hand_landmarker.task"
NESNE_MODELLERI = {
    # lite0: 320x320 giris, hizli (~20 ms). lite2: 448x448, daha isabetli (~55 ms).
    "lite0": MODELLER / "efficientdet_lite0.tflite",
    "lite2": MODELLER / "efficientdet_lite2.tflite",
}
SINIF_MODELI = MODELLER / "efficientnet_lite2.tflite"

MODEL_PATH = EL_MODELI  # eski isim, geriye donuk uyum icin


# --- Hata yonetimi -----------------------------------------------------------


def hata_goster(baslik, mesaj):
    """Konsol yokken (pythonw) hatayi pencere olarak gosterir."""
    try:
        ctypes.windll.user32.MessageBoxW(0, mesaj, baslik, 0x10)  # MB_ICONERROR
    except Exception:
        print(f"{baslik}: {mesaj}")


def guvenli_calistir(islev, baslik):
    """main()'i calistirir; hata cikarsa hata.log'a yazip pencerede gosterir."""
    try:
        islev()
    except Exception as hata:
        gunluk = KOK / "hata.log"
        try:
            gunluk.write_text(traceback.format_exc(), encoding="utf-8")
        except Exception:
            pass
        hata_goster(baslik, f"{hata}\n\nAyrinti: {gunluk}")
        raise SystemExit(1)


def modelleri_dogrula(*yollar):
    """Eksik model varsa ne yapilmasi gerektigini soyleyen bir hata firlatir."""
    eksik = [str(y) for y in yollar if not Path(y).exists()]
    if eksik:
        liste = "\n".join(eksik)
        raise RuntimeError(
            f"Model dosyasi bulunamadi:\n{liste}\n\n"
            "Eksik modelleri indirmek icin:\n"
            "    .venv\\Scripts\\python.exe modelleri_indir.py"
        )


# --- Acilis ekrani -----------------------------------------------------------


def acilis_ekrani(pencere, alt_yazi="Kamera ve model yukleniyor, birkac saniye surer."):
    """Model/kamera hazirlanana kadar bos ekran yerine bilgi gosterir."""
    tuval = np.full((150, 540, 3), (36, 28, 26), dtype=np.uint8)
    cv2.putText(tuval, "Baslatiliyor...", (28, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(tuval, alt_yazi, (28, 104),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 224, 0), 1)
    cv2.imshow(pencere, tuval)
    cv2.waitKey(1)


# --- Kamera ------------------------------------------------------------------

# Arka uc olcumu: DirectShow bu kamerada 20 FPS'te takiliyordu (50 ms/kare),
# Media Foundation ayni ayarlarla 30 FPS veriyor (33 ms/kare).
KAMERA_ARKA_UC = cv2.CAP_MSMF


class KameraOkuyucu:
    """Kareleri ayri bir is parcaciginda okur, hep en yenisini verir.

    Seri okumada bir tur = kamera beklemesi (~34 ms) + algilama (~16 ms) = ~50 ms
    surer, yani 20 FPS. Okuma arka plana alininca algilama bu beklemeyle ortusur
    ve tur suresi kameranin kendi hizina (~33 ms) iner. Bekleyen kareler de
    biriktirilmedigi icin ekrandaki goruntu bayatlamaz.
    """

    def __init__(self, index=0, genislik=640, yukseklik=480, fps=30):
        self.kamera = cv2.VideoCapture(index, KAMERA_ARKA_UC)
        if self.kamera.isOpened():
            self.kamera.set(cv2.CAP_PROP_FRAME_WIDTH, genislik)
            self.kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, yukseklik)
            self.kamera.set(cv2.CAP_PROP_FPS, fps)
            self.kamera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._kare = None
        self._yeni = False
        self._kilit = threading.Lock()
        self._calisiyor = True
        self._is = threading.Thread(target=self._dongu, daemon=True)

    def acik(self):
        return self.kamera.isOpened()

    def basla(self):
        self._is.start()
        return self

    def _dongu(self):
        while self._calisiyor:
            ok, kare = self.kamera.read()
            if not ok:
                time.sleep(0.005)
                continue
            with self._kilit:
                self._kare = kare
                self._yeni = True

    def oku(self):
        """(kare, yeni_mi) dondurur. Kare henuz gelmediyse (None, False)."""
        with self._kilit:
            kare, yeni = self._kare, self._yeni
            self._yeni = False
        return kare, yeni

    def kapat(self):
        self._calisiyor = False
        if self._is.is_alive():
            self._is.join(timeout=1.0)
        self.kamera.release()


def kamera_ac(index, genislik, yukseklik, fps=30):
    """Kamerayi acar; acilmazsa sebebini anlatan hata firlatir."""
    kamera = KameraOkuyucu(index, genislik, yukseklik, fps)
    if not kamera.acik():
        raise RuntimeError(
            f"Kamera acilamadi (index={index}).\n\n"
            "Baska bir uygulama (Zoom, Teams, Kamera) kamerayi kullaniyor olabilir "
            "ya da Windows gizlilik ayarlarindan kamera erisimi kapali olabilir.\n"
            "Birden fazla kameran varsa --kamera 1 dene."
        )
    return kamera.basla()


# --- Olcumler ----------------------------------------------------------------


class FpsSayaci:
    """Ustel ortalamali FPS. Tek tek karelerdeki dalgalanmayi yutar."""

    def __init__(self, agirlik=0.9):
        self.agirlik = agirlik
        self.deger = 0.0
        self._son = time.time()

    def tik(self):
        simdi = time.time()
        anlik = 1.0 / max(1e-6, simdi - self._son)
        self._son = simdi
        self.deger = self.agirlik * self.deger + (1 - self.agirlik) * anlik
        return self.deger


# --- Turkce yazi -------------------------------------------------------------

try:
    from PIL import Image, ImageDraw, ImageFont
    _PIL_VAR = True
except ImportError:  # pillow yoksa ASCII'ye dusulur, uygulama yine calisir
    _PIL_VAR = False

_FONT_ADAYLARI = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
]
_FONT_KALIN_ADAYLARI = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
]

_ASCII_TABLO = str.maketrans({
    "ş": "s", "Ş": "S", "ğ": "g", "Ğ": "G", "ı": "i", "İ": "I",
    "ç": "c", "Ç": "C", "ö": "o", "Ö": "O", "ü": "u", "Ü": "U",
})


def ascii_yap(yazi):
    return yazi.translate(_ASCII_TABLO)


@functools.lru_cache(maxsize=2)
def _font_yolu(kalin):
    for yol in (_FONT_KALIN_ADAYLARI if kalin else _FONT_ADAYLARI):
        if Path(yol).exists():
            return yol
    return None


class YaziCizer:
    """PIL ile Turkce karakterli yazi basar; sonuclari onbellekte tutar.

    Her karede yeniden font isleme yapmamak icin (yazi, boy, renk, kalin)
    dortlusu icin uretilen RGBA parca saklanir. Etiket sayisi az oldugundan
    onbellek pratikte birkac on girdide kalir.
    """

    def __init__(self, sinir=400):
        self.sinir = sinir
        self._onbellek = {}
        self._fontlar = {}

    def _font(self, boy, kalin):
        anahtar = (boy, kalin)
        if anahtar not in self._fontlar:
            yol = _font_yolu(kalin)
            try:
                self._fontlar[anahtar] = (ImageFont.truetype(yol, boy) if yol
                                          else ImageFont.load_default())
            except Exception:
                self._fontlar[anahtar] = ImageFont.load_default()
        return self._fontlar[anahtar]

    def _parca(self, yazi, boy, renk, kalin, golge):
        anahtar = (yazi, boy, renk, kalin, golge)
        parca = self._onbellek.get(anahtar)
        if parca is not None:
            return parca

        font = self._font(boy, kalin)
        olcum = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
        sol, ust, sag, alt = olcum.textbbox((0, 0), yazi, font=font)
        pay = 3 if golge else 1
        g, y = sag - sol + 2 * pay, alt - ust + 2 * pay

        resim = Image.new("RGBA", (max(1, g), max(1, y)), (0, 0, 0, 0))
        ciz = ImageDraw.Draw(resim)
        konum = (pay - sol, pay - ust)
        if golge:
            ciz.text((konum[0] + 1, konum[1] + 1), yazi, font=font, fill=(0, 0, 0, 190))
        # renk BGR gelir, PIL RGB ister
        ciz.text(konum, yazi, font=font, fill=(renk[2], renk[1], renk[0], 255))

        dizi = np.array(resim)                      # RGBA
        bgr = dizi[:, :, [2, 1, 0]].astype(np.uint8)
        alfa = (dizi[:, :, 3:4].astype(np.float32) / 255.0)
        parca = (bgr, alfa)

        if len(self._onbellek) >= self.sinir:
            self._onbellek.clear()
        self._onbellek[anahtar] = parca
        return parca

    def olc(self, yazi, boy=18, kalin=False):
        """(genislik, yukseklik) piksel."""
        if not _PIL_VAR:
            (g, y), _ = cv2.getTextSize(ascii_yap(yazi), cv2.FONT_HERSHEY_SIMPLEX,
                                        boy / 30.0, 2 if kalin else 1)
            return g, y + 4
        bgr, _ = self._parca(yazi, boy, (255, 255, 255), kalin, True)
        return bgr.shape[1], bgr.shape[0]

    def yaz(self, kare, yazi, konum, boy=18, renk=(255, 255, 255), kalin=False,
            golge=True):
        """Sol-ust kosesi `konum` olacak sekilde yazar. Cizilen (g, y) doner."""
        if not yazi:
            return 0, 0
        if not _PIL_VAR:
            g, y = self.olc(yazi, boy, kalin)
            cv2.putText(kare, ascii_yap(yazi), (int(konum[0]), int(konum[1] + y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, boy / 30.0, renk, 2 if kalin else 1,
                        cv2.LINE_AA)
            return g, y

        bgr, alfa = self._parca(yazi, boy, renk, kalin, golge)
        py, px = bgr.shape[0], bgr.shape[1]
        x, y = int(konum[0]), int(konum[1])
        ky, kx = kare.shape[:2]

        # Kare disina tasan kismi kirp
        kx1, ky1 = max(0, x), max(0, y)
        kx2, ky2 = min(kx, x + px), min(ky, y + py)
        if kx1 >= kx2 or ky1 >= ky2:
            return px, py
        bgr = bgr[ky1 - y:ky2 - y, kx1 - x:kx2 - x]
        alfa = alfa[ky1 - y:ky2 - y, kx1 - x:kx2 - x]

        bolge = kare[ky1:ky2, kx1:kx2].astype(np.float32)
        kare[ky1:ky2, kx1:kx2] = (bolge * (1 - alfa) + bgr * alfa).astype(np.uint8)
        return px, py


yazici = YaziCizer()


# --- Cizim yardimcilari ------------------------------------------------------


def saydam_dikdortgen(kare, kose1, kose2, renk, saydamlik=0.55):
    """Ustune yazi okunsun diye arkasina yari saydam zemin koyar."""
    x1, y1 = max(0, int(kose1[0])), max(0, int(kose1[1]))
    x2, y2 = min(kare.shape[1], int(kose2[0])), min(kare.shape[0], int(kose2[1]))
    if x1 >= x2 or y1 >= y2:
        return
    bolge = kare[y1:y2, x1:x2]
    katman = np.full_like(bolge, renk, dtype=np.uint8)
    cv2.addWeighted(katman, saydamlik, bolge, 1 - saydamlik, 0, bolge)


def kose_kutusu(kare, kutu, renk, kalinlik=2, kose_oran=0.22):
    """Sadece koseleri cizilen kutu: nesnenin uzerini kapatmaz, daha okunakli."""
    x1, y1, x2, y2 = [int(v) for v in kutu]
    kose = int(max(8, min(x2 - x1, y2 - y1) * kose_oran))
    for cx, yon_x in ((x1, 1), (x2, -1)):
        for cy, yon_y in ((y1, 1), (y2, -1)):
            cv2.line(kare, (cx, cy), (cx + yon_x * kose, cy), renk, kalinlik,
                     cv2.LINE_AA)
            cv2.line(kare, (cx, cy), (cx, cy + yon_y * kose), renk, kalinlik,
                     cv2.LINE_AA)
