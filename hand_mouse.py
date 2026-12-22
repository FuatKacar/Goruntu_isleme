"""Adim 2: El ile fare kontrolu.

Jestler (uzanan parmak sayisina bakilir, karisiklik olmasin diye):
  1 parmak  (isaret)                  -> IMLEC: isaret parmagi ucu fareyi surukler
  1 parmak + basparmak degdirme       -> SOL TIK; basili tutup oynatinca SURUKLEME
  2 parmak  (isaret + orta)           -> KAYDIRMA: eli yukari/asagi oynat
  3 parmak  (isaret + orta + yuzuk)   -> SAG TIK (bir kez)
  yumruk / acik el                    -> BOSTA, fareye dokunulmaz

Klavye:
  ESC    -> cikis (uygulama odakta olmasa bile calisir, guvenlik icin)
  BOSLUK -> kontrolu ac/kapat (pencere odaktayken)

Tik/surukleme ayrimi
--------------------
Basparmak degdigi anda sol tusa basmak yanlis sonuc veriyordu: parmak degerken el
birkac piksel kaydigi icin isletim sistemi "bas-oynat-birak" goruyor, yani tik
degil surukleme. Cozum touchpad'lerdeki tap-vs-drag mantigi:

  1. Basparmak degdi   -> henuz tusa BASILMAZ. Imlec o noktada KILITLENIR.
  2. Parmak cabuk cekildi, imlec de kaymadiysa -> kilit noktasinda temiz TIK.
  3. Basili tutulur ya da belirgin hareket olursa -> ancak o zaman SURUKLEME baslar.

Boylece tikin bas ve birak noktasi ayni piksel olur; el titremesi tiki bozamaz.
"""

import ctypes
import math
import time
from ctypes import wintypes

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

import ortak
from ortak import MODEL_PATH

PENCERE = "El Fare - Adim 2 (ESC: cikis)"
KAMERA_INDEX = 0
KAMERA_GENISLIK, KAMERA_YUKSEKLIK, KAMERA_FPS = 640, 480, 30

# Karenin sadece bu bolgesi tum ekrana eslenir (x1, y1, x2, y2 - normalize).
# Boylece ekranin kosesine gitmek icin elini kamera disina cikarmak zorunda kalmazsin.
AKTIF_BOLGE = (0.18, 0.14, 0.82, 0.72)

# Basparmak-isaret birlesme esikleri, avuc boyuna oranli (histerezisli).
# Olcum: isaret yukari + basparmak ayrik pozunda oran ~0.94, degdirince ~0.15.
BIRLESIK_ESIK = 0.30
AYRIK_ESIK = 0.45

# Tik / surukleme ayrimi
TIK_HAREKET_ESIGI = 55     # px: kilit noktasindan bu kadar kayarsa surukleme sayilir
TIK_SURE_ESIGI = 0.40      # sn: bu kadar basili tutulursa surukleme sayilir
TIK_BASMA_SURESI = 0.02    # sn: bas-birak arasi bekleme (uygulamalar kacirmasin)
TIK_SONRASI_KILIT = 0.15   # sn: tiktan hemen sonra imlec sicramasin
SAG_TIK_BEKLEME = 0.60     # sn: ayni sag tik tekrarlanmasin

# Kaydirma
KAYDIRMA_KAZANC = 2600.0
KAYDIRMA_OLU_BOLGE = 0.004  # normalize: bu kadarlik titreme kaydirma saymaz

# One Euro suzgeci: dururken titremeyi, hizlanirken gecikmeyi birlikte azaltir.
#   min_kesim   dusuk -> el dururken imlec cakilir gibi durur
#   beta        yuksek -> el hizlanirken suzgec kendini acar, gecikme hissedilmez
#   turev_kesim dusuk -> gurultu "hiz" sanilip suzgeci acmaz (asil belirleyici olan bu)
# Parametre taramasi (8 px landmark gurultusu, 30 FPS) sonucu secildi:
# titreme 4.5x azaliyor; gecikme yavas harekette 41 ms, hizlida 5 ms.
EURO_MIN_KESIM = 0.3
EURO_BETA = 0.018
EURO_TUREV_KESIM = 0.1

# Landmark indeksleri
BILEK, BASPARMAK_UC = 0, 4
ISARET_PIP, ISARET_UC = 6, 8
ORTA_PIP, ORTA_UC = 10, 12
YUZUK_PIP, YUZUK_UC = 14, 16
SERCE_PIP, SERCE_UC = 18, 20
ORTA_MCP = 9

# --- Win32 fare girisi -------------------------------------------------------

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_ABSOLUTE = 0x8000
INPUT_MOUSE = 0
VK_ESCAPE = 0x1B

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class INPUT(ctypes.Structure):
    class _BIRLESIM(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT)]

    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _BIRLESIM)]


class Fare:
    """SendInput uzerinden fare kontrolu."""

    def __init__(self):
        try:  # gercek piksel olculeri icin DPI farkindaligi
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass
        self.genislik = ctypes.windll.user32.GetSystemMetrics(0)
        self.yukseklik = ctypes.windll.user32.GetSystemMetrics(1)
        self.sol_basili = False

    def _gonder(self, bayraklar, dx=0, dy=0, veri=0):
        girdi = INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(dx, dy, veri & 0xFFFFFFFF, bayraklar, 0, 0),
        )
        ctypes.windll.user32.SendInput(1, ctypes.byref(girdi), ctypes.sizeof(INPUT))

    def tasi(self, x, y):
        # Mutlak konum 0..65535 araligina normalize edilir
        nx = int(max(0, min(self.genislik - 1, x)) * 65535 / (self.genislik - 1))
        ny = int(max(0, min(self.yukseklik - 1, y)) * 65535 / (self.yukseklik - 1))
        self._gonder(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE, nx, ny)

    def sol_bas(self):
        if not self.sol_basili:
            self._gonder(MOUSEEVENTF_LEFTDOWN)
            self.sol_basili = True

    def sol_birak(self):
        if self.sol_basili:
            self._gonder(MOUSEEVENTF_LEFTUP)
            self.sol_basili = False

    def tikla(self, x, y):
        """Verilen noktada bas ve birak: iki olay da ayni pikselde olur."""
        self.tasi(x, y)
        self.sol_bas()
        time.sleep(TIK_BASMA_SURESI)
        self.sol_birak()

    def sag_tik(self):
        self._gonder(MOUSEEVENTF_RIGHTDOWN)
        time.sleep(TIK_BASMA_SURESI)
        self._gonder(MOUSEEVENTF_RIGHTUP)

    def kaydir(self, birim):
        self._gonder(MOUSEEVENTF_WHEEL, veri=birim)

    def konum(self):
        nokta = wintypes.POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(nokta))
        return nokta.x, nokta.y


def esc_basili():
    """Uygulama odakta olmasa da ESC'yi yakalar (acil cikis)."""
    return ctypes.windll.user32.GetAsyncKeyState(VK_ESCAPE) & 0x8000 != 0


# --- Imlec suzgeci -----------------------------------------------------------


class TekEuro:
    """One Euro suzgeci (tek eksen). Hiza gore kesim frekansini kendisi ayarlar."""

    def __init__(self, min_kesim=EURO_MIN_KESIM, beta=EURO_BETA,
                 turev_kesim=EURO_TUREV_KESIM):
        self.min_kesim = min_kesim
        self.beta = beta
        self.turev_kesim = turev_kesim
        self.sifirla()

    def sifirla(self):
        self.x_onceki = None
        self.dx_onceki = 0.0
        self.t_onceki = None

    @staticmethod
    def _alfa(kesim, dt):
        tau = 1.0 / (2.0 * math.pi * kesim)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_onceki is None:
            self.x_onceki, self.t_onceki, self.dx_onceki = x, t, 0.0
            return x
        dt = max(1e-3, t - self.t_onceki)
        self.t_onceki = t
        dx = (x - self.x_onceki) / dt
        self.dx_onceki += self._alfa(self.turev_kesim, dt) * (dx - self.dx_onceki)
        kesim = self.min_kesim + self.beta * abs(self.dx_onceki)
        self.x_onceki += self._alfa(kesim, dt) * (x - self.x_onceki)
        return self.x_onceki


class ImlecSuzgeci:
    """Iki eksenli One Euro suzgeci."""

    def __init__(self):
        self.fx, self.fy = TekEuro(), TekEuro()

    def __call__(self, x, y, t):
        return self.fx(x, t), self.fy(y, t)

    def sifirla(self):
        self.fx.sifirla()
        self.fy.sifirla()


# --- Jest cozumleme ----------------------------------------------------------

# Asagidaki uc fonksiyon "world landmark" (3B, metre cinsinden gercek el geometrisi)
# kullanir. 2B goruntu koordinatlari elin kameraya donuklugunde bozuluyordu:
# olcum sirasinda asagi bakan bir elde 2B yontem parmaklarin hepsini "kapali"
# sanmisti, 3B yontem ayni karede dogru sonucu verdi.


def _mesafe(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


def acik_parmaklar(w):
    """(isaret, orta, yuzuk, serce) uzaniyor mu? Elin yonelimden bagimsiz."""
    return tuple(
        _mesafe(w[BILEK], w[uc]) > _mesafe(w[BILEK], w[pip]) * 1.05
        for uc, pip in (
            (ISARET_UC, ISARET_PIP),
            (ORTA_UC, ORTA_PIP),
            (YUZUK_UC, YUZUK_PIP),
            (SERCE_UC, SERCE_PIP),
        )
    )


def birlesme_orani(w):
    """Basparmak-isaret mesafesi / avuc boyu. El buyuklugunden ve uzakliktan bagimsiz."""
    olcek = _mesafe(w[BILEK], w[ORTA_MCP])
    if olcek < 1e-6:
        return 1.0
    return _mesafe(w[BASPARMAK_UC], w[ISARET_UC]) / olcek


def modu_belirle(w):
    """Uzanan parmak sayisina gore mod dondurur."""
    isaret, orta, yuzuk, serce = acik_parmaklar(w)
    if serce:
        return "BOSTA"
    if isaret and orta and yuzuk:
        return "SAG TIK"
    if isaret and orta:
        return "KAYDIRMA"
    if isaret:
        return "IMLEC"
    return "BOSTA"


def ekrana_esle(lm, ekran_g, ekran_y):
    """Aktif bolgedeki normalize konumu ekran pikseline cevirir."""
    x1, y1, x2, y2 = AKTIF_BOLGE
    nx = min(1.0, max(0.0, (lm.x - x1) / (x2 - x1)))
    ny = min(1.0, max(0.0, (lm.y - y1) / (y2 - y1)))
    return nx * (ekran_g - 1), ny * (ekran_y - 1)


# --- Tik / surukleme durum makinesi ------------------------------------------


class TikDurumu:
    """Basparmak degmesini tika mi suruklemeye mi cevirecegine karar verir.

    Asamalar:
      None        -> basparmak ayrik, imlec serbest
      "kilitli"   -> degdi; imlec kilit noktasinda tutuluyor, karar bekleniyor
      "surukleme" -> sol tus basili, imlec eli takip ediyor
    """

    def __init__(self, fare):
        self.fare = fare
        self.asama = None
        self.kilit_nokta = (0, 0)
        self.baslangic = 0.0
        self.tik_sayaci = 0
        self.serbest_zaman = 0.0  # tiktan sonra imlecin bekleyecegi an

    def basla(self, nokta, simdi):
        self.asama = "kilitli"
        self.kilit_nokta = nokta
        self.baslangic = simdi
        self.fare.tasi(int(nokta[0]), int(nokta[1]))

    def guncelle(self, hedef, simdi):
        """Kilitliyken surukleme sartlari olustu mu diye bakar."""
        if self.asama != "kilitli":
            return
        kaydi = math.hypot(hedef[0] - self.kilit_nokta[0],
                           hedef[1] - self.kilit_nokta[1]) > TIK_HAREKET_ESIGI
        uzun_tuttu = simdi - self.baslangic > TIK_SURE_ESIGI
        if kaydi or uzun_tuttu:
            # Surukleme her zaman kilit noktasindan baslar
            self.fare.tasi(int(self.kilit_nokta[0]), int(self.kilit_nokta[1]))
            self.fare.sol_bas()
            self.asama = "surukleme"

    def bitir(self, simdi):
        """Basparmak ayrildi (ya da el kayboldu)."""
        if self.asama == "kilitli":
            self.fare.tikla(int(self.kilit_nokta[0]), int(self.kilit_nokta[1]))
            self.tik_sayaci += 1
            self.serbest_zaman = simdi + TIK_SONRASI_KILIT
        elif self.asama == "surukleme":
            self.fare.sol_birak()
        self.asama = None

    @property
    def mesgul(self):
        return self.asama is not None

    def imlec_serbest(self, simdi):
        """Imlec su an hareket edebilir mi?"""
        if self.asama == "kilitli":
            return False
        if self.asama == "surukleme":
            return True
        return simdi >= self.serbest_zaman


# --- Arayuz ------------------------------------------------------------------


def hud_ciz(kare, mod, aktif, fps, oran, tik, tik_parlama):
    yukseklik, genislik = kare.shape[:2]

    x1, y1, x2, y2 = AKTIF_BOLGE
    cv2.rectangle(kare, (int(x1 * genislik), int(y1 * yukseklik)),
                  (int(x2 * genislik), int(y2 * yukseklik)), (90, 90, 90), 1)

    cv2.rectangle(kare, (0, 0), (genislik, 34), (30, 30, 30), -1)
    durum = "ACIK" if aktif else "KAPALI (BOSLUK ile ac)"
    cv2.putText(kare, f"Kontrol: {durum}", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (120, 224, 0) if aktif else (60, 60, 220), 2)
    cv2.putText(kare, f"Mod: {mod}", (int(genislik * 0.45), 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(kare, f"{fps:.0f} FPS", (genislik - 78, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    if tik.asama == "kilitli":
        yazi, renk = "BEKLIYOR (imlec kilitli)", (0, 200, 255)
    elif tik.asama == "surukleme":
        yazi, renk = "SURUKLUYOR", (0, 140, 255)
    elif tik_parlama:
        yazi, renk = "TIK!", (120, 255, 120)
    else:
        yazi, renk = "", (255, 255, 255)
    if yazi:
        cv2.putText(kare, yazi, (10, yukseklik - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, renk, 2)

    if oran is not None:
        cv2.putText(kare, f"birlesme: {oran:.2f} (esik {BIRLESIK_ESIK})",
                    (genislik - 258, yukseklik - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1)
    cv2.putText(kare, f"tik: {tik.tik_sayaci}", (genislik - 258, yukseklik - 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 170, 170), 1)


def el_ciz(kare, lms, birlesik, kilitli):
    yukseklik, genislik = kare.shape[:2]

    def nokta(i):
        return int(lms[i].x * genislik), int(lms[i].y * yukseklik)

    for i, lm in enumerate(lms):
        vurgu = i in (BASPARMAK_UC, ISARET_UC)
        cv2.circle(kare, (int(lm.x * genislik), int(lm.y * yukseklik)),
                   6 if vurgu else 3,
                   (0, 200, 255) if vurgu else (0, 140, 255), -1)
    if birlesik:
        cv2.line(kare, nokta(BASPARMAK_UC), nokta(ISARET_UC), (0, 200, 255), 3)
    if kilitli:
        cv2.circle(kare, nokta(ISARET_UC), 16, (0, 200, 255), 2)


# --- Ana dongu ---------------------------------------------------------------


def main():
    ortak.modelleri_dogrula(MODEL_PATH)

    cv2.namedWindow(PENCERE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PENCERE, 520, 400)
    try:  # onizleme kontrol ettigin pencerelerin altinda kaybolmasin
        cv2.setWindowProperty(PENCERE, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass
    ortak.acilis_ekrani(PENCERE)

    fare = Fare()
    tik = TikDurumu(fare)
    suzgec = ImlecSuzgeci()

    secenekler = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,  # fare kontrolunde tek el yeterli, hizli olsun
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    kamera = ortak.kamera_ac(KAMERA_INDEX, KAMERA_GENISLIK, KAMERA_YUKSEKLIK,
                             KAMERA_FPS)

    aktif = True
    birlesik = False
    son_sag_tik = 0.0
    sag_tik_hazir = True
    kaydirma_ref = None
    kaydirma_birikim = 0.0
    tik_parlama_bitis = 0.0
    onceki_zaman = time.time()
    fps = 0.0

    try:
        with vision.HandLandmarker.create_from_options(secenekler) as algilayici:
            while True:
                kare, yeni = kamera.oku()
                if not yeni:
                    # Yeni kare yok: bosuna islem yapma, sadece tuslari yokla
                    if cv2.waitKey(1) & 0xFF == 27 or esc_basili():
                        break
                    if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
                        break
                    continue

                kare = cv2.flip(kare, 1)
                rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
                simdi = time.time()
                sonuc = algilayici.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                    int(simdi * 1000),
                )

                mod = "EL YOK"
                oran = None

                if sonuc.hand_landmarks and sonuc.hand_world_landmarks:
                    lms = sonuc.hand_landmarks[0]           # 2B: cizim + imlec konumu
                    dunya = sonuc.hand_world_landmarks[0]   # 3B: jest cozumleme
                    mod = modu_belirle(dunya)
                    oran = birlesme_orani(dunya)

                    # Histerezis: esikte titreyip cift tik uretmesin
                    onceki_birlesik = birlesik
                    birlesik = oran < (AYRIK_ESIK if birlesik else BIRLESIK_ESIK)

                    ham = ekrana_esle(lms[ISARET_UC], fare.genislik, fare.yukseklik)
                    hedef = suzgec(ham[0], ham[1], simdi)

                    if not aktif:
                        if tik.mesgul:
                            tik.bitir(simdi)
                    else:
                        # --- Sol tik / surukleme ---
                        # Tik yalniz IMLEC modunda baslar; basladiktan sonra parmak
                        # pozu bozulsa da surukleme kesilmez.
                        if birlesik and not onceki_birlesik and mod == "IMLEC":
                            tik.basla(hedef, simdi)
                        elif not birlesik and onceki_birlesik and tik.mesgul:
                            tik.bitir(simdi)
                            if tik.asama is None:
                                tik_parlama_bitis = simdi + 0.35
                        elif tik.mesgul:
                            tik.guncelle(hedef, simdi)

                        # --- Imlec hareketi ---
                        if (mod == "IMLEC" or tik.mesgul) and tik.imlec_serbest(simdi):
                            fare.tasi(int(hedef[0]), int(hedef[1]))

                        # --- Kaydirma ---
                        if mod == "KAYDIRMA" and not tik.mesgul:
                            simdi_y = lms[ISARET_UC].y
                            if kaydirma_ref is not None:
                                fark = kaydirma_ref - simdi_y
                                if abs(fark) > KAYDIRMA_OLU_BOLGE:
                                    kaydirma_birikim += fark * KAYDIRMA_KAZANC
                                    while abs(kaydirma_birikim) >= 120:
                                        adim = 120 if kaydirma_birikim > 0 else -120
                                        fare.kaydir(adim)
                                        kaydirma_birikim -= adim
                            kaydirma_ref = simdi_y
                        else:
                            kaydirma_ref = None
                            kaydirma_birikim = 0.0

                        # --- Sag tik: poza girildiginde bir kez ---
                        if mod == "SAG TIK" and not tik.mesgul:
                            if sag_tik_hazir and simdi - son_sag_tik > SAG_TIK_BEKLEME:
                                fare.sag_tik()
                                son_sag_tik = simdi
                                sag_tik_hazir = False
                        elif mod != "SAG TIK":
                            sag_tik_hazir = True

                    if tik.asama == "surukleme":
                        mod = "SURUKLEME"
                    el_ciz(kare, lms, birlesik, tik.asama == "kilitli")
                else:
                    if tik.mesgul:
                        tik.bitir(simdi)   # el kaybolursa tus basili kalmasin
                    birlesik = False
                    kaydirma_ref = None
                    sag_tik_hazir = True
                    suzgec.sifirla()       # el geri gelince imlec suzulmeden yerini alsin

                simdi2 = time.time()
                fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, simdi2 - onceki_zaman))
                onceki_zaman = simdi2
                hud_ciz(kare, mod, aktif, fps, oran, tik, simdi < tik_parlama_bitis)

                cv2.imshow(PENCERE, kare)
                tus = cv2.waitKey(1) & 0xFF
                if tus == ord(" "):
                    aktif = not aktif
                    if not aktif and tik.mesgul:
                        tik.bitir(time.time())
                if tus == 27 or esc_basili():
                    break
                if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        fare.sol_birak()  # cikarken fare basili kalmasin
        kamera.kapat()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    ortak.guvenli_calistir(main, "El Fare - Hata")
