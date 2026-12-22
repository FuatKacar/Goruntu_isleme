"""Nesne adini sesli soyleme (Windows SAPI).

Ek bir paket kurmadan calissin diye Windows'un kendi konusma motoru
(System.Speech) kullanilir. Her seferinde yeni bir PowerShell baslatmak ~500 ms
surdugu icin tek bir PowerShell sureci acilip acik tutulur; soylenecek metinler
o surece stdin'den satir satir gonderilir.

Metin base64'lenerek gonderilir: boru hattinda kod sayfasi uyusmazligi yuzunden
Turkce karakterlerin bozulmasi baska turlu engellenemiyor.

Turkce ses paketi kurulu degilse (Windows'ta varsayilan olarak kurulu degildir)
ingilizce ses Turkce metni okuyamaz. Bu durumda metin, ingilizce sesin dogru
telaffuz edecegi bicimde yeniden yazilir: "sise" -> "sheesheh". Kusursuz degil
ama anlasilir. Dogal sonuc icin:
    Ayarlar > Saat ve dil > Dil ve bolge > Turkce > Konusma paketi
"""

import base64
import queue
import subprocess
import threading

# PowerShell tarafi: sesi sec, sonra stdin'den gelen satirlari oku ve soyle.
_BETIK = r"""
Add-Type -AssemblyName System.Speech
$konusmaci = New-Object System.Speech.Synthesis.SpeechSynthesizer
$tr = $konusmaci.GetInstalledVoices() |
      Where-Object { $_.VoiceInfo.Culture.Name -like 'tr*' -and $_.Enabled } |
      Select-Object -First 1
if ($tr) { $konusmaci.SelectVoice($tr.VoiceInfo.Name); Write-Output 'TR' }
else { Write-Output 'EN' }
$konusmaci.Rate = 1
while ($true) {
    $satir = [Console]::In.ReadLine()
    if ($satir -eq $null) { break }
    if ($satir.Length -eq 0) { continue }
    $metin = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($satir))
    $konusmaci.Speak($metin)
}
"""

# Turkce harflerin ingilizce sesin dogru okuyacagi karsiliklari.
_SESLETIM = {
    "a": "ah", "e": "eh", "ı": "uh", "i": "ee", "o": "oh", "ö": "ur",
    "u": "oo", "ü": "ew", "c": "j", "ç": "ch", "ş": "sh", "ğ": "",
    "j": "zh", "y": "y", "v": "v", "r": "r",
}
_SESLILER = set("aeıioöuü")


def sesletim(metin):
    """Turkce metni, ingilizce bir sesin okuyabilecegi harflere cevirir."""
    cikti = []
    onceki = ""
    for harf in metin.lower():
        if harf == "g" and onceki in _SESLILER:
            cikti.append("g")           # "gh" degil: sesli sonrasi zaten sert okunur
        elif harf == "s" and onceki in _SESLILER:
            cikti.append("ss")          # ingilizcede sesliler arasi s -> z olur
        elif harf == "g":
            cikti.append("gh")          # "gitar" -> "jitar" olmasin
        else:
            cikti.append(_SESLETIM.get(harf, harf))
        onceki = harf
    return "".join(cikti)


class Seslendirici:
    """Arka planda konusan sira. soyle() cagrisi ana donguyu bekletmez."""

    def __init__(self, acik=True):
        self.acik = acik
        self.turkce_ses = False     # gercek bir tr-TR sesi bulundu mu
        self.calisir = False        # motor ayaga kalkti mi
        self._kuyruk = queue.Queue()
        self._surec = None
        self._durdur = threading.Event()
        self._is = threading.Thread(target=self._dongu, daemon=True)
        self._is.start()

    # --- PowerShell surecini ac ---
    def _baslat(self):
        kodlu = base64.b64encode(_BETIK.encode("utf-16-le")).decode("ascii")
        bayraklar = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
        self._surec = subprocess.Popen(
            ["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", kodlu],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=bayraklar,
        )
        ilk = self._surec.stdout.readline().decode("ascii", "ignore").strip()
        self.turkce_ses = ilk == "TR"
        self.calisir = True

    def _dongu(self):
        try:
            self._baslat()
        except Exception:
            self.calisir = False
            return

        while not self._durdur.is_set():
            try:
                metin = self._kuyruk.get(timeout=0.25)
            except queue.Empty:
                continue
            if metin is None:
                break
            try:
                soylenecek = metin if self.turkce_ses else sesletim(metin)
                paket = base64.b64encode(soylenecek.encode("utf-8")) + b"\r\n"
                self._surec.stdin.write(paket)
                self._surec.stdin.flush()
            except Exception:
                self.calisir = False
                break

    def soyle(self, metin):
        """Sirayi biriktirmez: konusulacaklar birikmisse yenisi atlanir."""
        if not self.acik or not metin:
            return
        if self._kuyruk.qsize() >= 2:
            return
        self._kuyruk.put(metin)

    def ac_kapat(self):
        self.acik = not self.acik
        return self.acik

    def kapat(self):
        self._durdur.set()
        self._kuyruk.put(None)
        if self._surec is not None:
            try:
                self._surec.stdin.close()
            except Exception:
                pass
            try:
                self._surec.wait(timeout=1.0)
            except Exception:
                self._surec.kill()


if __name__ == "__main__":
    import time

    ses = Seslendirici()
    time.sleep(2.0)
    print("motor:", "calisiyor" if ses.calisir else "yok",
          "| turkce ses:", ses.turkce_ses)
    print("ornek sesletim:", sesletim("elinde şişe var"))
    for kelime in ("kalem", "cep telefonu", "şişe"):
        ses.soyle(kelime)
        time.sleep(1.6)
    ses.kapat()
