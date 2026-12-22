"""Kendi kameranla etiketli ornek toplar (esikleri gercek veriyle ayarlamak icin).

Kullanim:

    .venv\\Scripts\\python.exe ornek_topla.py --liste     # ne toplamali?
    .venv\\Scripts\\python.exe ornek_topla.py kalem

Pencere acilir. Nesneyi kameraya normal tuttugun gibi tut ve BOSLUK'a bas:
arka arkaya birkac kare kaydedilir (aciyi biraz degistirerek 2-3 kez basmak
en iyisi). q ile cikilir.

Kareler ornekler/<isim>_<sira>.jpg olarak kaydedilir. Sonra:

    .venv\\Scripts\\python.exe olcum.py

Ne toplamali
------------
olcum.py uc grubu ayri raporluyor ve soru "isabet yuzde kac" degil, *hangi
turden hata yapiyoruz*. Bunun ise yaramasi icin uc grubun da dolu olmasi lazim:

  sozlukte var   telefon, bardak, kitap, makas...   -> isabet hatasini olcer
  sozlukte yok   kalem, kulaklik, kart, anahtar...  -> kapsam hatasini olcer
  sessizlik      bos, bos-yumruk, bos-acik          -> yanlis pozitifleri olcer

Nesne basina ~20 kare yeter; acidan, uzakligi ve isigi degistirerek. Bos el
kareleri en az digerleri kadar onemli: yanlis pozitif olcusu olmadan bir esigi
dusurmenin bedelini goremezsin.
"""

import argparse
import time

import cv2

import olcum
import ortak
from ortak import yazici

PENCERE = "Ornek Topla (BOSLUK: kaydet, q: cikis)"
KLASOR = ortak.KOK / "ornekler"
SERI = 4            # bir basista kac kare
SERI_ARA = 0.25     # sn


HEDEF_KARE = 20     # nesne basina onerilen kare sayisi


def secenekler():
    a = argparse.ArgumentParser(description="Etiketli ornek kareler toplar.")
    a.add_argument("isim", nargs="?", help="nesnenin adi, orn: kalem (dosya adi olur)")
    a.add_argument("--liste", action="store_true",
                   help="hangi nesneleri toplamak gerektigini ve durumu goster")
    a.add_argument("--kamera", type=int, default=0)
    a.add_argument("--genislik", type=int, default=640)
    a.add_argument("--yukseklik", type=int, default=480)
    return a.parse_args()


def durum_yaz():
    """Her grup icin ne toplanmis, ne eksik."""
    KLASOR.mkdir(exist_ok=True)
    print(f"Hedef: nesne basina ~{HEDEF_KARE} kare.  ({KLASOR})\n")
    for grup in olcum.GRUP_SIRASI:
        onekler = [o for o, (_, g) in olcum.NESNELER.items() if g == grup]
        toplam = 0
        print(f"  [{grup}]")
        satir = []
        for onek in onekler:
            adet = len(list(KLASOR.glob(f"{onek}_*.jpg")))
            toplam += adet
            isaret = "✓" if adet >= HEDEF_KARE else ("·" if adet else " ")
            satir.append(f"{isaret} {onek} {adet or ''}".rstrip())
        print("    " + "   ".join(satir))
        print(f"    toplam {toplam} kare\n")
    print("Toplamak icin:  .venv\\Scripts\\python.exe ornek_topla.py kalem")


def main():
    secenek = secenekler()
    if secenek.liste or not secenek.isim:
        durum_yaz()
        return

    isim = ortak.ascii_yap(secenek.isim).replace(" ", "-").lower()
    KLASOR.mkdir(exist_ok=True)

    if isim not in olcum.NESNELER:
        print(f"UYARI: '{isim}' olcum.py'deki NESNELER tablosunda yok.\n"
              f"       Kareler yine kaydedilir ama olcum, dogru cevabin '{isim}'\n"
              "       kelimesinin kendisi oldugunu varsayar. Tabloya bir satir\n"
              "       eklemek daha iyi (kabul edilen adlar + grup).\n")

    mevcut = sorted(KLASOR.glob(f"{isim}_*.jpg"))
    sira = len(mevcut)
    if mevcut:
        print(f"'{isim}' icin zaten {sira} kare var, ustune eklenecek.")

    cv2.namedWindow(PENCERE, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PENCERE, int(secenek.genislik * 1.3), int(secenek.yukseklik * 1.3))
    ortak.acilis_ekrani(PENCERE, "Kamera aciliyor...")
    kamera = ortak.kamera_ac(secenek.kamera, secenek.genislik, secenek.yukseklik)

    kaydedilen = 0
    parlama = 0.0
    try:
        while True:
            kare, yeni = kamera.oku()
            if not yeni:
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue

            kare = cv2.flip(kare, 1)
            gosterim = kare.copy()
            ortak.saydam_dikdortgen(gosterim, (0, 0), (gosterim.shape[1], 32),
                                    (28, 28, 28), 0.72)
            yazici.yaz(gosterim, f"nesne: {secenek.isim}", (10, 6), 17,
                       (120, 224, 0), kalin=True)
            yazici.yaz(gosterim, f"kaydedilen: {kaydedilen}",
                       (gosterim.shape[1] - 150, 8), 14, (170, 170, 170))
            if time.time() < parlama:
                ortak.saydam_dikdortgen(gosterim, (0, 0), gosterim.shape[1::-1],
                                        (255, 255, 255), 0.35)
            yazici.yaz(gosterim, "BOŞLUK: kaydet   ·   q: çıkış",
                       (10, gosterim.shape[0] - 26), 15, (200, 200, 200))

            cv2.imshow(PENCERE, gosterim)
            tus = cv2.waitKey(1) & 0xFF
            if tus in (ord("q"), 27):
                break
            if tus == ord(" "):
                for i in range(SERI):
                    if i:
                        time.sleep(SERI_ARA)
                        yeni_kare, ok = kamera.oku()
                        if ok:
                            kare = cv2.flip(yeni_kare, 1)
                    cv2.imwrite(str(KLASOR / f"{isim}_{sira}.jpg"), kare)
                    sira += 1
                    kaydedilen += 1
                parlama = time.time() + 0.25
                print(f"  {SERI} kare kaydedildi (toplam {kaydedilen})")
            if cv2.getWindowProperty(PENCERE, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        kamera.kapat()
        cv2.destroyAllWindows()

    print(f"\n{kaydedilen} kare -> {KLASOR}")
    if kaydedilen:
        print("Olcum icin:  .venv\\Scripts\\python.exe olcum.py")


if __name__ == "__main__":
    ortak.guvenli_calistir(main, "Ornek Topla - Hata")
