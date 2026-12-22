"""Esikleri tahminle degil aramayla secer (acik sozluk kurulumu icin).

    .venv\\Scripts\\python.exe ayar_tara.py
    .venv\\Scripts\\python.exe ayar_tara.py --acik so400m --en-iyi 15
    .venv\\Scripts\\python.exe ayar_tara.py --sabit ACIK_NEGATIF_ESIGI=0.5

Neden ayri bir arac
-------------------
hand_object.py'de elle ayarlanmis yarim duzine esik var (ACIK_ESIGI,
ACIK_UYUSMA_ESIGI, ACIK_NEGATIF_ESIGI...). Bunlari tek tek degistirip olcum.py
calistirmak hem yavas hem de birbirlerini etkilediklerini gormeyi imkansiz
kiliyor: negatif esigini gevsetince belki esigini de sikmak gerekiyor.

Isin pahali kismi modeller. Bir esik degistiginde goruntuler degismiyor, yalniz
*karar* degisiyor. Bu yuzden arac once her kare icin agir isi bir kez yapip
sonucu onbellege alir (dedektor kutulari + her aday icin SigLIP dagilimi),
sonra butun kombinasyonlari bu onbellek uzerinde saniyeler icinde dener.
40 kare x 200 kombinasyon, tek bir olcum turu kadar surer.

Kayma korumasi
--------------
Onbellek uzerinden karar veren replay() ile canli boru hattinin ayni sonucu
verdigi, varsayilan esiklerle bastan dogrulanir. Tutmazsa arac durur -- yoksa
gercekte olmayan bir kurulumu "en iyi" diye onerebilirdi.
"""

import argparse
import glob
import itertools
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

import hand_object as ho
import olcum
import ortak

# Taranan esikler ve denenecek degerler. Tumunun carpimi alinir; listeleri
# buyutmeden once kombinasyon sayisina bak (ekranda yaziliyor).
IZGARA = {
    "ACIK_ESIGI": (0.25, 0.30, 0.35, 0.40, 0.50),
    "ACIK_UYUSMA_ESIGI": (0.10, 0.15, 0.20),
    "ACIK_BELKI_ESIGI": (0.18, 0.25, 0.35, 0.45),
    "ACIK_NEGATIF_ESIGI": (0.40, 0.55, 0.70),
    "ACIK_DEDEKTOR_TEK": (0.55, 0.75, 1.01),      # 1.01 = kural kapali
}


def secenekler():
    a = argparse.ArgumentParser(description="Esik izgarasini tarar.")
    a.add_argument("--model", choices=("lite0", "lite2"), default="lite0")
    a.add_argument("--acik", choices=("base", "so400m"), default="base")
    a.add_argument("--klasor", default=str(olcum.KLASOR))
    a.add_argument("--en-iyi", type=int, default=10, help="kac satir yazilsin")
    a.add_argument("--sabit", action="append", default=[],
                   help="bir esigi sabitle, orn: ACIK_NEGATIF_ESIGI=0.5")
    return a.parse_args()


# --- Onbellek ----------------------------------------------------------------


def onbellek_kur(secenek, kareler):
    """Her kare icin agir isi bir kez yapar.

    Doner: [{ad, grup, kabul, adaylar, cevre}] -- adaylar ve cevre, karar
    asamasinin ihtiyac duydugu her seyi tasir (kutu, dedektorun adi/skoru,
    SigLIP dagilimi).
    """
    el_alg = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ortak.EL_MODELI)),
            running_mode=vision.RunningMode.IMAGE, num_hands=1,
            min_hand_detection_confidence=ho.EL_GUVENI))
    acik, _ = ho.acik_kur(secenek.acik)
    motor = ho.TanimaMotoru(ortak.NESNE_MODELLERI[secenek.model], ortak.SINIF_MODELI,
                            acik=acik, eski_sinif=False)

    kayitlar = []
    baslangic = time.time()
    for i, yol in enumerate(kareler):
        ad = Path(yol).stem
        onek = ad.rsplit("_", 1)[0]
        kabul, grup = olcum.grup_ve_kabul(onek)

        kare = cv2.imread(yol)
        if kare is None:
            continue
        rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        yukseklik, genislik = rgb.shape[:2]
        eller = ho.elleri_coz(el_alg.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)), genislik, yukseklik)
        if not eller:
            kayitlar.append({"ad": ad, "grup": grup, "kabul": kabul,
                             "adaylar": [], "cevre": None, "elyok": True})
            continue

        el = eller[0]
        odak = ho.odak_bolgesi(el, genislik, yukseklik)
        ham = motor._odakta_algila(rgb, odak)
        adaylar = []
        for kutu, coco_ad, coco_skor in motor._adaylari_sirala(el, ham, odak):
            coco_tr = (ho.etiketler.coco_tr(coco_ad)
                       if coco_ad in ho.etiketler.COCO_TR else None)
            if coco_ad in ho.etiketler.ELDE_OLMAZ:
                coco_tr = None
            adaylar.append((kutu, coco_tr, coco_skor,
                            motor._acik_tani(rgb, kutu, el)))

        cevre = None
        if el.kivrik >= 1:
            kutu = ho.kirpma_bolgesi(el, genislik, yukseklik)
            if kutu[2] - kutu[0] >= 32:
                cevre = (kutu, motor._acik_tani(rgb, kutu, el))

        kayitlar.append({"ad": ad, "grup": grup, "kabul": kabul,
                         "adaylar": adaylar, "cevre": cevre, "elyok": False})
        print(f"\r  onbellek {i + 1}/{len(kareler)}", end="", flush=True)

    print(f"\r  onbellek {len(kareler)}/{len(kareler)}  "
          f"({time.time() - baslangic:.0f} sn)")
    motor.kapat()
    return kayitlar, motor


def replay(kayit, motor):
    """Onbellekteki kareden nihai bulguyu uretir -- esikler modul sabitlerinden.

    Canli tek_el_tani() ile ayni sirayi izler: adaylar sirayla, erken cikisla;
    sonra (yeterince emin degilse) el cevresi kirpimi ve agirlik karsilastirmasi.
    Bu esdeglik dogrula() ile her calistirmada sinaniyor.
    """
    bulgu = None
    for kutu, coco_tr, coco_skor, acik in kayit["adaylar"]:
        aday = motor._acikla_karar(kutu, acik, coco_tr, coco_skor, None)
        if aday is None:
            continue
        if "+" in aday.kaynak:
            bulgu = aday
            break
        if aday.emin and aday.skor >= ho.ACIK_ERKEN_CIKIS:
            bulgu = aday
            break
        if bulgu is None or ho._bulgu_agirligi(aday) > ho._bulgu_agirligi(bulgu):
            bulgu = aday

    yeterli = bulgu is not None and bulgu.emin and bulgu.skor >= ho.ACIK_ERKEN_CIKIS
    if not yeterli and kayit["cevre"] is not None:
        kutu, acik = kayit["cevre"]
        cevre = None
        if acik.tr is not None and acik.negatif < ho.ACIK_NEGATIF_ESIGI:
            if acik.skor >= ho.ACIK_ESIGI:
                cevre = ho.Bulgu(kutu=kutu, tr=acik.tr, en=acik.en, skor=acik.skor,
                                 kaynak="acik", ilk=acik.ilk)
            elif acik.skor >= ho.ACIK_BELKI_ESIGI:
                cevre = ho.Bulgu(kutu=kutu, tr=acik.tr, en=acik.en, skor=acik.skor,
                                 kaynak="acik", emin=False, ilk=acik.ilk)
        if cevre is not None and (bulgu is None or
                                  ho._bulgu_agirligi(cevre) > ho._bulgu_agirligi(bulgu)):
            bulgu = cevre
    return bulgu


def puanla(kayitlar, motor):
    """Bir esik kurulumunun grup bazinda dogru sayilari."""
    say = {g: [0, 0] for g in olcum.GRUP_SIRASI}      # [dogru, olculen]
    for kayit in kayitlar:
        if kayit["elyok"]:
            continue
        bulgu = replay(kayit, motor)
        tahmin = bulgu.tr if bulgu else None
        say[kayit["grup"]][1] += 1
        if olcum.kabul_edilir(tahmin, kayit["kabul"]):
            say[kayit["grup"]][0] += 1
    return say


def dogrula(kayitlar, motor, secenek, kareler):
    """Replay ile canli boru hattinin ayni sonucu verdigini sinar."""
    ayar = argparse.Namespace(model=secenek.model, acik=secenek.acik,
                              iki_sinif=False, tta=None, ayrinti=False,
                              klasor=secenek.klasor)
    canli, _ = olcum.olc(ayar, kareler, yaz=False)
    canli = {s["kare"]: s["tahmin"] for s in canli}

    fark = []
    for kayit in kayitlar:
        if kayit["elyok"]:
            continue
        bulgu = replay(kayit, motor)
        tahmin = bulgu.tr if bulgu else None
        if canli.get(kayit["ad"]) != tahmin:
            fark.append((kayit["ad"], canli.get(kayit["ad"]), tahmin))
    if fark:
        satirlar = "\n".join(f"    {a}: canli={c} replay={r}" for a, c, r in fark[:8])
        raise RuntimeError(
            "replay() canli boru hattindan sapiyor; tarama guvenilir degil.\n"
            "hand_object.tek_el_tani degistiyse ayar_tara.replay da guncellenmeli.\n"
            f"{satirlar}")
    print(f"  replay dogrulandi ({len(kayitlar)} kare, sapma yok)")


# --- Tarama ------------------------------------------------------------------


def main():
    secenek = secenekler()
    kareler = sorted(glob.glob(str(Path(secenek.klasor) / "*.jpg")))
    if not kareler:
        print(f"{secenek.klasor} bos. Once ornek topla:\n"
              "    .venv\\Scripts\\python.exe ornek_topla.py --liste")
        return

    izgara = {k: v for k, v in IZGARA.items()}
    for sabit in secenek.sabit:
        ad, _, deger = sabit.partition("=")
        izgara[ad.strip()] = (float(deger),)

    adlar = list(izgara)
    kombinasyonlar = list(itertools.product(*(izgara[a] for a in adlar)))
    print(f"{len(kareler)} kare · {secenek.acik} · "
          f"{len(kombinasyonlar)} kombinasyon\n")

    kayitlar, motor = onbellek_kur(secenek, kareler)
    dogrula(kayitlar, motor, secenek, kareler)

    varsayilan = {a: getattr(ho, a) for a in adlar}
    sonuclar = []
    baslangic = time.time()
    for i, degerler in enumerate(kombinasyonlar):
        for ad, deger in zip(adlar, degerler):
            setattr(ho, ad, deger)
        say = puanla(kayitlar, motor)
        dogru = sum(d for d, _ in say.values())
        olculen = sum(t for _, t in say.values())
        sonuclar.append((dogru / max(1, olculen), say, dict(zip(adlar, degerler))))
        print(f"\r  tarama {i + 1}/{len(kombinasyonlar)}", end="", flush=True)
    print(f"  ({time.time() - baslangic:.0f} sn)\n")

    for ad, deger in varsayilan.items():
        setattr(ho, ad, deger)

    sonuclar.sort(key=lambda s: -s[0])
    basliklar = "  ".join(f"{a.replace('ACIK_', '').replace('_ESIGI', ''):9s}"
                          for a in adlar)
    print(f"{'genel':>7s}  " + "  ".join(f"{g[:9]:>9s}" for g in olcum.GRUP_SIRASI)
          + "   " + basliklar)
    print("-" * (12 + 11 * len(olcum.GRUP_SIRASI) + 11 * len(adlar)))
    for oran, say, ayarlar in sonuclar[:secenek.en_iyi]:
        gruplar = "  ".join(
            f"{say[g][0]}/{say[g][1]:<7d}" if say[g][1] else f"{'-':>9s}"
            for g in olcum.GRUP_SIRASI)
        degerler = "  ".join(f"{ayarlar[a]:<9.2f}" for a in adlar)
        print(f"{oran * 100:6.1f}%  {gruplar}   {degerler}")

    en_iyi = sonuclar[0][2]
    simdiki = {a: varsayilan[a] for a in adlar}
    print("\nsimdiki  : " + ", ".join(f"{a}={varsayilan[a]}" for a in adlar))
    if en_iyi != simdiki:
        print("onerilen : " + ", ".join(f"{a}={en_iyi[a]}" for a in adlar))
        print("\nDegistirmeden once: fark tek bir karenin sansi olabilir. Ikinci\n"
              "bir ornek kumesinde de kazaniyorsa hand_object.py'ye yaz.")
    else:
        print("Simdiki degerler zaten en iyisi.")


if __name__ == "__main__":
    ortak.guvenli_calistir(main, "Ayar Tara - Hata")
