"""ornekler/ klasorundeki etiketli karelerde isabet olcer.

    .venv\\Scripts\\python.exe olcum.py                    # varsayilan kurulum
    .venv\\Scripts\\python.exe olcum.py --acik so400m      # acik sozlukle
    .venv\\Scripts\\python.exe olcum.py --acik yok         # eski boru hatti
    .venv\\Scripts\\python.exe olcum.py --ayrinti          # her karede ne oldu
    .venv\\Scripts\\python.exe olcum.py --kaydet oncesi.json
    .venv\\Scripts\\python.exe olcum.py --karsilastir oncesi.json

Dosya adinin alt cizgiden onceki kismi dogru cevabi verir (sise_3.jpg -> "sise").

Uc grup ayri ayri raporlanir
----------------------------
Sorulan soru "isabet yuzde kac" degil, *hangi turden hata yapiyoruz*:

  sozlukte var   Nesne modellerin sozlugunde zaten var (telefon, bardak, makas).
                 Buradaki hata saf ISABET hatasi -- dogru ismi bulamiyoruz.
  sozlukte yok   COCO'da da ImageNet'te de olmayan nesneler (kalem, sarj
                 kablosu, kart). Buradaki hata KAPSAM hatasi -- ismi zaten
                 soyleyemezdik. Acik sozlugun (SigLIP) kazanmasi gereken yer.
  sessizlik      Dogru cevabin "hicbir sey deme" oldugu kareler: bos el.
                 Yanlis pozitifleri olcer.

Ikisi ayrilmadan bakildiginda tek bir yuzde cikar ve hangi yatirimin ise
yaradigi gorunmez.
"""

import argparse
import glob
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

import etiketler
import hand_object as ho
import ortak

KLASOR = ortak.KOK / "ornekler"

IC, DIS, SESSIZ = "sözlükte var", "sözlükte yok", "sessizlik"

# dosya oneki -> (kabul edilen cevaplar, grup)
#
# Bir nesnenin birden fazla makul adi olabilir; bardak/kupa/fincan hepsi dogru
# sayilir. Bos kume "dogru cevap sessizlik" demek.
NESNELER = {
    # --- sozlukte var: isabet hatasini olcer ---
    "sise": ({"şişe", "su şişesi", "içecek şişesi", "şarap şişesi"}, IC),
    "bardak": ({"bardak", "kupa", "fincan", "kadeh"}, IC),
    "kupa": ({"kupa", "bardak", "fincan"}, IC),
    "telefon": ({"cep telefonu", "telefon"}, IC),
    "kitap": ({"kitap", "çizgi roman", "klasör", "menü", "defter", "dergi"}, IC),
    "makas": ({"makas"}, IC),
    "kumanda": ({"kumanda"}, IC),
    "saat": ({"saat", "kol saati", "dijital saat"}, IC),
    "gozluk": ({"gözlük", "güneş gözlüğü"}, IC),
    "kasik": ({"kaşık", "tahta kaşık", "kepçe"}, IC),
    "catal": ({"çatal"}, IC),
    "muz": ({"muz"}, IC),
    "elma": ({"elma"}, IC),
    "fare": ({"bilgisayar faresi"}, IC),
    "cakmak": ({"çakmak"}, IC),
    "cuzdan": ({"cüzdan"}, IC),

    # --- sozlukte yok: kapsam hatasini olcer ---
    # Bunlarin hicbiri COCO'nun 80 ya da ImageNet'in ele alinabilir siniflarinda
    # yok. Eski boru hattinin yapisal olarak kaybettigi grup; acik sozlugun
    # kazanmasi gereken yer.
    "kalem": ({"kalem", "tükenmez kalem", "keçeli kalem", "kurşun kalem"}, DIS),
    "kulaklik": ({"kulaklık"}, DIS),
    "sarj-kablosu": ({"şarj kablosu", "şarj aleti"}, DIS),
    "kart": ({"kart"}, DIS),
    "anahtar": ({"anahtar", "anahtarlık"}, DIS),
    "mendil": ({"mendil"}, DIS),
    "silgi": ({"silgi"}, DIS),
    "usb": ({"usb bellek"}, DIS),
    "tornavida": ({"tornavida"}, DIS),
    "makbuz": ({"makbuz", "bilet", "kağıt"}, DIS),

    # --- dogru cevap sessizlik ---
    "bos": (set(), SESSIZ),
    "bos-yumruk": (set(), SESSIZ),
    "bos-acik": (set(), SESSIZ),
}

GRUP_SIRASI = (IC, DIS, SESSIZ)


def secenekler():
    a = argparse.ArgumentParser(description="ornekler/ uzerinde isabet olcer.")
    a.add_argument("--model", choices=("lite0", "lite2"), default="lite0",
                   help="dedektor boyu")
    a.add_argument("--acik", choices=("yok", "base", "so400m"), default=None,
                   help="acik sozluklu tanima (SigLIP)")
    a.add_argument("--iki-sinif", action="store_true",
                   help="acik sozluk varken EfficientNet de calissin")
    a.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None)
    a.add_argument("--ayrinti", action="store_true",
                   help="her karede hangi asamanin ne dedigini yaz")
    a.add_argument("--klasor", default=str(KLASOR))
    a.add_argument("--kaydet", help="sonucu JSON olarak yaz")
    a.add_argument("--karsilastir", help="onceki bir JSON ile farki goster")
    return a.parse_args()


def grup_ve_kabul(onek):
    kabul, grup = NESNELER.get(onek, (None, None))
    if grup is None:                       # tabloda yoksa: adin kendisi beklenir
        return {onek}, IC
    return kabul, grup


def kabul_edilir(tahmin, kabul):
    if not kabul:                          # dogru cevap: hicbir sey dememek
        return tahmin is None
    if tahmin is None:
        return False
    return any(etiketler.uyusuyor(tahmin, k) for k in kabul)


def olc(secenek, kareler, yaz=True):
    """Butun kareleri isler. Doner: (satirlar, sureler)."""
    ortak.modelleri_dogrula(ortak.EL_MODELI, ortak.NESNE_MODELLERI[secenek.model],
                            ortak.SINIF_MODELI)
    el_alg = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ortak.EL_MODELI)),
            running_mode=vision.RunningMode.IMAGE, num_hands=1,
            min_hand_detection_confidence=ho.EL_GUVENI))

    acik, kurulum = ho.acik_kur(secenek.acik, secenek.tta)
    motor = ho.TanimaMotoru(ortak.NESNE_MODELLERI[secenek.model], ortak.SINIF_MODELI,
                            acik=acik, eski_sinif=secenek.iki_sinif)

    satirlar, sureler = [], []
    if yaz:
        print(f"{len(kareler)} kare · dedektor {secenek.model} · {kurulum}"
              + (" · +efficientnet" if secenek.iki_sinif else "") + "\n")
        print(f"{'kare':20s} {'grup':13s} {'beklenen':13s} {'cikan':19s} durum")
        print("-" * 88)

    for yol in kareler:
        ad = Path(yol).stem
        onek = ad.rsplit("_", 1)[0]
        kabul, grup = grup_ve_kabul(onek)

        kare = cv2.imread(yol)
        if kare is None:
            continue
        rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        eller = ho.elleri_coz(el_alg.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)),
            kare.shape[1], kare.shape[0])

        if not eller:
            satirlar.append({"kare": ad, "grup": grup, "beklenen": onek,
                             "tahmin": None, "durum": "elyok"})
            if yaz:
                print(f"{ad:20s} {grup:13s} {onek:13s} {'-':19s} el bulunamadi")
            continue

        t0 = time.perf_counter()
        bulgu, odak, ham = motor.tek_el_tani(rgb, eller[0])
        sureler.append((time.perf_counter() - t0) * 1000)

        tahmin = bulgu.tr if bulgu else None
        dogru = kabul_edilir(tahmin, kabul)
        durum = "dogru" if dogru else ("sessiz" if tahmin is None else "yanlis")
        satirlar.append({"kare": ad, "grup": grup, "beklenen": onek,
                         "tahmin": tahmin, "durum": durum,
                         "skor": round(bulgu.skor, 3) if bulgu else None,
                         "kaynak": bulgu.kaynak if bulgu else None,
                         "emin": bulgu.emin if bulgu else None})

        if yaz:
            etiket = {"dogru": "DOĞRU", "sessiz": "sessiz kaldı",
                      "yanlis": "YANLIŞ"}[durum]
            ek = (f" [{bulgu.kaynak}, %{bulgu.skor*100:.0f}"
                  f"{'' if bulgu.emin else ', belki'}]") if bulgu else ""
            print(f"{ad:20s} {grup:13s} {onek:13s} {str(tahmin):19s} {etiket}{ek}")

            if secenek.ayrinti:
                print(f"      el olcek={eller[0].olcek:.0f} kivrik={eller[0].kivrik}"
                      f" · dedektor: "
                      + ", ".join(f"{a} %{s*100:.0f}" for _, a, s in ham[:4]))
                if acik is not None:
                    r = acik.kutuyu_tani(rgb, ho.kirpma_bolgesi(
                        eller[0], kare.shape[1], kare.shape[0]))
                    print(f"      el cevresi: negatif %{r.negatif*100:.0f} | "
                          + ", ".join(f"{a or '·bos·'} %{p*100:.0f}"
                                      for a, p in r.ilk))

    motor.kapat()
    return satirlar, sureler


def ozet(satirlar):
    """Grup basina (dogru, yanlis, sessiz, elyok) sayilari."""
    tablo = {g: Counter() for g in GRUP_SIRASI}
    for s in satirlar:
        tablo.setdefault(s["grup"], Counter())[s["durum"]] += 1
    return tablo


def rapor_yaz(tablo, sureler):
    print("-" * 88)
    print(f"{'grup':15s} {'kare':>5s} {'DOĞRU':>7s} {'YANLIŞ':>7s} "
          f"{'sessiz':>7s} {'el yok':>7s} {'isabet':>8s}")
    genel = Counter()
    for grup in GRUP_SIRASI:
        say = tablo.get(grup)
        if not say:
            continue
        genel.update(say)
        olculen = say["dogru"] + say["yanlis"] + say["sessiz"]
        oran = f"%{say['dogru'] / olculen * 100:.0f}" if olculen else "-"
        print(f"{grup:15s} {olculen:5d} {say['dogru']:7d} {say['yanlis']:7d} "
              f"{say['sessiz']:7d} {say['elyok']:7d} {oran:>8s}")

    olculen = genel["dogru"] + genel["yanlis"] + genel["sessiz"]
    if olculen:
        print(f"{'TOPLAM':15s} {olculen:5d} {genel['dogru']:7d} {genel['yanlis']:7d} "
              f"{genel['sessiz']:7d} {genel['elyok']:7d} "
              f"{'%' + format(genel['dogru'] / olculen * 100, '.0f'):>8s}")
    if sureler:
        sureler = sorted(sureler)
        print(f"\ntanıma süresi: ortanca {sureler[len(sureler)//2]:.0f} ms/kare, "
              f"en kötü %10 {sureler[int(len(sureler)*0.9)]:.0f} ms")


def hatalari_yaz(satirlar):
    hatalar = [s for s in satirlar if s["durum"] in ("yanlis", "sessiz")]
    if not hatalar:
        return
    print("\nDüzeltilecekler:")
    for grup in GRUP_SIRASI:
        grubun = [h for h in hatalar if h["grup"] == grup]
        if not grubun:
            continue
        print(f"  [{grup}]")
        for h in grubun:
            ne = h["tahmin"] if h["tahmin"] else "sessiz kaldı"
            print(f"    {h['kare']}: '{h['beklenen']}' beklenirken '{ne}'")


def karsilastir(onceki_yol, satirlar):
    """Iki olcumun fark eden karelerini gosterir."""
    onceki = {s["kare"]: s for s in json.loads(
        Path(onceki_yol).read_text(encoding="utf-8"))["satirlar"]}
    degisen = []
    for s in satirlar:
        o = onceki.get(s["kare"])
        if o and (o["durum"], o["tahmin"]) != (s["durum"], s["tahmin"]):
            degisen.append((s["kare"], o, s))
    if not degisen:
        print(f"\n{onceki_yol} ile fark yok.")
        return

    kazanc = sum(1 for _, o, y in degisen
                 if y["durum"] == "dogru" and o["durum"] != "dogru")
    kayip = sum(1 for _, o, y in degisen
                if o["durum"] == "dogru" and y["durum"] != "dogru")
    print(f"\n{onceki_yol} ile fark: +{kazanc} kazanç, -{kayip} kayıp "
          f"({len(degisen)} kare değişti)")
    for kare, o, y in degisen:
        ok = "+" if y["durum"] == "dogru" else ("-" if o["durum"] == "dogru" else "~")
        print(f"  {ok} {kare:20s} {str(o['tahmin']):18s} -> {str(y['tahmin'])}")


def main():
    secenek = secenekler()
    klasor = Path(secenek.klasor)
    kareler = sorted(glob.glob(str(klasor / "*.jpg")))
    if not kareler:
        print(f"{klasor} bos.\n\nOnce ornek topla:\n"
              "    .venv\\Scripts\\python.exe ornek_topla.py kalem\n"
              "    .venv\\Scripts\\python.exe ornek_topla.py --liste")
        return

    satirlar, sureler = olc(secenek, kareler)
    tablo = ozet(satirlar)
    rapor_yaz(tablo, sureler)
    hatalari_yaz(satirlar)

    if secenek.karsilastir:
        karsilastir(secenek.karsilastir, satirlar)
    if secenek.kaydet:
        Path(secenek.kaydet).write_text(json.dumps(
            {"kurulum": {"model": secenek.model, "acik": secenek.acik,
                         "iki_sinif": secenek.iki_sinif, "tta": secenek.tta},
             "satirlar": satirlar}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n-> {secenek.kaydet}")


if __name__ == "__main__":
    ortak.guvenli_calistir(main, "Olcum - Hata")
