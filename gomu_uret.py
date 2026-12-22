"""sozluk.py'deki adlarin metin gomulerini bir kez hesaplar.

    .venv\\Scripts\\python.exe gomu_uret.py                 # varsayilan model
    .venv\\Scripts\\python.exe gomu_uret.py --model so400m
    .venv\\Scripts\\python.exe gomu_uret.py --hepsi

sozluk.py'yi her degistirdiginde bunu yeniden calistir. Cikti:
models/gomu_<model>.npz -- calisma aninda okunan tek dosya.

Neden ayri bir adim
-------------------
SigLIP'in metin kulesi buyuk (so400m icin ~1,4 GB) ama ciktisi sabit: ayni
cumle her zaman ayni gomuyu verir. Bir kez hesaplayip saklayinca calisma
aninda ne tokenizer ne metin modeli gerekiyor; sozluk karsilastirmasi tek bir
matris carpimina iniyor.

Prompt ensemble
---------------
Her isim obegi KALIPLAR'daki tum cumlelere yerlestirilir ve gomuler ortalanir.
Tek kalibin sansina kalmamak icin: kalibin kendi kelimeleri de gomuye katkida
bulunuyor ve bazi nesneler belirli kaliplarda belirgin sekilde daha iyi
taniniyor.
"""

import argparse
import re
import string
import sys
import time
from pathlib import Path

import numpy as np

import acik_sozluk
import ortak
import sozluk

TOPLU = 16          # bir seferde kac cumle (CPU'da bellek ile hiz dengesi)
UZUNLUK = 64        # SigLIP'in metin girdisi sabit 64 belirtec


def canonlastir(metin):
    """SigLIP'in metin on islemesi: kucuk harf, noktalama yok, tek bosluk.

    Egitimde metinler boyle temizlenmis; ayni temizligi yapmazsak gomuler
    egitimdekiyle ayni uzaya dusmuyor ve zero-shot isabeti dusuyor.
    """
    metin = metin.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", metin).strip()


def cumleler():
    """(sinif_indeksi, cumle) ciftleri -- sozlugun sirasina birebir sadik."""
    for i, (_, obekler, _) in enumerate(sozluk.girdiler()):
        for obek in obekler:
            for kalip in sozluk.KALIPLAR:
                yield i, canonlastir(kalip.format(obek))


def oturum_ac(yol):
    """Metin modelini acar. DML varsa onu dener, olmazsa CPU."""
    import onnxruntime as ort

    secenek = ort.SessionOptions()
    secenek.log_severity_level = 3
    for saglayici in ("DmlExecutionProvider", "CPUExecutionProvider"):
        if saglayici not in ort.get_available_providers():
            continue
        try:
            oturum = ort.InferenceSession(str(yol), secenek, providers=[saglayici])
            print(f"  saglayici: {oturum.get_providers()[0]}")
            return oturum
        except Exception as hata:
            print(f"  {saglayici} acilamadi ({hata}); siradakine geciliyor")
    raise RuntimeError("Metin modeli hicbir saglayiciyla acilamadi.")


def uret(model):
    metin_yolu = acik_sozluk.model_yolu(model, 2)
    tokenizer_yolu = ortak.MODELLER / acik_sozluk.TOKENIZER
    eksik = [str(y) for y in (metin_yolu, tokenizer_yolu) if not Path(y).exists()]
    if eksik:
        raise RuntimeError(
            "Metin kulesi eksik:\n" + "\n".join(eksik) + "\n\n"
            "Indirmek icin:\n"
            "    .venv\\Scripts\\python.exe modelleri_indir.py --acik --metin"
        )

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_yolu))
    # tokenizer.json zaten 64'e sag dolgu yapiyor ve <eos> ekliyor; yine de
    # dosya degisirse diye acikca sabitliyoruz.
    tokenizer.enable_padding(length=UZUNLUK, pad_id=0, pad_token="<pad>")
    tokenizer.enable_truncation(max_length=UZUNLUK)

    ciftler = list(cumleler())
    sinif_sayisi = len(sozluk.adlar())
    print(f"{sinif_sayisi} sinif, {len(ciftler)} cumle ({len(sozluk.KALIPLAR)} kalip)")

    oturum = oturum_ac(metin_yolu)
    giris = oturum.get_inputs()[0].name

    toplam = None
    baslangic = time.time()
    for bas in range(0, len(ciftler), TOPLU):
        dilim = ciftler[bas:bas + TOPLU]
        kodlar = tokenizer.encode_batch([c for _, c in dilim])
        girdi = np.array([k.ids for k in kodlar], dtype=np.int64)

        cikti = oturum.run(None, {giris: girdi})
        gomu = np.asarray(cikti[1], dtype=np.float32)          # pooler_output
        gomu /= np.maximum(1e-6, np.linalg.norm(gomu, axis=1, keepdims=True))

        if toplam is None:
            toplam = np.zeros((sinif_sayisi, gomu.shape[1]), dtype=np.float32)
        for (indeks, _), satir in zip(dilim, gomu):
            toplam[indeks] += satir                            # kaliplar ortalanir

        bitti = min(bas + TOPLU, len(ciftler))
        print(f"\r  {bitti}/{len(ciftler)}", end="", flush=True)

    # Ortalama alindiktan sonra tekrar birim boya getirilir; kosinus benzerligi
    # boylece tek bir ic carpima iner.
    toplam /= np.maximum(1e-6, np.linalg.norm(toplam, axis=1, keepdims=True))
    print(f"\r  {len(ciftler)}/{len(ciftler)}  ({time.time() - baslangic:.0f} sn)")

    hedef = acik_sozluk.gomu_yolu(model)
    np.savez_compressed(
        hedef,
        gomu=toplam,
        adlar=np.array(sozluk.adlar(), dtype=object).astype("U"),
        negatif=np.array(sozluk.negatif_maskesi(), dtype=bool),
        ingilizce=np.array([o[0] for _, o, _ in sozluk.girdiler()],
                           dtype=object).astype("U"),
        imza=sozluk.imza(),
    )
    print(f"  -> {hedef}  ({hedef.stat().st_size / 1e6:.1f} MB, "
          f"{toplam.shape[0]} sinif x {toplam.shape[1]} boyut)\n")


def main():
    a = argparse.ArgumentParser(description="Sozluk metin gomulerini uretir.")
    a.add_argument("--model", choices=tuple(acik_sozluk.MODELLER), default="base")
    a.add_argument("--hepsi", action="store_true", help="butun modeller icin uret")
    secenek = a.parse_args()

    modeller = tuple(acik_sozluk.MODELLER) if secenek.hepsi else (secenek.model,)
    for model in modeller:
        print(f"\n=== {model}")
        uret(model)

    print("Simdi olcum:  .venv\\Scripts\\python.exe olcum.py --acik")


if __name__ == "__main__":
    ortak.guvenli_calistir(main, "Gomu Uret - Hata")
