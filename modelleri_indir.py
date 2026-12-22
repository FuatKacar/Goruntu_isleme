"""Gerekli model dosyalarini models/ klasorune indirir.

Modeller depoya konmuyor. Eksik olanlari indirmek icin:

    .venv\\Scripts\\python.exe modelleri_indir.py              # temel (~70 MB)
    .venv\\Scripts\\python.exe modelleri_indir.py --acik       # + SigLIP (~220 MB)
    .venv\\Scripts\\python.exe modelleri_indir.py --acik --model so400m
    .venv\\Scripts\\python.exe modelleri_indir.py --metin      # gomu uretmek icin

Zaten inmis dosyalar atlanir; --hepsi ile hepsi yeniden indirilir.

Gruplar
-------
temel   MediaPipe modelleri: el noktalari, EfficientDet, EfficientNet.
acik    SigLIP2 goruntu kodlayicisi + tokenizer. Acik sozluklu tanima icin
        calisma aninda gereken tek sey.
metin   SigLIP2 metin kulesi. Yalniz gomu_uret.py kullanir, yani sozluk.py'yi
        degistirdiginde. Buyuk dosyalar, o yuzden ayri bir bayrak arkasinda.
"""

import argparse
import urllib.request
from pathlib import Path

MP = "https://storage.googleapis.com/mediapipe-models"
HF = "https://huggingface.co"

SIGLIP = {
    "base": "onnx-community/siglip2-base-patch16-224-ONNX",
    "so400m": "onnx-community/siglip2-so400m-patch14-384-ONNX",
}

MODELLER = [
    # (grup, model, dosya adi, adres, aciklama)
    ("temel", None, "hand_landmarker.task",
     f"{MP}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
     "el noktalari (21 landmark)"),
    ("temel", None, "efficientdet_lite0.tflite",
     f"{MP}/object_detector/efficientdet_lite0/float32/1/efficientdet_lite0.tflite",
     "nesne algilama - hizli"),
    ("temel", None, "efficientdet_lite2.tflite",
     f"{MP}/object_detector/efficientdet_lite2/float32/1/efficientdet_lite2.tflite",
     "nesne algilama - isabetli"),
    ("temel", None, "efficientnet_lite2.tflite",
     f"{MP}/image_classifier/efficientnet_lite2/float32/1/efficientnet_lite2.tflite",
     "goruntu siniflandirma (1000 sinif)"),

    ("acik", None, "siglip2_tokenizer.json",
     f"{HF}/{SIGLIP['base']}/resolve/main/tokenizer.json",
     "SigLIP tokenizer (gomu uretimi icin)"),
    ("acik", "base", "siglip2_base_vision_fp16.onnx",
     f"{HF}/{SIGLIP['base']}/resolve/main/onnx/vision_model_fp16.onnx",
     "SigLIP2 base goruntu kodlayici, 224px (~17 ms)"),
    ("acik", "so400m", "siglip2_so400m_vision_fp16.onnx",
     f"{HF}/{SIGLIP['so400m']}/resolve/main/onnx/vision_model_fp16.onnx",
     "SigLIP2 so400m goruntu kodlayici, 384px (~78 ms)"),

    ("metin", "base", "siglip2_base_text_fp16.onnx",
     f"{HF}/{SIGLIP['base']}/resolve/main/onnx/text_model_fp16.onnx",
     "SigLIP2 base metin kulesi (~565 MB)"),
    ("metin", "so400m", "siglip2_so400m_text_fp16.onnx",
     f"{HF}/{SIGLIP['so400m']}/resolve/main/onnx/text_model_fp16.onnx",
     "SigLIP2 so400m metin kulesi (~1,4 GB)"),
]

HEDEF = Path(__file__).parent / "models"


def indir(adres, hedef):
    def ilerleme(blok, blok_boyu, toplam):
        if toplam <= 0:
            print(f"\r    {blok * blok_boyu / 1e6:6.0f} MB", end="", flush=True)
            return
        yuzde = min(100, blok * blok_boyu * 100 // toplam)
        print(f"\r    %{yuzde:3d}  ({toplam / 1e6:.0f} MB)", end="", flush=True)

    gecici = hedef.with_suffix(hedef.suffix + ".indiriliyor")
    try:
        urllib.request.urlretrieve(adres, gecici, ilerleme)
        gecici.replace(hedef)
        print("\r    tamam                ", flush=True)
    finally:
        # Yarim kalan dosya bir dahaki sefere "inmis" sayilmasin.
        if gecici.exists():
            gecici.unlink()


def secenekler():
    a = argparse.ArgumentParser(description="Model dosyalarini indirir.")
    a.add_argument("--acik", action="store_true",
                   help="SigLIP goruntu kodlayicisini da indir")
    a.add_argument("--metin", action="store_true",
                   help="SigLIP metin kulesini de indir (gomu uretimi icin)")
    a.add_argument("--model", choices=tuple(SIGLIP), default="base",
                   help="hangi SigLIP boyu (varsayilan base)")
    a.add_argument("--hepsi", action="store_true", help="inmis dosyalari da yenile")
    return a.parse_args()


def main():
    secenek = secenekler()
    HEDEF.mkdir(exist_ok=True)

    istenen = {"temel"}
    if secenek.acik or secenek.metin:
        istenen.add("acik")            # metin kulesi tek basina ise yaramaz
    if secenek.metin:
        istenen.add("metin")

    hata_var = False
    for grup, model, ad, adres, aciklama in MODELLER:
        if grup not in istenen:
            continue
        if model is not None and model != secenek.model:
            continue

        yol = HEDEF / ad
        if yol.exists() and not secenek.hepsi:
            print(f"[var]   {ad}  ({aciklama})")
            continue
        print(f"[indir] {ad}  ({aciklama})")
        try:
            indir(adres, yol)
        except Exception as hata:
            hata_var = True
            print(f"\r    HATA: {hata}")
            print(f"    Adresi tarayiciya yapistirip elle indirebilirsin:\n    {adres}")

    print(f"\nModeller: {HEDEF}")
    if "metin" in istenen and not hata_var:
        print("Simdi gomuleri uret:\n"
              f"    .venv\\Scripts\\python.exe gomu_uret.py --model {secenek.model}")


if __name__ == "__main__":
    main()
