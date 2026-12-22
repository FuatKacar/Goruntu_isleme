"""Adim 1: Kameradan el algilama ve dikdortgen icine alma.

MediaPipe HandLandmarker (Tasks API) ile her karede eli bulur, 21 landmark'in
sinir kutusunu hesaplayip ekrana cizer.

Cikis: q veya ESC
"""

import time

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

import ortak

MODEL_PATH = ortak.EL_MODELI

PENCERE = "El Algilama - Adim 1 (cikis: q)"
KAMERA_INDEX = 0
MAKS_EL = 2
KUTU_PAYI = 0.10  # kutuyu el etrafinda %10 genislet

RENK_KUTU = (0, 255, 0)
RENK_YAZI = (0, 255, 0)
RENK_NOKTA = (0, 140, 255)


def landmarklardan_kutu(landmarklar, genislik, yukseklik, pay=KUTU_PAYI):
    """Normalize landmark listesinden piksel cinsinden (x1, y1, x2, y2) kutu uretir."""
    xs = [lm.x for lm in landmarklar]
    ys = [lm.y for lm in landmarklar]

    x1, x2 = min(xs) * genislik, max(xs) * genislik
    y1, y2 = min(ys) * yukseklik, max(ys) * yukseklik

    # Pay ekle
    dx = (x2 - x1) * pay
    dy = (y2 - y1) * pay
    x1, x2 = x1 - dx, x2 + dx
    y1, y2 = y1 - dy, y2 + dy

    # Kare disina tasmayi engelle
    x1 = max(0, int(x1))
    y1 = max(0, int(y1))
    x2 = min(genislik - 1, int(x2))
    y2 = min(yukseklik - 1, int(y2))
    return x1, y1, x2, y2


def main():
    ortak.modelleri_dogrula(MODEL_PATH)

    ortak.acilis_ekrani(PENCERE)

    secenekler = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=MAKS_EL,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # Media Foundation, DirectShow'a gore bu kamerada 30 FPS veriyor (DSHOW 20'de kaliyordu)
    kamera = cv2.VideoCapture(KAMERA_INDEX, cv2.CAP_MSMF)
    if not kamera.isOpened():
        raise RuntimeError(
            f"Kamera acilamadi (index={KAMERA_INDEX}).\n\n"
            "Baska bir uygulama (Zoom, Teams, Kamera) kamerayi kullaniyor olabilir "
            "ya da Windows gizlilik ayarlarindan kamera erisimi kapali olabilir."
        )

    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    onceki_zaman = time.time()
    fps = 0.0

    with vision.HandLandmarker.create_from_options(secenekler) as algilayici:
        while True:
            ok, kare = kamera.read()
            if not ok:
                print("Kare okunamadi, cikiliyor.")
                break

            kare = cv2.flip(kare, 1)  # ayna gorunumu
            yukseklik, genislik = kare.shape[:2]

            rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            zaman_damgasi_ms = int(time.time() * 1000)
            sonuc = algilayici.detect_for_video(mp_image, zaman_damgasi_ms)

            for i, landmarklar in enumerate(sonuc.hand_landmarks):
                x1, y1, x2, y2 = landmarklardan_kutu(landmarklar, genislik, yukseklik)
                cv2.rectangle(kare, (x1, y1), (x2, y2), RENK_KUTU, 2)

                etiket = "El"
                if i < len(sonuc.handedness) and sonuc.handedness[i]:
                    kategori = sonuc.handedness[i][0]
                    taraf = "Sag" if kategori.category_name == "Right" else "Sol"
                    etiket = f"{taraf} el {kategori.score:.2f}"

                cv2.putText(
                    kare, etiket, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, RENK_YAZI, 2,
                )

                for lm in landmarklar:
                    cv2.circle(
                        kare, (int(lm.x * genislik), int(lm.y * yukseklik)),
                        3, RENK_NOKTA, -1,
                    )

            simdi = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-6, simdi - onceki_zaman))
            onceki_zaman = simdi
            cv2.putText(
                kare, f"FPS: {fps:.1f}  El: {len(sonuc.hand_landmarks)}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )

            cv2.imshow(PENCERE, kare)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ortak.guvenli_calistir(main, "El Algilama - Hata")
