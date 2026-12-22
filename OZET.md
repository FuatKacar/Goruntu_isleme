# Görüntü İşleme Projesi — Tanıtım

## Kısaca ne yaptım

Bir webcam görüntüsü üzerinde **el algılama** temelli, tamamen yerelde (bulut yok,
internet yok, API yok) çalışan üç uygulama geliştirdim. Üçü de Python ile yazıldı
ve ortak bir altyapıyı (`ortak.py`) paylaşıyor.

| # | Uygulama | Ne yapıyor |
|---|---|---|
| 1 | **El Algılama** (`hand_detect.py`) | Kameradaki eli bulur, kutu içine alır, elin 21 eklem noktasını çizer. Boru hattının en yalın hâli. |
| 2 | **El ile Fare** (`hand_mouse.py`) | Parmak jestleriyle Windows faresini sürer: 1 parmak imleç, başparmak değdirme sol tık/sürükleme, 2 parmak kaydırma, 3 parmak sağ tık. |
| 3 | **Elde Ne Var?** (`hand_object.py`) | **Asıl proje.** Elde tutulan nesneyi bulur, kutusunu çizer, Türkçe adını ekrana yazar ve sesli söyler. |

## Kullandığım teknolojiler

**Dil ve ortam:** Python 3.14 (sanal ortam), Windows 11, NVIDIA RTX 4060 Laptop.

| Katman | Teknoloji | Neden |
|---|---|---|
| Görüntü alma / çizim | **OpenCV 5.0** | Kamera akışı, kırpma/ölçekleme, çizim. Kamera arka ucu Media Foundation (MSMF) — DirectShow bu makinede 20 FPS'te takılıyordu, MSMF 30 FPS veriyor. |
| El algılama | **MediaPipe Tasks — HandLandmarker** | Kare başına ~12 ms'de 21 noktalı el iskeleti; jestler 2B piksel yerine **3B world landmark** ile çözümleniyor. |
| Nesne konumu | **EfficientDet-Lite0 (TFLite)** | "Nerede?" sorusunu yanıtlar — aday kutular önerir, isim koymaz. |
| Nesne adı (açık sözlük) | **SigLIP2 (ONNX, zero-shot)** | "Ne?" sorusunu yanıtlar. Görüntü ve metni aynı uzaya gömdüğü için sözlük artık bir Python listesi; yeni nesne eklemek bir satır yazmak demek, model eğitimi yok. |
| Nesne adı (eski yol) | **EfficientNet-Lite2 (TFLite)** | 1000 ImageNet sınıfı; SigLIP dosyaları yoksa uygulama sessizce buna düşer. |
| GPU hızlandırma | **ONNX Runtime + DirectML** | CUDA değil: `onnxruntime-gpu`'nun istediği CUDA 13 + cuDNN 9 Windows tekerlekleri PyPI'da yok. DirectML aynı GPU'yu bağımlılıksız sürüyor — SigLIP so400m **CPU 2175 ms → GPU 78 ms**. |
| Türkçe yazı | **Pillow (PIL)** | OpenCV'nin Hershey fontları ASCII; `ş ğ ı ç ö ü` basamıyor. PIL ile gerçek font, önbellekli parçalar, alfa harmanlama. |
| Ses | **Windows SAPI (PowerShell)** | Ek paket yok. Her seferinde süreç açmak ~500 ms sürdüğü için tek süreç açık tutulup metinler base64 ile stdin'den gönderiliyor. |
| Sayısal işlem | **NumPy 2.5** | Gömü karşılaştırması tek matris çarpımına iniyor. |
| Eşzamanlılık | `threading` | Kamera okuma ve tanıma ayrı iş parçacıklarında; görüntü 30 FPS akarken tanıma ~13 Hz çalışıyor. |

## Adım 3'ün boru hattı

```
kamera → ayna çevirme → HandLandmarker (her kare, ~12 ms)
                            ↓ el kutusu, kavrama noktası, kıvrık parmak sayısı
                     odak bölgesi (kare kırpım, 2,8 × el boyu → 320×320)
                            ↓
              EfficientDet-Lite0  →  NEREDE?   (aday kutular, ~45 ms)
                            ↓ en iyi adaylar + el çevresi kırpımı
              SigLIP2 (açık sözlük) →  NE?     (~17 ms base / ~78 ms so400m)
                            ↓ negatif sınıflar → "elde bir şey yok" da diyebilir
                 kararlılık penceresi (~0,7 sn) → çizim + ses
```

## Öne çıkan tasarım kararları

- **İş bölümü: dedektör isim koymaz.** İlk sürümde etiketi de EfficientDet
  veriyordu ve elde ne varsa "diş fırçası" ya da "cep telefonu" çıkıyordu —
  karenin çoğunu el kapladığında dedektörün sınıflandırma başlığı COCO'nun
  "elle tutulan şey" sınıflarına kayıyor. Artık dedektör sadece **nerede**
  olduğunu söyler, ismi ayrı bir model koyar.
- **Odak kırpımı.** Dedektöre tam kare vermek yetersizdi (telefon %23 → kaçırılır);
  el boyunun 2,8 katı büyüklüğünde **kare** bir kırpım, sabit 320×320'ye
  ölçeklenerek veriliyor (%77–79). Kare olması şart — dikdörtgen girdi model
  içinde bozuluyor ve sonuç girdi boyuna göre zıplıyordu.
- **Kapalı sözlükten açık sözlüğe.** EfficientNet'in 1000 sınıfı sabitti;
  "kalem", "şarj kablosu", "kart" gibi nesneler eşik ayarıyla düzelecek şey
  değil, sözlükte karşılığı olmadığı için **yapısal olarak** tanınamıyordu.
  SigLIP2 ile sözlük 176 satırlık bir listeye dönüştü.
- **Negatif sınıflar.** Softmax her zaman bir kazanan seçer, yani boş ele bile
  isim verir. Listeye `boş el`, `parmak`, `kol`, `arka plan`, `kumaş`, `masa`
  eklendi; bunlar kazanınca sonuç **sessizlik** oluyor — karar artık eşikten
  değil modelin kendisinden geliyor.
- **Emin olmama hâli.** Güven eşiğin altında ama tamamen zayıf değilse etiket
  gri "belki: …" olarak yazılır ve **seslendirilmez**.
- **Kararlılık.** Son ~1,2 saniyenin ilk-5 olasılıkları toplanıp en büyüğü
  seçiliyor (argmax oylaması değil); tek karelik parlamalar eleniyor, isim
  titremiyor. Kutu EMA ile akıcı kayıyor.

## Ölçüm ve ayar — tahminle değil sayıyla

Kendi kameramla `ornekler/` altında 184 karelik etiketli bir küme topladım
(`ornek_topla.py`), isabeti `olcum.py` ile ölçtüm ve eşikleri `ayar_tara.py` ile
ızgara tarayarak seçtim. Ölçüm üç grubu **ayrı** raporluyor — çünkü soru "isabet
yüzde kaç" değil, "hangi türden hata yapıyoruz":

| Grup | Eski (EfficientNet) | SigLIP2-base | SigLIP2-so400m |
|---|---|---|---|
| sözlükte var (isabet hatası) | %15 | %48 | **%66** |
| sözlükte yok (kapsam hatası) | %0 | %37 | **%47** |
| sessizlik (yanlış pozitif) | %92 | **%100** | %95 |
| **toplam** | **%32** | %58 | **%65** |
| **sesli söylenen yanlış isim** | **19** | **5** | **5** |

Pratikte en önemli satır sonuncusu: yanlış isim sayısı 19'dan 5'e indi, kalan
hataların çoğu artık yanlış isim değil **sessizlik**.

`ayar_tara.py` ağır işi (dedektör kutuları + SigLIP dağılımları) bir kez yapıp
önbelleğe aldığı için 135 eşik kombinasyonunu 1 saniyenin altında deniyor; ayrıca
önbellekten karar veren yeniden-oynatmanın canlı boru hattıyla birebir aynı
sonucu verdiği her çalıştırmada doğrulanıyor.

## Denenip ölçümle elenenler

Projenin öğretici kısmı, işe yaramadığı **kanıtlanan** şeyler:

- **Ten rengi maskesiyle "el dolu mu" kontrolü** — boş eli dolu elden ayırmadı,
  üstüne doğru tespitleri engelledi.
- **El piksellerini maskelemek** — ters etki yaptı: ince bir nesne yumrukla
  tutulduğunda nesnenin kendisi elin dışbükey zarfının içinde kalıyor, maske tam
  da görmek istediğimiz şeyi siliyordu (kalem %88 → sessizlik).
- **Görüntü ön işleme (CLAHE, gama, otomatik parlatma)** — hiçbiri kazandırmadı;
  işe yarayan tek şey algılama eşiğini 0,5'ten 0,2'ye indirmekti.
- **Test-time augmentation, EfficientDet-Lite2, iki sınıflandırıcıyı birlikte
  çalıştırmak** — kazanç gürültü düzeyinde, maliyet gerçek.

En çarpıcı bulgu ise şu: aynı nesne, aynı kod, tek değişken **çekim koşulu**
olduğunda telefonun isabeti %20'den %85'e çıktı. Modeldeki bütün çalışma o
nesnede %5 kazandırmıştı. Kamerayı düzgün tutmak, model iyileştirmesinden daha
çok fark ediyor.
