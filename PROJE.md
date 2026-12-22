# Görüntü İşleme Projesi — Genel Bakış

Webcam görüntüsü üzerinde el algılama temelli üç uygulama. Hepsi Python +
OpenCV + MediaPipe Tasks API ile, ek servis/bulut kullanmadan, tamamen yerelde
çalışır.

| Uygulama | Dosya | Ne yapar |
|---|---|---|
| Adım 1 — El Algılama | [hand_detect.py](hand_detect.py) | Eli bulur, kutu içine alır, 21 noktayı çizer |
| Adım 2 — El ile Fare | [hand_mouse.py](hand_mouse.py) | Parmak jestleriyle Windows faresini sürer |
| Adım 3 — Elde Ne Var? | [hand_object.py](hand_object.py) | **Elde tutulan nesneyi işaretler, adını yazar ve söyler** |

---

## Hızlı başlangıç

```powershell
# ilk kurulum
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe modelleri_indir.py --acik --metin   # SigLIP dahil
.venv\Scripts\python.exe gomu_uret.py                        # sözlük gömüleri

# çalıştırma
.venv\Scripts\python.exe hand_object.py            # Adım 3 (açık sözlük)
.venv\Scripts\python.exe hand_object.py --acik so400m         # en isabetli
.venv\Scripts\python.exe hand_object.py --acik yok            # eski boru hattı
.venv\Scripts\python.exe hand_detect.py            # Adım 1
.venv\Scripts\python.exe hand_mouse.py             # Adım 2
```

SigLIP dosyaları inmemişse uygulama sessizce eski boru hattına düşer; yalnız
`modelleri_indir.py` (bayraksız) çalıştırmak da geçerli bir kurulumdur.

Kısayollar (`El Algilama.lnk`, `El Fare.lnk`, `Elde Ne Var.lnk`) `pythonw.exe`
ile açar; konsol penceresi görünmez, hata olursa `hata.log` yazılır ve ekranda
uyarı kutusu çıkar.

---

## Dosya düzeni

```
hand_detect.py      Adım 1  — en yalın örnek, öğrenmeye buradan başla
hand_mouse.py       Adım 2  — jest → fare; One Euro süzgeci, tık/sürükleme ayrımı
hand_object.py      Adım 3  — elde tutulan nesnenin tanınması
ortak.py            paylaşılan altyapı: yollar, kamera, hata, Türkçe yazı çizimi
etiketler.py        model çıktılarının Türkçe karşılıkları (COCO 80 + ImageNet 225)
sozluk.py           açık sözlük: SigLIP'in arayacağı 176 nesne + negatif sınıflar
acik_sozluk.py      SigLIP2 ile açık sözlüklü sınıflandırma (çalışma anı)
gomu_uret.py        sözlüğün metin gömülerini bir kez hesaplar
seslendirme.py      Windows SAPI ile sesli anlatım (ek paket gerekmez)
ornek_topla.py      kendi kameranla etiketli örnek biriktirir (ayar için)
olcum.py            ornekler/ üzerinde isabet ölçer (kapsam/isabet ayrı)
ayar_tara.py        eşik ızgarasını tarar, en iyi kombinasyonu önerir
modelleri_indir.py  models/ klasörünü doldurur
models/             .task, .tflite, .onnx (~70 MB, SigLIP ile ~1 GB; depoya konmaz)
assets/             kısayol ikonları
```

`ortak.py` üç uygulamanın da kullandığı parçaları tutar:

- **`KameraOkuyucu`** — kareleri ayrı iş parçacığında okur, hep en yenisini
  verir. Seri okumada tur süresi kamera beklemesi + algılama olarak toplanıyor
  ve 20 FPS'e düşüyordu; okuma arka plana alınınca algılama beklemeyle örtüşüyor
  ve 30 FPS'e çıkıyor.
- **`YaziCizer`** — OpenCV'nin Hershey fontları ASCII olduğu için `ş, ğ, ı, ç,
  ö, ü` basamıyor. Bu sınıf PIL ile gerçek bir Windows fontunu kullanır,
  ürettiği yazı parçalarını önbelleğe alıp kareye alfa harmanlamayla yapıştırır.
- **`guvenli_calistir`** — `pythonw.exe` altında konsol olmadığından hatayı
  `hata.log`'a yazıp MessageBox ile gösterir.
- Kamera arka ucu **Media Foundation** (`CAP_MSMF`): bu kamerada DirectShow
  20 FPS'te takılıyordu, MSMF aynı ayarlarla 30 FPS veriyor.

---

## Adım 3 — Elde Ne Var? (asıl uygulama)

### Boru hattı

```
kamera → ayna çevirme → HandLandmarker (her kare, ana iş parçacığı, ~12 ms)
                              ↓ el kutusu, kavrama noktası, kıvrık parmak sayısı
                        odak bölgesi (kare kırpım, 2,8 × el boyu → 320×320)
                              ↓
                  EfficientDet-Lite0  →  NEREDE?  (aday kutular, ~45 ms)
                              ↓ en iyi 1-2 aday  +  el çevresi kırpımı
                  SigLIP2 (açık sözlük) →  NE?    (~17 ms base / ~78 ms so400m)
                              ↓ negatif sınıflar → "elde bir şey yok" da diyebilir
                     kararlılık penceresi (~0,7 sn) → çizim + ses
```

`--acik yok` ile eski yol kullanılabilir: isim koyma işi EfficientNet-Lite2'ye
(1000 ImageNet sınıfı, ~32 ms) döner.

Dedektör hiç kutu önermezse elin çevresinden bir kırpım sınıflandırılır (en zayıf
yol, eşiği yüksek tutulur). Tanıma ayrı bir iş parçacığında döner: görüntü
kameranın hızında akarken tanıma ~78 ms/kare (≈13 Hz) çalışır. İki el varken
eller **sırayla** işlenir, çünkü dedektör çağrısı girdi boyundan bağımsız olarak
~45 ms sürüyor; ikisini aynı turda işlemek hızı yarıya düşürürdü.

### Açık sözlüğe geçiş (SigLIP2)

EfficientNet'in 1000 sınıfı **sabit**. "Kalem" diye bir sınıf yok, "şarj
kablosu" yok, "kart" yok. Bu nesneler eşik ayarıyla düzelecek bir şey değildi —
sözlükte karşılıkları yoktu, yani yapısal olarak tanınamıyorlardı. Eski
"Bilinen sınırlar" bölümündeki *"doğru çözüm bu nesneler için özel model
eğitmek olurdu"* maddesinin ucuz cevabı açık sözlüklü bir model.

SigLIP2 zero-shot çalışır: görüntüleri ve metinleri aynı uzaya gömer, yani
sözlük artık [sozluk.py](sozluk.py)'deki listedir. Yeni bir nesne eklemek bir
satır yazıp `gomu_uret.py` çalıştırmaktan ibaret; model eğitimi yok.

#### Çekim koşulları, modelden daha çok fark ediyor

`telefon` iki kez çekildi: önce laptop ekranı arkaya yatıkken (kamera tavana
bakıyor, el pencerenin önünde silüet, çerçeveden taşıyor), sonra ekran dik ve
ışık önden. **Aynı nesne, aynı kişi, aynı kod — tek değişken çekim:**

| telefon | eski çekim | yeni çekim |
|---|---|---|
| DOĞRU | 4/20 (%20) | **17/20 (%85)** |
| el bulunamadı | **13/20** | **0/20** |
| güven | — | %85–98 |

Model tarafındaki bütün çalışma (açık sözlük, eşik taraması, sözlük düzeltmeleri)
bu nesnede %15 → %20 kazandırdı; kamerayı düzgün tutmak %20 → %85 kazandırdı.
Hangi işin ne kadar getirdiğini bilmeden bakınca "model iyi değil" demek çok
kolay — oysa el bulunamayan karede boru hattı hiç çalışmıyor bile.

Nesne başına isabet (so400m, düzgün çekilenler üstte):

| Nesne | isabet | el yok | not |
|---|---|---|---|
| boş el | %100 | 0 | |
| kart | %95 | 0 | eskiden 20/20 "cep telefonu" |
| boş yumruk | %90 | 0 | |
| telefon (yeni) | %85 | 0 | |
| bardak | %50 | 0 | 8 kare sessiz |
| kalem | %25 | 7 | kötü çekim |
| kulaklık | %20 | 3 | kötü çekim |
| şarj kablosu | %15 | 6 | kötü çekim |

#### Ölçüm: 184 kare, kendi kameramla

`ornekler/` kümesi (8 nesne + 2 boş el durumu, ~20 kare/nesne):

| Grup | eski (EfficientNet) | SigLIP2-base | SigLIP2-so400m |
|---|---|---|---|
| sözlükte var | %15 | %48 | **%66** |
| sözlükte yok | **%0** | %37 | **%47** |
| sessizlik (boş el) | %92 | **%100** | %95 |
| **toplam** | **%32** | %58 | **%65** |
| yanlış isim sayısı | 19 | **5** | **5** |
| süre (ortanca) | 60 ms | **63 ms** | 113 ms |

Pratikte en önemli satır sonuncudan bir önceki: **sesli söylenen yanlış isim
sayısı 19'dan 5'e indi.** Kalan hataların çoğu artık yanlış isim değil
sessizlik, yani uygulama emin olmadığında susuyor.

`kart` tek başına örnek: eskiden 20 karenin **hepsinde** "cep telefonu" çıkıyordu
(dedektör ve sınıflandırıcı uzlaşarak, %74'e varan güvenle). Şimdi 18'inde
"kart", %98'e varan güvenle. Sözlükte olmayan bir nesne için kapalı sözlüğün
yapabileceği en iyi şey, en yakın yanlış cevabı emin bir şekilde söylemekti.

Küçük kümedeki ilk ölçüm (iki bağımsız kalem karesi, elde tutulan tükenmez
kalem):

| Kurulum | kalem_1 | kalem_2 | süre |
|---|---|---|---|
| eski (EfficientNet) | **sessiz** | **sessiz** | 103–106 ms |
| SigLIP2-base 224 | keçeli kalem %69 | kalem %89 | **76–95 ms** |
| SigLIP2-so400m 384 | kalem %82 | kalem %97 | 154–186 ms |

base boyu, eski kurulumdan hem **daha isabetli hem daha hızlı** — çünkü SigLIP
açıkken EfficientNet hiç çalıştırılmıyor (aşağıya bakınız).

#### Metin tarafı çevrimdışı

SigLIP'in metin kulesi büyük (so400m için ~1,4 GB) ama çıktısı sabit: aynı
cümle her zaman aynı gömüyü verir. `gomu_uret.py` bunları bir kez hesaplayıp
`models/gomu_*.npz`'ye yazar (176 sınıf × 1152 boyut = 0,8 MB, 5 saniye).
Çalışma anında ne tokenizer ne metin modeli gerekir; sözlük karşılaştırması tek
bir matris çarpımına iner. Böylece paket maliyeti `onnxruntime-directml` + bir
`.onnx` dosyasından ibaret kalıyor — torch yok.

Her isim öbeği dört kalıba yerleştirilip gömüler ortalanır (*prompt ensemble*),
çünkü tek kalıbın şansına kalmak istemiyoruz. Metinler SigLIP'in eğitimindeki
gibi küçük harfe indirilip noktalamadan arındırılır; bu temizlik yapılmazsa
gömüler eğitimdekiyle aynı uzaya düşmüyor.

#### Negatif sınıflar: modelin "hiçbir şey" diyebilmesi

Softmax listedeki en iyi adayı seçer — yani boş ele de mutlaka bir isim verir.
Çözüm, boş elin gerçekten benzediği şeyleri listeye koymak: `bos el`, `parmak`,
`kol`, `arka plan`, `kumas`, `masa`. Bunlar kazanırsa sonuç sessizliktir.

Bu, EfficientNet'in yapamadığı bir şey: o her zaman bir isim üretmek zorundaydı
ve sessizliğe ancak biz eşikle karar verebiliyorduk. Şimdi cevap modelin
kendisinden geliyor. `etiketler.ELDE_OLMAZ` listesinin açık sözlükteki karşılığı
budur.

#### DirectML, CUDA değil

`onnxruntime-gpu`'nun CUDA sağlayıcısı CUDA 13 + cuDNN 9 DLL'leri istiyor ve bu
kütüphanelerin **Windows tekerlekleri PyPI'da yok** — `nvidia-cublas-cu13` gibi
paketler yalnızca `0.0.0a0` yer tutucu olarak duruyor, NVIDIA'nın kendi indeksi
de Windows sürümü sunmuyor. DirectML aynı GPU'yu hiçbir CUDA bağımlılığı
olmadan sürüyor:

| | CPU | DirectML (RTX 4060 Laptop) |
|---|---|---|
| SigLIP2-so400m 384 | 2175 ms | **78 ms** |
| SigLIP2-base 224 | — | **17 ms** |

Toplu çağrı DirectML'de işe yaramıyor: 3'lü batch görüntü başına 125 ms, tek tek
78 ms. Bu yüzden adaylar sırayla ve erken çıkışla işleniyor — mevcut tasarım
zaten böyleydi.

#### El çevresi kırpımı artık tam yetkili aday

Eski kodda el çevresi kırpımı yalnızca **dedektör hiçbir kutu önermediğinde**
denenen son çareydi. Ölçüm bunun açık sözlükte yanlış olduğunu gösterdi:
COCO'da karşılığı olmayan bir nesne için dedektör *yanlış yerde* bir kutu
öneriyor (kalem için `toothbrush`, `scissors`), o kutuya bakan SigLIP doğal
olarak saçmalıyor — ama elin kendi çevresine bakınca "kalem %88" diyor.

Yani kötü bir aday varken el çevresini hiç denememek, tam da sözlükte olmayan
nesneleri — kazanmak istediğimiz durumu — kaybettiriyordu. Artık her ikisi de
değerlendirilip ağırlığı yüksek olan seçiliyor. Yanlış pozitif riski eskisi
kadar büyük değil, çünkü SigLIP boş ele "boş el" diyebiliyor.

Karşılaştırmada uzlaşma güvenden önce gelir: iki bağımsız modelin aynı ada
varması, tek bir modelin biraz daha yüksek skorundan güçlü kanıttır.

### Neden dedektör isim koymuyor

İlk sürümde etiketi de EfficientDet veriyordu ve canlı denemede **elde ne varsa
"diş fırçası" ya da "cep telefonu"** çıkıyordu. Sebep: dedektörün sınıflandırma
başlığı, karenin çoğunu elin kapladığı bir görüntüde COCO'nun "elle tutulan şey"
sınıflarına kayıyor. Ölçümde bir kalem için `toothbrush %25`, bir kol saati için
`scissors %54`, bir fotoğraf makinesi için `toothbrush %31` verdi.

Çözüm iş bölümü: dedektör yalnızca **nerede** olduğunu önerir (eşik %15'e
indirildi, çünkü artık isim koymuyor), ismi nesnenin kendi kutusuna bakan
EfficientNet koyar. Bu, 1000 sınıf ayırt eden ve elin baskısı altında olmayan
bir modeldir.

### İki modelin uzlaştırılması

| Durum | Karar |
|---|---|
| İki model aynı Türkçe ada varıyor | kesin sonuç, daha özgül olan ad yazılır |
| Sınıflandırıcı hem kendi eşiğini (%30) hem `0,6 × dedektör güveni`ni aşıyor | sınıflandırıcının adı |
| Dedektör ≥ %55 | dedektörün adı — ImageNet'te olmayan nesnelerin (makas, çatal, diş fırçası) tek şansı |
| İkisi de zayıf | "belki: …" (gri, seslendirilmez) ya da sessizlik |

`0,6 ×` çarpanı ölçümden geldi: bir telefonu dedektör %80 ile `cell phone`
derken sınıflandırıcı %38 ile `iPod` diyordu; çarpan olmadan zayıf tahmin güçlü
tespiti eziyordu.

Uzlaşma kontrolü ücretsiz: iki sözlük de aynı Türkçe terimlerle yazıldığı için
`cell phone` ve `cellular telephone` ikisi de "cep telefonu"ya çıkar. Son
kelimeleri eşleşen adlar da uyuşmuş sayılır ("su şişesi" ~ "şişe").

Bir ayrıntı: ImageNet'te akıllı telefon sınıfı yok, model elde tutulan telefona
hep `iPod` ya da `hand-held computer` diyor; ikisi de "cep telefonu"ya
bağlandı — hem doğru cevabı verir hem dedektörle uzlaşır.

### Neden odak kırpımı (ölçümle)

Dedektöre tam kare vermek elde tutulan nesneler için yetersiz kaldı. Gerçekçi
bir webcam çerçevesinde (el, karenin ~%22'si) aynı telefon için:

| Dedektöre verilen | Sonuç |
|---|---|
| tam kare 640×480 | `cell phone` **%23** (0,35 eşiğinin altında → kaçırılır) |
| odak 2,4 × el boyu | bulunamadı (kırpım nesneyi kesiyor) |
| **odak 2,8 × el boyu** | `cell phone` **%77–79** |
| odak 3,4 × el boyu | `cell phone` %69 |

İki ek gözlem koda yön verdi:

1. **Kırpım kare olmalı.** Dikdörtgen girdi model içinde bozularak ölçekleniyor
   ve sonuç girdi boyuna göre zıplıyordu: aynı sahne 640×480 verildiğinde
   kaçırılıyor, 480×360 verildiğinde bulunuyordu. Kare kırpımda bu kararsızlık
   kayboluyor. Bu yüzden pencere çerçeve kenarına denk geldiğinde kırpılmaz,
   içeri kaydırılır.
2. **Sabit boy.** Kırpım her zaman 320×320'ye ölçeklenir (modelin kendi girdi
   boyu). Böylece sonuç kullanıcının kameraya uzaklığından bağımsız olur.

### "Elde olan" hangisi

Odaktaki her kutu için:

```
puan = 0,40 × modelin güveni
     + 0,35 × kavrama noktasına yakınlık      (kutuya uzaklık / el boyu)
     + 0,25 × el kutusuyla örtüşme
```

Bunlardan önce elenenler: `ELDE_OLMAZ` listesindeki sınıflar (kişi, sandalye,
masa, buzdolabı…), el kutusunun 9 katından büyük kutular, odağın %75'inden
büyük kutular. Eşiği (0,34) geçen ilk **üç** aday sırayla sınıflandırıcıya
götürülür — tek aday yetmiyordu: bir bardağı tutan elde dedektör hem
`cell phone %34` hem `cup %15` öneriyordu, en yüksek puanlıya bakınca yanlış
kutu sınıflandırılıyordu. İki model uzlaşır uzlaşmaz döngü durur, yani fazladan
sınıflandırma çağrısı nadiren yapılır.

### Ayar araçları (tahminle değil ölçümle)

```powershell
.venv\Scripts\python.exe ornek_topla.py --liste          # ne toplamalı, ne eksik
.venv\Scripts\python.exe ornek_topla.py kalem            # örnek biriktir
.venv\Scripts\python.exe olcum.py                        # isabet raporu
.venv\Scripts\python.exe olcum.py --ayrinti              # her aşama ne dedi
.venv\Scripts\python.exe olcum.py --kaydet oncesi.json
.venv\Scripts\python.exe olcum.py --acik so400m --karsilastir oncesi.json
.venv\Scripts\python.exe ayar_tara.py                    # eşik ızgarasını tara
```

`ornek_topla.py` BOŞLUK'a basınca arka arkaya 4 kare kaydeder
(`ornekler/<isim>_<n>.jpg`).

#### Üç grup ayrı raporlanır

Sorulan soru "isabet yüzde kaç" değil, **hangi türden hata yapıyoruz**:

| Grup | Örnek | Neyi ölçer |
|---|---|---|
| sözlükte var | telefon, bardak, makas | saf **isabet** hatası — doğru ismi bulamıyoruz |
| sözlükte yok | kalem, şarj kablosu, kart | **kapsam** hatası — ismi zaten söyleyemezdik |
| sessizlik | boş el, boş yumruk | **yanlış pozitifler** |

İkisi ayrılmadan bakıldığında tek bir yüzde çıkar ve hangi yatırımın işe
yaradığı görünmez. `olcum.py` içindeki `NESNELER` tablosu her önek için hem
kabul edilebilir adları (bardak/kupa/fincan hepsi doğru) hem grubunu tutar.

`--kaydet` / `--karsilastir` ikilisi iki ölçümün farkını kare kare gösterir:
`+2 kazanç, -0 kayıp` gibi. Bir değişikliğin net etkisini görmenin tek dürüst
yolu bu.

#### Eşik taraması

`ayar_tara.py` yarım düzine eşiği (`ACIK_ESIGI`, `ACIK_UYUSMA_ESIGI`,
`ACIK_NEGATIF_ESIGI`…) ızgara halinde tarar. Tek tek elle denemek hem yavaş hem
de birbirlerini etkilediklerini görmeyi imkânsız kılıyordu — negatif eşiğini
gevşetince "belki" eşiğini de sıkmak gerekiyor.

İşin pahalı kısmı modeller, ama bir eşik değiştiğinde görüntüler değişmiyor,
yalnız **karar** değişiyor. Bu yüzden araç önce her kare için ağır işi bir kez
yapıp önbelleğe alır (dedektör kutuları + her aday için SigLIP dağılımı), sonra
bütün kombinasyonları bu önbellek üzerinde saniyeler içinde dener. 135
kombinasyon < 1 saniye.

Önbellek üzerinden karar veren `replay()`'in canlı boru hattıyla aynı sonucu
verdiği, varsayılan eşiklerle her çalıştırmada doğrulanır. Tutmazsa araç durur —
yoksa gerçekte var olmayan bir kurulumu "en iyi" diye önerebilirdi.

### Kararlılık ve ses

- `EtiketIstikrari`: son ~1,2 saniyenin tahminleri tutulur, bir isim ancak
  pencerenin yarısında üst üste çıkarsa ekrana yazılır. Tek karelik parlamalar
  elenir, isim titremez.
- **Olasılık toplama.** Açık sözlük açıkken pencere argmax'ları oylamaz,
  her karenin ilk-5 olasılığını biriktirip toplamın en büyüğünü seçer. Oylama
  her kareden yalnız kazananı alır, ikinci-üçüncü seçeneklerin bilgisi çöpe
  gider: üç karede "kalem %30 / tornavida %28" çıkan bir sahnede oylama
  beraberlik görüp susarken, olasılıkları toplamak kalemi ortaya çıkarır.
  Negatif sınıflar da toplamaya girer, yani kararsızlık yine sessizlik üretir.
- Çizilen kutu ölçümlere üstel yaklaşımla (EMA) kayar; 12 Hz'lik tanımaya rağmen
  kutu akıcı hareket eder.
- `Anonscu`: aynı nesne tekrar tekrar söylenmez. Nesne 2,5 saniyeden uzun süre
  kaybolursa adı unutulur, geri geldiğinde yeniden söylenir.
- Ses `seslendirme.py` üzerinden Windows SAPI ile çıkar. Her seferinde yeni bir
  PowerShell açmak ~500 ms sürdüğünden **tek bir süreç açık tutulur**, metinler
  stdin'den base64'lenerek gönderilir (kod sayfası uyuşmazlığı Türkçe
  karakterleri bozmasın diye).
  Sistemde Türkçe ses paketi yoksa metin, İngilizce sesin doğru telaffuz
  edeceği biçimde yeniden yazılır: `şişe → sheesheh`. Doğal sonuç için
  *Ayarlar > Saat ve dil > Dil ve bölge > Türkçe > Konuşma paketi* kurulabilir.

### Emin olmama hâli

Sınıflandırıcının güveni eşiği geçmiyor ama tamamen de zayıf değilse (%10–18)
etiket **"belki: …"** diye gri yazılır ve **seslendirilmez**. Yanlış bir ismi
kesinmiş gibi söylemektense kullanıcıya ipucu vermek yeğlenir.

### Tuşlar

| Tuş | İşlev |
|---|---|
| `q` / `ESC` | çıkış |
| `s` | sesi aç / kapat |
| `d` | ayrıntılı görünüm: odak bölgesi, tüm kutular, ham skorlar, kıvrık parmak sayısı |
| `b` | üst bilgi çubuğunu gizle / göster |

### Komut satırı

```
--kamera N        kamera indeksi (varsayılan 0)
--genislik/--yukseklik   kare boyu (varsayılan 640×480)
--model lite0|lite2      dedektör: lite0 hızlı, lite2 ~3 kat yavaş
--acik yok|base|so400m   isimlendirici. Varsayılan: dosyalar inmişse base
--iki-sinif       açık sözlük varken EfficientNet de çalışsın (katkı vermedi)
--tta / --no-tta  yatay çevirmeyle iki kez tanıma (varsayılan kapalı)
--el N            en fazla kaç el (varsayılan 2)
--sessiz          sesi kapalı başlat
```

---

## Adım 2 — El ile Fare (özet)

Jestler uzanan parmak sayısına bakar: 1 parmak imleç, +başparmak değdirme sol
tık/sürükleme, 2 parmak kaydırma, 3 parmak sağ tık, yumruk/açık el boşta.

İki tasarım kararı önemli:

- **Tık ile sürükleme ayrımı.** Başparmak değdiği anda tuşa basmak sürükleme
  üretiyordu (el birkaç piksel kayıyor). Çözüm touchpad'lerdeki tap-vs-drag
  mantığı: değme anında imleç kilitlenir, parmak çabuk çekilirse kilit
  noktasında temiz tık, basılı tutulur ya da belirgin hareket olursa sürükleme.
- **One Euro süzgeci.** Dururken titremeyi, hızlanırken gecikmeyi birlikte
  azaltır. Parametreler tarama ile seçildi: titreme 4,5 kat azalıyor, gecikme
  yavaş harekette 41 ms, hızlıda 5 ms.

Jest çözümlemesi 2B görüntü koordinatlarıyla değil **3B world landmark**'larla
yapılır: el kameraya dönük olduğunda 2B yöntem parmakları yanlış okuyordu.

---

## Denenip vazgeçilenler

Bunları tekrar denemeye gerek yok, ölçüldü:

- **Ten rengi maskesiyle "el dolu mu" kontrolü** (YCrCb aralığı). Elde kalem
  tutan bir karede ten dışı piksel oranı %0–9 çıktı (tahta kalem "ten"
  sayılıyor), boş açık elde ise %17 (parmak aralarındaki arka plan). Yani boş
  eli dolu elden ayırmıyor, üstüne doğru tespitleri de engelliyordu. Kaldırıldı;
  yerine kıvrık parmak şartı + güven eşiği + kararlılık penceresi kullanılıyor.
- **Dedektörü tam kareyle beslemek.** Yukarıdaki tabloya bakınız.
- **EfficientDet-Lite2.** Odak kırpımında lite0'dan *daha kötü* sonuç verdi
  (telefon: lite0 %77, lite2 %10–14) ve ~3 kat yavaş. `--model lite2` ile
  denenebilir ama varsayılan lite0.
- **Dedektörün etiketini kullanmak.** Yukarıdaki "Neden dedektör isim koymuyor".
- **El piksellerini maskelemek.** Sınıflandırıcıya giden kırpımın çoğunu el
  kaplıyor ve model ten dokusuna kayıyor olabilir diye, el noktalarının dışbükey
  zarfı bulanıklaştırılıp gri ile harmanlandı. **Ters etki yaptı:**

  | Görüntü | Maskesiz | Maskeli |
  |---|---|---|
  | kalem_1 | kalem %88 | keçeli kalem %52 / kalem %28 |
  | kalem_2 | kalem %96 | negatif %56 → **sessizlik** |

  Sebep geriye dönüp bakınca açık: ince bir nesne yumrukla tutulduğunda
  *nesnenin kendisi elin dışbükey zarfının içinde kalıyor*. Maske tam da görmek
  istediğimiz şeyi siliyor. Kod `acik_sozluk.el_maskele`'de duruyor
  (`ACIK_MASKE` ile açılır); büyük nesnelerde işe yarayabilir.
- **Test-time augmentation (yatay çevirme).** İki yönün gömüsü ortalandı.
  base'de +3-4 puan, so400m'de kalem_1'i %82'den %77'ye *düşürdü*; maliyeti
  +28 ms (base) / +80 ms (so400m). Kazanç gürültü düzeyinde, maliyet gerçek.
  Varsayılan kapalı, `--tta` ile açılır.
- **Açık sözlük varken EfficientNet'i ikinci oy olarak çalıştırmak.** Uzlaşma
  sinyali değerli olur diye denendi. İki model boyunda ve dört kurulumda çıkan
  isim ve skor **birebir aynı** kaldı; maliyeti aday başına ~30 ms. Sebep basit:
  SigLIP'in sözlüğü ImageNet'in elde tutulabilir sınıflarını zaten kapsıyor ve
  bu sahnede daha iyi kalibre. `--iki-sinif` ile açılabilir.
- **Dedektörü VIDEO kipinde çalıştırmak.** Dedektörün girdisi elle birlikte kayan
  ve yeniden ölçeklenen bir kırpım, yani tutarlı bir video akışı değil. VIDEO
  kipinde ardışık kareler arasında kurulan bağlantı burada yarar yerine zarar
  veriyordu; IMAGE kipine geçildi.
- **DirectShow kamera arka ucu.** 20 FPS'te takılıyor, MSMF 30 FPS veriyor.
- **El algılama için görüntü ön işlemesi.** 164 karenin 37'sinde (%23) el hiç
  bulunamıyordu; kareler arkadan ışıklı, el patlamış bir pencerenin önünde koyu
  bir silüet. CLAHE, gama düzeltmesi ve otomatik parlatma denendi — **hiçbiri
  kazandırmadı**, hepsi nötr ya da daha kötü:

  | Yöntem | el yok (güven 0,2) |
  |---|---|
  | ham | **29/164** |
  | CLAHE | 37/164 |
  | gama 0,55 | 34/164 |
  | otomatik parlat | 30/164 |

  İşe yarayan tek şey algılama eşiğini 0,5'ten 0,2'ye indirmekti (37 → 29).
  Kalanın sebebi kod değil çekim: kamera tavana bakıyor, el çerçeveden taşıyor.

## Bilinen sınırlar

- Nesne **elin arkasında tamamen gizliyse** tanınmaz; kameraya gösterecek
  şekilde tutmak gerekir.
- Açık sözlükte **176 sınıf** var ([sozluk.py](sozluk.py)). Listede olmayan bir
  nesne, en yakın sınıfın adıyla yazılır ya da hiç yazılmaz — ama artık çözüm
  bir satır eklemek: `"pense": ("a pair of pliers",)` yazıp `gomu_uret.py`
  çalıştırmak yeterli, model eğitimi gerekmiyor.
- Sözlüğü büyütmenin bir bedeli var: sınıflar softmax'ta birbiriyle yarışıyor,
  yani birbirine çok benzeyen adlar eklemek (kalem / tükenmez kalem / keçeli
  kalem) olasılığı böler ve eşiklerin altına düşürebilir. Ölçüm kümesinde
  `kabul` tablosuna eşdeğer adları birlikte yazmak bunu telafi eder.
- **El bulunamayan kareler tanımaya hiç ulaşmaz.** Ölçüm kümesinde bu oran
  %18; kötü açı ve arkadan ışıkta el algılama çöküyor ve boru hattının geri
  kalanı devreye bile girmiyor. Doğruluğu artırmanın en ucuz yolu hâlâ
  kameranın önüne düzgün bakmak.
- `--acik yok` kipinde eski sınır geçerli: **kalem gibi ince cisimler** iki
  modelin de sözlüğünde yok, genelde hiçbir şey yazılmaz.
- Çok karanlık ortamda el algılama zayıflar; kameranın kendi pozlaması FPS'i de
  düşürür.

## Modeller

| Dosya | Ne | Boy | Grup |
|---|---|---|---|
| `hand_landmarker.task` | 21 noktalı el modeli | ~7,8 MB | temel |
| `efficientdet_lite0.tflite` | nesne algılama, 80 sınıf, hızlı | ~14 MB | temel |
| `efficientdet_lite2.tflite` | nesne algılama, daha isabetli | ~23 MB | temel |
| `efficientnet_lite2.tflite` | görüntü sınıflandırma, 1000 sınıf | ~24 MB | temel |
| `siglip2_base_vision_fp16.onnx` | açık sözlük görüntü kodlayıcı, 224px | ~186 MB | açık |
| `siglip2_so400m_vision_fp16.onnx` | aynısı, 384px, daha isabetli | ~857 MB | açık |
| `siglip2_tokenizer.json` | Gemma tokenizer | ~34 MB | açık |
| `siglip2_*_text_fp16.onnx` | metin kulesi — yalnız `gomu_uret.py` | 565 MB / 1,4 GB | metin |
| `gomu_*.npz` | sözlüğün metin gömüleri (üretilir) | ~0,8 MB | — |

MediaPipe modelleri Google'ın deposundan, SigLIP2'ler HuggingFace
`onnx-community`den gelir; `modelleri_indir.py` gruplar hâlinde indirir.
Metin kulesi yalnızca sözlük değiştiğinde gerekir, o yüzden ayrı bir bayrak
arkasında (`--metin`).

Etiket listeleri `.tflite` dosyalarının içine gömülüdür (`labels.txt`), Türkçe
karşılıkları `etiketler.py`'de bu listelerle birebir eşleşecek şekilde tutulur.
Açık sözlüğün Türkçe adları da `etiketler.py`'deki terimlerle aynı yazılır —
uzlaşma kontrolü (`etiketler.uyusuyor`) Türkçe adları karşılaştırdığı için
"cep telefonu" her iki tarafta da aynı yazılırsa iki model ücretsiz olarak üst
üste düşer.

## Ortam

Python 3.14 (`.venv`), opencv-python 5.0, mediapipe 1.0, pillow, numpy 2.5,
onnxruntime-directml 1.24, tokenizers. Windows 11.

MediaPipe çıkarımı CPU'da (XNNPACK); SigLIP GPU'da (DirectML). El algılama
CPU'da kalır — MediaPipe Tasks'ın GPU delegesi Windows/Python'da yok, ama
~12 ms olduğu için sorun değil.
