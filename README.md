# Elde Ne Var?

Web kamerasına bir nesne gösterdiğinizde uygulama elinizi takip eder, tuttuğunuz nesnenin adını ekrana yazar ve Türkçe seslendirir. Tahmin zayıfsa ekranda gri bir **“belki”** etiketi görürsünüz. Eliniz boşsa uygulama sessiz kalmaya çalışır.

Aynı el takibi altyapısıyla imleci hareket ettirebilir, tıklayabilir ve sayfayı kaydırabilirsiniz.

[Kurulum](#kurulum) · [Kontroller](#kontroller) · [Model seçimi](#model-seçimi) · [Ölçüm sonuçları](#ölçüm-sonuçları) · [Teknik kılavuz](PROJE.md)

| Uygulama | Ne yapar? |
| --- | --- |
| [El algılama](hand_detect.py) | MediaPipe ile eldeki 21 noktayı izler ve elin çevresine bir kutu çizer. |
| [El ile fare](hand_mouse.py) | Parmak hareketlerini Windows fare komutlarına dönüştürür. |
| [Elde Ne Var?](hand_object.py) | Elin çevresindeki nesneleri tanır ve kararlı tahminleri seslendirir. |

## Kurulum

Proje **Windows ve Python 3.14** ile geliştirilmiştir. Bir web kamerası ve ilk kurulum için internet bağlantısı gerekir. Fare kontrolü Windows API’sini, seslendirme Windows SAPI’yi kullanır.

PowerShell’de depoyu klonlayın. Proje zaten bilgisayarınızdaysa doğrudan proje klasöründe ikinci komut grubuyla başlayın.

```powershell
git clone https://github.com/FuatKacar/Goruntu_isleme.git
cd Goruntu_isleme
```

Sanal ortamı oluşturun, bağımlılıkları kurun ve temel modelleri indirin.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe modelleri_indir.py
```

İlk denemede bir bardak tutun ve elinizin tamamını kameranın görebileceği şekilde kadraja alın.

```powershell
.\.venv\Scripts\python.exe hand_object.py
```

**İpucu** — `d` tuşuyla uygulamanın hangi bölgeyi incelediğine bakın. Nesne kutunun dışında kalıyorsa elinizi biraz geriye çekin. `Esc` ile pencereyi kapatın.

## Kontroller

### Nesne tanıma

| Tuş | İşlev |
| --- | --- |
| `s` | Seslendirmeyi açar veya kapatır. |
| `d` | Odak bölgesini, aday kutuları ve ham puanları gösterir. |
| `b` | Üst bilgi çubuğunu gizler veya gösterir. |
| `q` veya `Esc` | Uygulamayı kapatır. |

Harici kamerayı seçmek ve sesi kapalı başlatmak için aşağıdaki komutu kullanın. Kamera numaraları `0` ile başlar.

```powershell
.\.venv\Scripts\python.exe hand_object.py --kamera 1 --sessiz
```

### El ile fare

```powershell
.\.venv\Scripts\python.exe hand_mouse.py
```

> [!IMPORTANT]
> Bu uygulama sistem imlecini kontrol eder. Pencere odaktayken **Boşluk** ile kontrolü duraklatıp sürdürebilirsiniz. **Esc**, başka bir pencere odaktayken de uygulamayı kapatır.

| Hareket | Sonuç |
| --- | --- |
| Yalnızca işaret parmağınızı uzatın. | İmleç parmak ucunu izler. |
| Başparmağınızı işaret parmağınıza kısaca değdirip çekin. | Sol tık |
| Parmaklarınızı temas halinde tutup elinizi hareket ettirin. | Sürükleme |
| İşaret ve orta parmaklarınızı uzatıp elinizi yukarı veya aşağı taşıyın. | Kaydırma |
| İşaret, orta ve yüzük parmaklarınızı uzatın. | Sağ tık |
| Yumruk yapın veya avucunuzu açın. | İmleç bekler. |

Yalnızca el takibini sınamak için `.\.venv\Scripts\python.exe hand_detect.py` komutunu çalıştırın. Bu uygulama imleci hareket ettirmez.

## Model seçimi

Temel kurulum **EfficientNet** ile çalışır. Kalem, kart veya şarj kablosu gibi nesneleri tanıtmak için **SigLIP2** kullanabilirsiniz. SigLIP2, görüntüyü [sözlükteki](sozluk.py) İngilizce açıklamalarla karşılaştırır ve eşleşen Türkçe adı gösterir.

| Seçenek | Ne zaman kullanılır? |
| --- | --- |
| `--acik yok` | Temel modellerle hızlı bir ilk deneme yapmak için |
| `--acik base` | Günlük kullanımda sözlüğü genişletmek ve gecikmeyi düşük tutmak için |
| `--acik so400m` | İşlem süresinden çok isabete öncelik verdiğinizde |

### SigLIP2 kurulumu

Aşağıdaki üç komut sırasıyla model dosyalarını indirir, sözlükteki açıklamaları sayısal vektörlere dönüştürür ve tanımayı başlatır.

```powershell
.\.venv\Scripts\python.exe modelleri_indir.py --acik --metin --model base
.\.venv\Scripts\python.exe gomu_uret.py --model base
.\.venv\Scripts\python.exe hand_object.py --acik base
```

Büyük modeli denemek için üç komutta da `base` yerine `so400m` yazın. `--acik` belirtilmezse uygulama hazır olduğunda `base` modelini, aksi halde EfficientNet’i kullanır.

### Yeni nesne ekleme

[sozluk.py](sozluk.py) içindeki `NESNELER` sözlüğüne Türkçe adı ve İngilizce açıklamaları ekleyin. Örneğin bir dürbün için şu satırı kullanabilirsiniz.

```python
"dürbün": ("a pair of binoculars", "binoculars"),
```

Base modeli için `.\.venv\Scripts\python.exe gomu_uret.py --model base` komutunu yeniden çalıştırıp uygulamayı açın. Büyük modelde `base` yerine `so400m` kullanın. Yeni bir ad eklemek için modeli yeniden eğitmeniz gerekmez.

## Nesne nasıl seçiliyor?

```mermaid
flowchart TD
    A[Web kamerası] --> B[MediaPipe ile el takibi]
    B --> C[El çevresinden kare bir bölge kes]
    C --> D[EfficientDet ile aday nesneleri bul]
    D --> E[SigLIP2 veya EfficientNet ile adlandır]
    C -->|El çevresinin tamamı| E
    E --> F[Ardışık karelerdeki tahminleri birleştir]
    F --> G[Kararlı sonuç · Yaz ve seslendir]
    F --> H[Zayıf sonuç · Yalnızca göster]
    F --> I[Boş el · Sessiz kal]
```

Küçük bir nesne parmakların arasında kaldığında dedektör onu kaçırabilir. Uygulama bu yüzden el çevresinin tamamını da aday olarak değerlendirir. SigLIP2 sözlüğünde boş el, kumaş ve arka plan gibi seçenekler de bulunur. Bunlardan biri öne çıktığında uygulama nesne adı söylemez.

## Ölçüm sonuçları

[Proje raporundaki](PROJE.md) karşılaştırma, **8 nesne ve 2 boş el durumundan oluşan 184 kareye** dayanıyor. Aynı karelerde SigLIP2-base, yanlış seslendirilen isim sayısını 19’dan 5’e düşürdü. Ortanca işlem süresi 60 ms’den 63 ms’ye çıktı.

| Ölçüt | EfficientNet | SigLIP2-base | SigLIP2-so400m |
| --- | ---: | ---: | ---: |
| Toplam isabet | %32 | %58 | **%65** |
| Boş elde sessiz kalma | %92 | **%100** | %95 |
| Yanlış seslendirilen isim sayısı | 19 | **5** | **5** |
| Ortanca işlem süresi | **60 ms** | 63 ms | 113 ms |

Bu sonuçlar tek bir kamerayla toplanan küçük bir örnek kümesine aittir. Aynı küme eşik ayarlarında da kullanıldı. Işık, tutuş açısı ve nesnenin parmakların arkasında kalması sonuçları değiştirebilir.

### Kendi kameranızla ölçün

Model dosyaları ve kamera görüntüleri depoya dahil edilmez. Örnek toplamak için aşağıdaki komutları kullanın.

```powershell
.\.venv\Scripts\python.exe ornek_topla.py --liste
.\.venv\Scripts\python.exe ornek_topla.py kalem
```

Her **Boşluk** basışında `ornekler/` klasörüne dört kare kaydedilir. Farklı açılardan örnek alın, ardından `q` ile çıkın. Boş elde yanlış tanımayı da ölçmek için aynı işlemi `kalem` yerine `bos-yumruk` yazarak tekrarlayın.

```powershell
.\.venv\Scripts\python.exe olcum.py --acik yok --ayrinti
.\.venv\Scripts\python.exe olcum.py --acik base --ayrinti
```

İkinci komut için SigLIP2-base kurulumu gerekir.

---

[Proje özeti ve deneyler](OZET.md) · [Mimari, model dosyaları ve bilinen sınırlar](PROJE.md) · [Bağımlılıklar](requirements.txt)
