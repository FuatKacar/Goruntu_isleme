# El algılama ve eldeki nesneyi tanıma

Web kamerasıyla el hareketlerini izleyen, fareyi kontrol eden ve elde tutulan nesneleri Türkçe seslendiren üç Python uygulaması.

## Windows'ta hızlı başlangıç

Python 3.14 ve bir web kamerası ile PowerShell üzerinden proje klasöründe çalıştırın.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe modelleri_indir.py
.\.venv\Scripts\python.exe hand_detect.py
```

El takibi penceresini kapattıktan sonra diğer uygulamaları ayrı ayrı başlatabilirsiniz.

| Uygulama | Komut |
| --- | --- |
| El hareketleriyle fare kontrolü | `.\.venv\Scripts\python.exe hand_mouse.py` |
| Eldeki nesneyi tanıma | `.\.venv\Scripts\python.exe hand_object.py --acik yok` |

## SigLIP2 ile açık sözlük

Kendi nesne adlarınızı kullanmak için `sozluk.py` dosyasını düzenleyebilirsiniz. İlk kurulumda aşağıdaki komutları çalıştırın. Sözlük değiştiğinde `gomu_uret.py` komutunu tekrarlayın.

```powershell
.\.venv\Scripts\python.exe modelleri_indir.py --acik --metin
.\.venv\Scripts\python.exe gomu_uret.py
.\.venv\Scripts\python.exe hand_object.py
```

Model dosyaları, kamera örnekleri ve yerel Windows kısayolları depoya dahil edilmemiştir. Ölçüm için kendi örneklerinizi `ornek_topla.py` ile kaydedebilirsiniz.

[Proje özeti](OZET.md) · [Kurulum, kontroller ve ölçüm kılavuzu](PROJE.md)
