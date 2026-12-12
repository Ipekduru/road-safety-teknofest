# 5G ve Yapay Zekâ ile Akıllı Yol Güvenliği

**TEKNOFEST 2026** yarışması için geliştirilen, araç görüntülerini analiz ederek sürücü ihlallerini,
yolcuları ve araç bilgilerini tespit eden bir yapay zekâ sistemidir.

Sistem bir video dosyasını kare kare işler ve sonuçları TEKNOFEST FTR şartnamesine uygun bir
`results.json` dosyası olarak üretir.

---

## 📌 Neler Tespit Ediliyor?

### Sürücü eylemleri (`sofor_eylemi`)
| Etiket | Açıklama |
|---|---|
| `telefonla_konusma` | Sürüş sırasında telefon kullanımı |
| `esneme` | Esneme / uyuklama (göz açıklık oranı – EAR ile) |
| `sigara_icme` | Sigara içme |
| `su_icme` | Su / içecek içme |
| `arkaya_bakma` | Arkaya dönüp bakma |
| `etrafa_bakinma` | Dikkat dağınıklığı, etrafa bakınma |
| `emniyet_kemeri_ihlali` | Emniyet kemeri takılmaması |
| `slalom` | Şeritler arasında zikzak (slalom) sürüş |

### Yolcular (`yolcular`)
`on_koltuk`, `arka_koltuk_1`, `arka_koltuk_2`

### Araç bilgisi (`arac_bilgisi`)
- **Tip:** sedan, suv, hatchback, pickup, minibus, panelvan, kamyon
- **Renk:** beyaz, siyah, gri, kirmizi, mavi, sari, yesil, turuncu, kahverengi
- **Plaka:** Türk plaka formatına göre OCR ile okunur ve doğrulanır

---

## 🧠 Sistem Mimarisi

```
Video ─► Ön İşleme ─► Hafif Analiz ─► Risk Motoru ─► Karar Katmanı ─► (gerekirse) Ağır Analiz
                                                          │
                                                          ▼
                                          results.json (TEKNOFEST formatı)
```

1. **Ön işleme** (`preprocessor.py`) – Düşük ışıkta histogram eşitleme, gürültü azaltma, ilgi bölgesi (ROI) seçimi.
2. **Hafif analiz** (`ai_service.py`) – YOLOv8n ile araç/kişi/telefon tespiti; MediaPipe ile yüz ve el
   noktaları (uyuklama, elin direksiyonda olup olmadığı); özel eğitilmiş YOLO modelleriyle davranış,
   kemer, sigara, su içme, renk ve araç tipi tespiti.
3. **Takip ve slalom** (`tracker.py`, `slalom_detector.py`) – DeepSORT ile araç takibi; aracın yatay
   hareketindeki yön değişimleri sayılarak slalom tespiti yapılır.
4. **Plaka okuma** (`plate_reader.py`) – Plaka bölgesi tespit edilir, EasyOCR ile okunur ve Türk plaka formatına göre doğrulanır.
5. **Risk motoru** (`risk_engine.py`) – Tüm sinyallerden 0–1 arası bir risk skoru hesaplanır.
6. **Karar katmanı** (`decision_layer.py`) – Skora göre `LOW / MEDIUM / HIGH` seviyesi belirlenir;
   yüksek riskte ağır model (RT-DETR) çalıştırılır ve 5G ağında **QoD (Quality on Demand)** talebi tetiklenir.

Performans için video saniyede yaklaşık 5 kare işlenir; aynı etiket 2 saniye içinde tekrar kaydedilmez.

---

## 📁 Proje Yapısı

```
road_safety_ai-main/
├── main.py               # Giriş noktası: videoyu işler, results.json üretir
├── ai_service.py         # Modellerin yüklenmesi ve kare analizi
├── preprocessor.py       # Görüntü ön işleme
├── risk_engine.py        # Risk skoru hesaplama
├── decision_layer.py     # Risk seviyesine göre karar verme
├── tracker.py            # DeepSORT ile araç takibi
├── slalom_detector.py    # Slalom (zikzak) sürüş tespiti
├── plate_reader.py       # Plaka tespiti ve OCR ile okuma
├── config/config.py      # Model yolları, eşik değerleri, ayarlar
├── models/               # MediaPipe yüz/el modelleri (.task) ve YOLO ağırlıkları (.pt)
├── validate_output.py    # results.json dosyasının şartnameye uygunluk kontrolü
├── analyze_results.py    # results.json için özet istatistikler
├── train*.py             # Özel modellerin eğitim betikleri
├── test_plate.py         # Plaka okuma testi
├── temp_slalom/          # Slalom dedektörü denemeleri (NGSIM veri seti testi)
├── Dockerfile            # Yarışma ortamı için Docker imajı
└── requirements.txt      # Python bağımlılıkları
```

---

## ⚙️ Kurulum

> Python 3.10+ önerilir. NVIDIA GPU varsa CUDA otomatik kullanılır, yoksa CPU'da çalışır.

```bash
git clone https://github.com/Ipekduru/road-safety-teknofest.git
cd road-safety-teknofest/road_safety_ai-main

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Model dosyaları (`.pt`, `.task`) Git LFS ile saklanır. İndirmek için:

```bash
git lfs install
git lfs pull
```

### Model dosyaları

`models/` klasörüne (veya proje köküne) aşağıdaki ağırlıklar konulmalıdır:

| Dosya | Görev | Kaynak |
|---|---|---|
| `face_landmarker.task` | Yüz noktaları (uyuklama/esneme) | Depoda mevcut |
| `hand_landmarker.task` | El noktaları (direksiyon kontrolü) | Depoda mevcut |
| `yolov8n.pt` | Hafif nesne tespiti | Ultralytics (otomatik indirilir) |
| `rtdetr-l.pt` | Ağır nesne tespiti | Ultralytics (otomatik indirilir) |
| `renk_modeli.pt` | Araç rengi | Ekip tarafından eğitildi |
| `best.pt` | Su içme | Ekip tarafından eğitildi |
| `arkaya_bakma_modeli.pt` | Sürücü davranışı | Ekip tarafından eğitildi |
| `yeni_kemer_modeli.pt` | Emniyet kemeri | Ekip tarafından eğitildi |
| `plaka_modeli.pt` | Plaka tespiti | Ekip tarafından eğitildi |
| `arac_tip_modeli.pt` | Araç tipi | Ekip tarafından eğitildi |
| `sigara_modeli.pt` | Sigara içme | Ekip tarafından eğitildi |
| `telefon_modeli.pt` | Telefonla konuşma | Ekip tarafından eğitildi |

Ekip tarafından eğitilen modeller depoya eklenmemiştir. Bir model bulunamazsa
sistem çalışmaya devam eder, yalnızca o modele ait tespit yapılmaz.
Bu modeller `train_all_models.py`, `train_fast.py` ve `train_plate.py` ile eğitilebilir.

---

## ▶️ Çalıştırma

### Yerel ortamda

Test videosunu `data/test.mp4` olarak koyun ve çalıştırın:

```bash
python main.py
```

Çıktı `outputs/results.json` dosyasına yazılır. Ardından:

```bash
python validate_output.py outputs/results.json   # Şartnameye uygunluk kontrolü
python analyze_results.py                         # Tespit özetini göster
```

### Docker ile (yarışma ortamı)

```bash
docker build -t road-safety-ai .
docker run --gpus all \
  -v $(pwd)/data/input:/app/data/input \
  -v $(pwd)/data/output:/app/data/output \
  road-safety-ai
```

Girdi: `/app/data/input/video.mp4` → Çıktı: `/app/data/output/results.json`

> Not: Yarışma ortamında çalışma anında internet erişimi yoktur. Bu yüzden Docker imajı oluşturulmadan
> önce `yolov8n.pt` ve `rtdetr-l.pt` proje kökünde, diğer modeller ise `models/` klasöründe bulunmalıdır.

---

## 📄 Çıktı Formatı

```json
{
  "video_id": "video.mp4",
  "arac_bilgisi": {
    "tip": "sedan",
    "plaka": "34ABC123",
    "renk": "beyaz",
    "confidence_score": 0.87
  },
  "tespitler": [
    {
      "zaman_saniye": 12.4,
      "kategori": "sofor_eylemi",
      "etiket": "telefonla_konusma",
      "confidence_score": 0.91
    },
    {
      "zaman_saniye": 15.0,
      "kategori": "yolcular",
      "etiket": "on_koltuk",
      "confidence_score": 0.78
    }
  ]
}
```

Araç tipi, rengi ve plakası video boyunca toplanan oylarla belirlenir (en çok tespit edilen değer seçilir).

---

## 🛠️ Kullanılan Teknolojiler

- **Ultralytics YOLOv8 / RT-DETR** – nesne ve davranış tespiti
- **MediaPipe** – yüz ve el noktası tespiti
- **DeepSORT** – çoklu nesne takibi
- **EasyOCR** – plaka okuma
- **OpenCV**, **PyTorch**, **NumPy**
- **Docker** + **NVIDIA CUDA 12.1**
