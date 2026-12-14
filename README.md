# Bluetech Akıllı Yolculuk ve Şarj Molası Asistanı — Görüntü İşleme Servisi (`vision-service`)

Elektrikli araç şarj istasyonu üreticisi **Bluetech Charge** (**BT232 120 kW DC** yüksek hızlı şarj ekosistemi) için geliştirilen ortak final projesinin **Python Görüntü İşleme ve Bilgisayarlı Görü (FastAPI + OpenCV + MediaPipe + NumPy)** arka uç servisidir.

> **Not:** Bu servis, aynı yerel ağ (Wi-Fi / Hotspot) üzerinden haberleştiği **Kotlin Android Mobil Uygulaması (`bluetech-mobile-app`)** ile entegre çalışır.

---

## 1. Mimari ve Performans Tasarımı

Performans optimizasyonu gereği **3 MediaPipe modeli aynı görüntü karesinde eşzamanlı çalıştırılmaz**; istemciden gelen `mode` parametresine göre yalnızca ilgili modül belleğe yüklenir ve çalıştırılır:

```text
vision-service/
  ├── main.py                   # FastAPI sunucusu (0.0.0.0:8000), CORS, asenkron kilit, /health ve /analyze
  ├── modules/
  │     ├── yorgunluk.py        # DRIVING modu: EAR, MAR, LAB+CLAHE gece görüşü, kişisel kalibrasyon, baş düşmesi
  │     ├── el_kontrol.py       # GESTURE modu: 21 el eklem noktası ile Başparmak Yukarı / Açık El tespiti
  │     └── esneme.py           # STRETCH modu: np.arctan2 kol kalkış açısı, hedef çizgisi ve 5 tekrar sayacı
  ├── requirements.txt
  └── .gitignore
```

---

## 2. Matematiksel Yöntemler ve Görüntü İşleme Algoritmaları

### 2.1. Sürüş Yorgunluk Analizi (`modules/yorgunluk.py` — `mode="DRIVING"`)
- **En-Boy Oranı Korumalı Piksel Dönüşümü:** MediaPipe FaceMesh (478 nokta) normalize koordinatları, Öklid mesafesinin görüntü en-boy oranından bozulmaması için $(x_p = x \cdot W,\ y_p = y \cdot H)$ piksel uzayına dönüştürülür.
- **EAR (Eye Aspect Ratio) ve MAR (Mouth Aspect Ratio):** `np.linalg.norm()` ile hesaplanır:

$$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$

- **Gece Sürüşü Otomatik Görüntü İyileştirme (`LAB + CLAHE`):** Görüntü `LAB` renk uzayına çevrilir; `L` (parlaklık) kanalının ortalaması `< 85` ise düşük ışık tespit edilerek otomatik **CLAHE (`clipLimit=2.5, tileGridSize=8x8`)** uygulanır.
- **Kişiye Özel Göz Kalibrasyonu:** İlk 5 açık göz karesinden sürücünün doğal göz açıklığı ortalaması alınır ve eşik kişinin göz yapısının **`%72`'sine** (`[0.16, 0.24]` aralığında) otomatik kalibre edilir.
- **Baş Düşmesi (Boyun Eğimi) Tespiti:** İki göz dış köşesi `(33 ve 263)` arasındaki doğrunun yatayla yaptığı açı `np.arctan2` ile ölçülür (`>= 22°` ve `1.5 sn`).
- **Süre ve Histerezis Filtresi:** Göz kırpmaları ayırmak için **`1.5 sn`** kesintisiz göz kapalılığı, konuşma/su içmeyi ayırmak için **`2.0 sn`** kesintisiz ağız açıklığı şartı aranır.

### 2.2. Temassız El Hareketi Kontrolü (`modules/el_kontrol.py` — `mode="GESTURE"`)
- MediaPipe **Hands** (21 eklem noktası) üzerinde işaret `(8,6)`, orta `(12,10)`, yüzük `(16,14)` ve serçe `(20,18)` parmak uçlarının bileğe `(0)` olan Öklid uzaklığı orta eklemlerle karşılaştırılır (`||uç - bilek|| > 1.18 * ||eklem - bilek||`):
  - **Başparmak Yukarı (`THUMBS_UP` → `APPROVED`):** 4 parmak kapalıyken başparmak yukarı yönlüdür (`y4 < y3 < y2`).
  - **Açık El (`OPEN_PALM` → `DISMISSED`):** 5 parmağın tamamı açıktır.
- Hareket bulanıklığından kaynaklı hatalı tetiklemeleri engellemek için aynı hareketin **ardışık 2 karede** doğrulanması beklenir.

### 2.3. Şarj Molası Esneme Koçu (`modules/esneme.py` — `mode="STRETCH"`)
- MediaPipe **Pose** üzerinden sol `(11, 13, 15)` ve sağ `(12, 14, 16)` **Omuz ($A$) – Dirsek ($B$) – Bilek ($C$)** koordinatları ve görünürlük (`visibility > 0.45`) değerleri alınır.
- Gövde dikey ekseni $(0, 1)$ ile $\vec{AC}$ vektörü arasındaki kol kalkış açısı `np.arctan2` ile derece cinsinden hesaplanır (`0°` aşağıda, `90°` yatay, `140°+` baş üstünde):

$$\theta = \left| \operatorname{atan2}(C_y - A_y,\ C_x - A_x) - \operatorname{atan2}(1,\ 0) \right| \cdot \frac{180}{\pi}$$

- Kollar aşağıdayken (`< 65°`) durum `DOWN`, iki kol görüntü üzerindeki **Hedef Yükseklik Çizgisinin** üzerine kaldırıldığında (`>= 140°`) durum `UP` olur ve her tam döngüde `rep_count` 1 artar (`5` tekrarda `COMPLETED` döner).

---

## 3. API Sözleşmesi

- **`GET /health`** → `{"status": "ok"}`
- **`POST /analyze`** (`multipart/form-data`: `file`, `mode="DRIVING"|"GESTURE"|"STRETCH"`, `reset_counter=false`)

```json
{
  "mode": "DRIVING",
  "status": "SAFE",
  "metrics": {
    "ear": 0.29,
    "mar": 0.14,
    "gesture": "NONE",
    "angle": 0.0,
    "rep_count": 0
  },
  "message": "Sürüş Güvenli",
  "annotated_image": "<base64_encoded_jpeg>"
}
```

---

## 4. Kurulum ve Çalıştırma

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Sunucu yerel ağdaki mobil cihazlardan erişilebilmesi için `http://0.0.0.0:8000` adresinde çalışır. Gerekli MediaPipe `.task` modelleri ilk çalışmada otomatik indirilir.
