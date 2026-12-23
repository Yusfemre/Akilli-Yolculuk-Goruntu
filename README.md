# Bluetech Akıllı Yolculuk ve Şarj Molası Asistanı — Görüntü İşleme Uygulaması (`vision-service`)

Elektrikli araç sürücü güvenliği ve şarj molası takibi için **Python, OpenCV, MediaPipe ve NumPy** kullanılarak geliştirilen gerçek zamanlı bilgisayarlı görü uygulamasıdır.

---

## 1. Mimari ve Performans Tasarımı

Performans optimizasyonu gereği **3 MediaPipe modeli aynı görüntü karesinde eşzamanlı çalıştırılmaz**; seçili aktif moda (`DRIVING`, `GESTURE`, `STRETCH`) göre yalnızca ilgili modül belleğe yüklenir ve çalıştırılır:

```text
vision-service/
  ├── pc_kamera_test.py         # PC kamerasından (Webcam) canlı görüntü işleme ve mod yönetim arayüzü
  ├── modules/
  │     ├── __init__.py
  │     ├── yorgunluk.py        # DRIVING modu: Öklid EAR (1.5 sn) ve MAR (2.0 sn) yorgunluk tespiti
  │     ├── el_kontrol.py       # GESTURE modu: 21 el eklem noktası ile Başparmak Yukarı / Açık El tespiti
  │     └── esneme.py           # STRETCH modu: np.arctan2 kol kalkış açısı, hedef çizgisi ve 5 tekrar sayacı
  ├── requirements.txt
  └── .gitignore
```

---

## 2. Matematiksel Yöntemler ve Görüntü İşleme Algoritmaları

### 2.1. Sürüş Yorgunluk Analizi (`modules/yorgunluk.py` — `DRIVING`)
- **En-Boy Oranı Korumalı Piksel Dönüşümü:** MediaPipe FaceMesh (478 nokta) normalize koordinatları, Öklid mesafesinin görüntü en-boy oranından bozulmaması için $(x_p = x \cdot W,\ y_p = y \cdot H)$ piksel uzayına dönüştürülür.
- **EAR (Eye Aspect Ratio) ve MAR (Mouth Aspect Ratio):** `np.linalg.norm()` ile hesaplanır:

$$\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \cdot \|p_1 - p_4\|}$$

- **Süre Filtresi ve Uyarı Kilidi:** Anlık göz kırpmalarını ayırmak için **`1.5 sn`** kesintisiz göz kapalılığı (`EAR < 0.20`), konuşma veya su içmeyi ayırmak için **`2.0 sn`** kesintisiz ağız açıklığı (`MAR > 0.60`) şartı aranır. Yorgunluk algılandığında uyarı ekranda sabit kalır; **`R`** tuşu ile sıfırlanarak kontrol yeniden başlatılır.

### 2.2. Temassız El Hareketi Kontrolü (`modules/el_kontrol.py` — `GESTURE`)
- MediaPipe **Hands** (21 eklem noktası) üzerinde işaret `(8,6)`, orta `(12,10)`, yüzük `(16,14)` ve serçe `(20,18)` parmak uçlarının bileğe `(0)` olan Öklid uzaklığı orta eklemlerle karşılaştırılır (`||uç - bilek|| > 1.18 * ||eklem - bilek||`):
  - **Başparmak Yukarı (`THUMBS_UP` → `APPROVED`):** 4 parmak kapalıyken başparmak yukarı yönlüdür (`y4 < y3 < y2`).
  - **Açık El (`OPEN_PALM` → `DISMISSED`):** 5 parmağın tamamı açıktır.
- Hareket bulanıklığından kaynaklı hatalı tetiklemeleri engellemek için aynı hareketin **ardışık 2 karede** doğrulanması beklenir.

### 2.3. Şarj Molası Esneme Koçu (`modules/esneme.py` — `STRETCH`)
- MediaPipe **Pose** üzerinden sol `(11, 13, 15)` ve sağ `(12, 14, 16)` **Omuz ($A$) – Dirsek ($B$) – Bilek ($C$)** koordinatları ve görünürlük (`visibility > 0.45`) değerleri alınır.
- Gövde dikey ekseni $(0, 1)$ ile $\vec{AC}$ vektörü arasındaki kol kalkış açısı `np.arctan2` ile derece cinsinden hesaplanır (`0°` aşağıda, `90°` yatay, `140°+` baş üstünde):

$$\theta = \left| \text{atan2}(C_y - A_y,\ C_x - A_x) - \text{atan2}(1,\ 0) \right| \cdot \frac{180}{\pi}$$

- Kollar aşağıdayken (`< 65°`) durum `DOWN`, iki kol görüntü üzerindeki **Hedef Yükseklik Çizgisinin** üzerine kaldırıldığında (`>= 140°`) durum `UP` olur ve her tam döngüde tekrar sayısı 1 artar (`5` tekrarda `COMPLETED` döner).

---

## 3. Kurulum ve Çalıştırma

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python pc_kamera_test.py
```

Gerekli MediaPipe `.task` modelleri ilk çalışmada otomatik olarak indirilir.

### Klavye Kontrolleri
- **`1`**: Sürüş Yorgunluk Analizi (`DRIVING` — EAR/MAR)
- **`2`**: Temassız El Hareketi Kontrolü (`GESTURE` — Başparmak Yukarı / Açık El)
- **`3`**: Şarj Molası Esneme Koçu (`STRETCH` — 5 Tekrar Kol Açısı Sayacı)
- **`R`**: Aktif uyarıyı veya sayacı sıfırla
- **`F`**: Tam ekran aç / kapat
- **`Q` veya `ESC`**: Uygulamadan çıkış
