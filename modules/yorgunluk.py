import os
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_YOLU = os.path.join(os.path.dirname(__file__), "..", "models", "face_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
yuz_modeli = None

# Gece sürüşü / düşük ışık için CLAHE (Adaptif Histogram Eşitleme) filtresi
clahe_filtresi = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
GECE_PARLAKLIK_ESIGI = 85.0


def modeli_hazirla():
    global yuz_modeli
    if yuz_modeli is None:
        if not os.path.exists(MODEL_YOLU):
            os.makedirs(os.path.dirname(MODEL_YOLU), exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL_YOLU)
        with open(MODEL_YOLU, "rb") as f:
            secenek = vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_buffer=f.read()), num_faces=1
            )
            yuz_modeli = vision.FaceLandmarker.create_from_options(secenek)
    return yuz_modeli


SOL_GOZ = [33, 160, 158, 133, 153, 144]
SAG_GOZ = [362, 385, 387, 263, 373, 380]
DUDAK = [78, 81, 311, 308, 402, 178]

VARSAYILAN_EAR_ESIK = 0.20
MAR_ACIK_ESIK = 0.60
MAR_KAPALI_ESIK = 0.55
BAS_EGIM_ESIK_DERECE = 22.0  # Başın yana düşme açısı eşiği (> 22°)

GOZ_KAPALI_SURE_SN = 1.5
ESNEME_SURE_SN = 2.0
BAS_DUSME_SURE_SN = 1.5

kalibrasyon_ornekleri = []
kisisel_ear_esigi = VARSAYILAN_EAR_ESIK
goz_kapali_baslangic = None
agiz_acik_baslangic = None
bas_egim_baslangic = None


def net_etiket_ciz(kare, metin, konum, renk=(118, 230, 0), olcek=0.56):
    x, y = konum
    (gen, yuk), taban = cv2.getTextSize(metin, cv2.FONT_HERSHEY_DUPLEX, olcek, 1)
    cv2.rectangle(kare, (x - 8, y - yuk - 8), (x + gen + 10, y + taban + 6), (30, 16, 8), -1)
    cv2.rectangle(kare, (x - 8, y - yuk - 8), (x + gen + 10, y + taban + 6), renk, 1, cv2.LINE_AA)
    cv2.putText(kare, metin, (x, y), cv2.FONT_HERSHEY_DUPLEX, olcek, renk, 1, cv2.LINE_AA)


def gece_gorusu_iyilestir(kare):
    # LAB renk uzayında L (parlaklık) ortalaması düşükse otomatik CLAHE uygula
    lab = cv2.cvtColor(kare, cv2.COLOR_BGR2LAB)
    l_kanali, a_kanali, b_kanali = cv2.split(lab)
    if float(np.mean(l_kanali)) < GECE_PARLAKLIK_ESIGI:
        l_iyilestirilmis = clahe_filtresi.apply(l_kanali)
        return cv2.cvtColor(cv2.merge((l_iyilestirilmis, a_kanali, b_kanali)), cv2.COLOR_LAB2BGR), True
    return kare, False


def aciklik_orani_hesapla(noktalar, indeksler):
    # Öklid mesafesiyle açıklık oranı: (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
    p1, p2, p3, p4, p5, p6 = [noktalar[i] for i in indeksler]
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * np.linalg.norm(p1 - p4) + 1e-6))


def yorgunluk_analiz_et(kare, sayaci_sifirla=False):
    global kalibrasyon_ornekleri, kisisel_ear_esigi
    global goz_kapali_baslangic, agiz_acik_baslangic, bas_egim_baslangic

    if sayaci_sifirla:
        kalibrasyon_ornekleri = []
        kisisel_ear_esigi = VARSAYILAN_EAR_ESIK
        goz_kapali_baslangic = None
        agiz_acik_baslangic = None
        bas_egim_baslangic = None

    kare, gece_modu = gece_gorusu_iyilestir(kare)
    yukseklik, genislik = kare.shape[:2]
    rgb_kare = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
    sonuc = modeli_hazirla().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_kare))

    if not sonuc.face_landmarks:
        goz_kapali_baslangic = agiz_acik_baslangic = bas_egim_baslangic = None
        net_etiket_ciz(kare, "Yuz Algilanamadi - Kameraya Bakin", (18, 40), (0, 180, 255))
        if gece_modu:
            net_etiket_ciz(kare, "GECE GORUSU (CLAHE) AKTIF", (18, 80), (232, 168, 0))
        return "SAFE", 0.0, 0.0, "Yüz algılanamadı, kameraya bakın", kare

    noktalar = [np.array([n.x * genislik, n.y * yukseklik]) for n in sonuc.face_landmarks[0]]
    ear = round((aciklik_orani_hesapla(noktalar, SOL_GOZ) + aciklik_orani_hesapla(noktalar, SAG_GOZ)) / 2.0, 2)
    mar = round(aciklik_orani_hesapla(noktalar, DUDAK), 2)

    # İlk 5 açık göz karesinden sürücünün kendi göz yapısına özel adaptif eşik kalibrasyonu (%72)
    if len(kalibrasyon_ornekleri) < 5 and ear > 0.19 and mar < 0.50:
        kalibrasyon_ornekleri.append(ear)
        baz_ear = float(np.mean(kalibrasyon_ornekleri))
        kisisel_ear_esigi = round(float(np.clip(baz_ear * 0.72, 0.16, 0.24)), 2)

    # İki göz dış köşesi (33 ve 263) arasındaki yatay eğim açısı ile baş düşmesi tespiti
    goz_dy = abs(noktalar[263][1] - noktalar[33][1])
    goz_dx = abs(noktalar[263][0] - noktalar[33][0]) + 1e-6
    bas_egim = round(float(np.degrees(np.arctan2(goz_dy, goz_dx))), 1)

    simdi = time.monotonic()

    if ear < kisisel_ear_esigi or (goz_kapali_baslangic is not None and ear < kisisel_ear_esigi + 0.02):
        goz_kapali_baslangic = goz_kapali_baslangic or simdi
        goz_sure = simdi - goz_kapali_baslangic
    else:
        goz_kapali_baslangic, goz_sure = None, 0.0

    if mar > MAR_ACIK_ESIK or (agiz_acik_baslangic is not None and mar > MAR_KAPALI_ESIK):
        agiz_acik_baslangic = agiz_acik_baslangic or simdi
        agiz_sure = simdi - agiz_acik_baslangic
    else:
        agiz_acik_baslangic, agiz_sure = None, 0.0

    if bas_egim >= BAS_EGIM_ESIK_DERECE:
        bas_egim_baslangic = bas_egim_baslangic or simdi
        bas_sure = simdi - bas_egim_baslangic
    else:
        bas_egim_baslangic, bas_sure = None, 0.0

    yorgun_mu = (
        goz_sure >= GOZ_KAPALI_SURE_SN
        or agiz_sure >= ESNEME_SURE_SN
        or bas_sure >= BAS_DUSME_SURE_SN
    )
    if yorgun_mu:
        goz_kapali_baslangic = agiz_acik_baslangic = bas_egim_baslangic = None

    durum = "FATIGUE" if yorgun_mu else "SAFE"
    mesaj = "Yorgunluk Algılandı!" if yorgun_mu else "Sürüş Güvenli"
    renk = (80, 60, 255) if yorgun_mu else (118, 230, 0)

    for i in SOL_GOZ + SAG_GOZ + DUDAK:
        merkez = (int(noktalar[i][0]), int(noktalar[i][1]))
        cv2.circle(kare, merkez, 4, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(kare, merkez, 3, renk, -1, cv2.LINE_AA)

    durum_etiketi = "YORGUNLUK UYARISI" if yorgun_mu else "SURUS GUVENLI"
    net_etiket_ciz(
        kare,
        f"{durum_etiketi} | Goz:{ear:.2f} (Esik:{kisisel_ear_esigi:.2f}) Agiz:{mar:.2f}",
        (18, 38),
        renk,
    )

    satir_y = 78
    if gece_modu:
        net_etiket_ciz(kare, "GECE GORUSU (CLAHE) AKTIF", (18, satir_y), (232, 168, 0))
        satir_y += 38
    if len(kalibrasyon_ornekleri) < 5:
        net_etiket_ciz(kare, f"Kisisel Goz Kalibrasyonu: {len(kalibrasyon_ornekleri)}/5", (18, satir_y), (232, 168, 0))
        satir_y += 38
    if goz_sure > 0.15:
        net_etiket_ciz(kare, f"Goz Kapalilik: {goz_sure:.1f} / 1.5 sn", (18, satir_y), (0, 190, 255))
        satir_y += 38
    if agiz_sure > 0.15:
        net_etiket_ciz(kare, f"Esneme Suresi: {agiz_sure:.1f} / 2.0 sn", (18, satir_y), (0, 190, 255))
        satir_y += 38
    if bas_sure > 0.15:
        net_etiket_ciz(kare, f"Bas Dusmesi ({bas_egim:.0f} deg): {bas_sure:.1f} / 1.5 sn", (18, satir_y), (0, 190, 255))

    return durum, ear, mar, mesaj, kare
