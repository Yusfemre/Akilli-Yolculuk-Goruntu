import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_YOLU = os.path.join(os.path.dirname(__file__), "..", "models", "pose_landmarker_lite.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
poz_modeli = None


def modeli_hazirla():
    global poz_modeli
    if poz_modeli is None:
        if not os.path.exists(MODEL_YOLU):
            os.makedirs(os.path.dirname(MODEL_YOLU), exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL_YOLU)
        with open(MODEL_YOLU, "rb") as f:
            secenek = vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_buffer=f.read()),
                num_poses=1,
            )
            poz_modeli = vision.PoseLandmarker.create_from_options(secenek)
    return poz_modeli


HEDEF_TEKRAR = 5
ASAGI_ESIK_DERECE = 65.0
YUKARI_ESIK_DERECE = 140.0

tekrar_sayisi = 0
kol_durumu = "DOWN"


def net_etiket_ciz(kare, metin, konum, renk=(232, 168, 0), olcek=0.62):
    x, y = konum
    (gen, yuk), taban = cv2.getTextSize(metin, cv2.FONT_HERSHEY_DUPLEX, olcek, 1)
    cv2.rectangle(kare, (x - 8, y - yuk - 8), (x + gen + 10, y + taban + 6), (30, 16, 8), -1)
    cv2.rectangle(kare, (x - 8, y - yuk - 8), (x + gen + 10, y + taban + 6), renk, 1, cv2.LINE_AA)
    cv2.putText(kare, metin, (x, y), cv2.FONT_HERSHEY_DUPLEX, olcek, renk, 1, cv2.LINE_AA)


def uc_nokta_acisi_hesapla(a, b, c):
    radyan = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    aci = np.abs(np.degrees(radyan))
    if aci > 180.0:
        aci = 360.0 - aci
    return float(aci)


def esneme_analiz_et(kare, sayaci_sifirla=False):
    global tekrar_sayisi, kol_durumu
    if sayaci_sifirla:
        tekrar_sayisi = 0
        kol_durumu = "DOWN"

    yukseklik, genislik = kare.shape[:2]
    rgb_kare = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
    sonuc = modeli_hazirla().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_kare))

    if not sonuc.pose_landmarks:
        net_etiket_ciz(kare, "Ust Govdeniz Gorunecek Sekilde Geri Cekilin", (18, 42), (0, 190, 255))
        return "IN_PROGRESS", 0.0, tekrar_sayisi, "Üst gövdeniz görünecek şekilde konumlanın", kare

    lm = sonuc.pose_landmarks[0]
    gorunur_mu = all(lm[i].visibility > 0.45 for i in (11, 12, 13, 14, 15, 16))
    n = [np.array([p.x * genislik, p.y * yukseklik]) for p in lm]

    if not gorunur_mu:
        net_etiket_ciz(kare, "Iki Kolunuz Kadraja Girecek Sekilde Durun", (18, 42), (0, 190, 255))
        return "IN_PROGRESS", 0.0, tekrar_sayisi, "İki kolunuz da ekranda görünecek şekilde durun", kare

    sol_referans = np.array([n[11][0], n[11][1] + 100.0])
    sag_referans = np.array([n[12][0], n[12][1] + 100.0])
    sol_aci = uc_nokta_acisi_hesapla(sol_referans, n[11], n[15])
    sag_aci = uc_nokta_acisi_hesapla(sag_referans, n[12], n[16])
    ortalama_aci = round((sol_aci + sag_aci) / 2.0, 1)

    omuz_y = int((n[11][1] + n[12][1]) / 2.0)
    hedef_y = max(25, omuz_y - int(yukseklik * 0.10))

    kollar_yukarida = ortalama_aci >= YUKARI_ESIK_DERECE and n[15][1] < hedef_y and n[16][1] < hedef_y
    kollar_asagida = ortalama_aci < ASAGI_ESIK_DERECE or (n[15][1] > omuz_y + 20 and n[16][1] > omuz_y + 20)

    if kollar_asagida:
        kol_durumu = "DOWN"
    elif kollar_yukarida and kol_durumu == "DOWN":
        kol_durumu = "UP"
        tekrar_sayisi = min(HEDEF_TEKRAR, tekrar_sayisi + 1)

    tamamlandi = tekrar_sayisi >= HEDEF_TEKRAR
    durum = "COMPLETED" if tamamlandi else "IN_PROGRESS"

    if tamamlandi:
        mesaj = "Tebrikler! 5/5 Egzersiz Tamamlandı"
        yonerge = "TAMAMLANDI! +2.0 kWh KAZANDINIZ"
        renk = (118, 230, 0)
    elif kol_durumu == "DOWN":
        mesaj = f"↑ İki kolunuzu çizginin üstüne kaldırın ({ortalama_aci:.0f}° / 140°)"
        yonerge = f"YUKARI KALDIRIN ({ortalama_aci:.0f}/140 deg)"
        renk = (232, 168, 0)
    else:
        mesaj = "✓ Harika! Şimdi kollarınızı tekrar aşağı indirin ↓"
        yonerge = "HARIKA! SIMDI KOLLARI INDIRIN"
        renk = (118, 230, 0)

    cizgi_renk = (118, 230, 0) if kol_durumu == "UP" else (232, 168, 0)
    cv2.line(kare, (24, hedef_y), (genislik - 24, hedef_y), cizgi_renk, 2, cv2.LINE_AA)
    cv2.putText(kare, "HEDEF YUKSEKLIK CIZGISI", (28, max(20, hedef_y - 8)), cv2.FONT_HERSHEY_DUPLEX, 0.50, cizgi_renk, 1, cv2.LINE_AA)

    for a, b, c in [(11, 13, 15), (12, 14, 16)]:
        cv2.line(kare, tuple(n[a].astype(int)), tuple(n[b].astype(int)), renk, 3, cv2.LINE_AA)
        cv2.line(kare, tuple(n[b].astype(int)), tuple(n[c].astype(int)), renk, 3, cv2.LINE_AA)
        for idx in (a, b, c):
            merkez = tuple(n[idx].astype(int))
            cv2.circle(kare, merkez, 6, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(kare, merkez, 4, (255, 255, 255), -1, cv2.LINE_AA)

    net_etiket_ciz(kare, yonerge, (18, 42), renk)
    return durum, ortalama_aci, tekrar_sayisi, mesaj, kare
