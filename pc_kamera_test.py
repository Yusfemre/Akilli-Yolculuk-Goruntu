import cv2
from modules.yorgunluk import yorgunluk_analiz_et
from modules.el_kontrol import el_kontrol_analiz_et
from modules.esneme import esneme_analiz_et


def pc_kamerasindan_calistir():
    kamera = cv2.VideoCapture(0)
    if not kamera.isOpened():
        print("HATA: Bilgisayar kamerası (Webcam) açılamadı!")
        return

    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    aktif_mod = "DRIVING"
    sifirla = True
    pencere_adi = "Bluetech Goruntu Isleme - PC Kamera Testi (1:Surus | 2:El | 3:Esneme | R:Sifirla | Q:Cikis)"

    print("PC Kamera Testi Başlatıldı -> [1]: Sürüş | [2]: El Hareketi | [3]: Esneme Koçu | [R]: Sıfırla | [Q]: Çıkış")

    while True:
        basarili, kare = kamera.read()
        if not basarili:
            break

        kare = cv2.flip(kare, 1)

        if aktif_mod == "DRIVING":
            durum, _, _, _, islenmis = yorgunluk_analiz_et(kare, sayaci_sifirla=sifirla)
        elif aktif_mod == "GESTURE":
            durum, _, _, islenmis = el_kontrol_analiz_et(kare, sayaci_sifirla=sifirla)
        else:
            durum, _, _, _, islenmis = esneme_analiz_et(kare, sayaci_sifirla=sifirla)

        sifirla = False

        yuk, gen = islenmis.shape[:2]
        cv2.rectangle(islenmis, (0, yuk - 34), (gen, yuk), (25, 14, 8), -1)
        alt_bilgi = f"MOD: {aktif_mod} ({durum})  |  [1] Surus  [2] El Kontrol  [3] Esneme  [R] Sifirla  [Q] Cikis"
        cv2.putText(islenmis, alt_bilgi, (12, yuk - 11), cv2.FONT_HERSHEY_DUPLEX, 0.45, (232, 168, 0), 1, cv2.LINE_AA)

        cv2.imshow(pencere_adi, islenmis)

        tus = cv2.waitKey(1) & 0xFF
        if tus in (ord("q"), ord("Q"), 27):
            break
        elif tus == ord("1"):
            aktif_mod, sifirla = "DRIVING", True
        elif tus == ord("2"):
            aktif_mod, sifirla = "GESTURE", True
        elif tus == ord("3"):
            aktif_mod, sifirla = "STRETCH", True
        elif tus in (ord("r"), ord("R")):
            sifirla = True

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    pc_kamerasindan_calistir()
