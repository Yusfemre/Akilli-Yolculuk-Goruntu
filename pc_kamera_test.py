import cv2
from modules.yorgunluk import yorgunluk_analiz_et
from modules.el_kontrol import el_kontrol_analiz_et
from modules.esneme import esneme_analiz_et


def pc_kamerasindan_calistir():
    kamera = cv2.VideoCapture(0)
    if not kamera.isOpened():
        print("HATA: Bilgisayar kamerası (Webcam) açılamadı!")
        return

    kamera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    kamera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    aktif_mod = "DRIVING"
    sifirla = True
    uyari_aktif = False
    tam_ekran = False
    pencere_adi = "Bluetech Goruntu Isleme - PC Kamera Testi"

    cv2.namedWindow(pencere_adi, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(pencere_adi, 1120, 680)

    print("PC Kamera Testi Başlatıldı -> [1]: Sürüş | [2]: El Hareketi | [3]: Esneme | [R]: Sıfırla | [F]: Tam Ekran | [Q]: Çıkış")

    while True:
        basarili, kare = kamera.read()
        if not basarili:
            break

        kare = cv2.flip(kare, 1)

        if aktif_mod == "DRIVING" and uyari_aktif:
            durum = "FATIGUE"
            islenmis = kare.copy()
            yuk, gen = islenmis.shape[:2]
            cv2.rectangle(islenmis, (0, 0), (gen - 1, yuk - 1), (0, 45, 255), 10)
            cv2.rectangle(islenmis, (0, 0), (gen, 86), (15, 15, 160), -1)
            cv2.putText(islenmis, "UYARI: YORGUNLUK ALGILANDI!", (20, 38), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(islenmis, "Kontrole yeniden baslamak icin [R] Sifirla tusuna basin", (20, 70), cv2.FONT_HERSHEY_DUPLEX, 0.62, (190, 235, 255), 1, cv2.LINE_AA)
        elif aktif_mod == "DRIVING":
            durum, _, _, _, islenmis = yorgunluk_analiz_et(kare, sayaci_sifirla=sifirla)
            sifirla = False
            if durum == "FATIGUE":
                uyari_aktif = True
        elif aktif_mod == "GESTURE":
            durum, _, _, islenmis = el_kontrol_analiz_et(kare, sayaci_sifirla=sifirla)
            sifirla = False
        else:
            durum, _, _, _, islenmis = esneme_analiz_et(kare, sayaci_sifirla=sifirla)
            sifirla = False

        yuk, gen = islenmis.shape[:2]
        bar_yuk = max(40, int(yuk * 0.065))
        yazi_olcek = max(0.5, min(0.75, gen / 1500.0))
        cv2.rectangle(islenmis, (0, yuk - bar_yuk), (gen, yuk), (25, 14, 8), -1)
        alt_bilgi = f"MOD: {aktif_mod} ({durum})  |  [1] Surus  [2] El  [3] Esneme  [R] Sifirla  [F] Tam Ekran  [Q] Cikis"
        cv2.putText(islenmis, alt_bilgi, (14, yuk - int(bar_yuk * 0.32)), cv2.FONT_HERSHEY_DUPLEX, yazi_olcek, (232, 168, 0), 1, cv2.LINE_AA)

        cv2.imshow(pencere_adi, islenmis)

        if cv2.getWindowProperty(pencere_adi, cv2.WND_PROP_VISIBLE) < 1:
            break

        tus = cv2.waitKey(1) & 0xFF
        if tus in (ord("q"), ord("Q"), 27):
            break
        elif tus == ord("1"):
            aktif_mod, sifirla, uyari_aktif = "DRIVING", True, False
        elif tus == ord("2"):
            aktif_mod, sifirla, uyari_aktif = "GESTURE", True, False
        elif tus == ord("3"):
            aktif_mod, sifirla, uyari_aktif = "STRETCH", True, False
        elif tus in (ord("r"), ord("R")):
            sifirla, uyari_aktif = True, False
        elif tus in (ord("f"), ord("F")):
            tam_ekran = not tam_ekran
            cv2.setWindowProperty(
                pencere_adi,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if tam_ekran else cv2.WINDOW_NORMAL,
            )

    kamera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    pc_kamerasindan_calistir()
