# **Echipa**: 21-E5
# **Studenti**: BOSNEANU COSMIN-ALEXANDRU, COCOȘILĂ MARIO-EMANUEL
# **Tema proiect**: D5-T1 | Recunoașterea unor elemente într-o imagine data
# **Surse folosite**:
# 1. https://docs.ultralytics.com/
# 2. https://github.com/opencv/opencv-python5

import cv2
import os
from ultralytics import YOLO

# Funcție care primește o imagine și o redimensionează să încapă pe ecranul fullscreen (1920x1080)
# păstrând proporțiile originale și adăugând borduri negre unde e nevoie pentru a umple ecranul
def resize_fullscreen(imagine):
    h_ecran, w_ecran = 1080, 1920
    h_img, w_img = imagine.shape[:2]
    scala = min(w_ecran / w_img, h_ecran / h_img)
    w_nou, h_nou = int(w_img * scala), int(h_img * scala)
    imagine_mare = cv2.resize(imagine, (w_nou, h_nou), interpolation=cv2.INTER_LANCZOS4)
    return cv2.copyMakeBorder(
        imagine_mare,
        (h_ecran - h_nou) // 2, (h_ecran - h_nou) // 2,
        (w_ecran - w_nou) // 2, (w_ecran - w_nou) // 2,
        cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )

def detecteaza_persoane():
    # Încărcăm modelul YOLOv8 nano, definim folderul sursă cu imagini și
    # fișierul log în care vor fi salvate toate rezultatele detecției
    model = YOLO("yolov8n.pt")
    director_imagini = "imagini"
    fisier_log = "detectie_persoane.log"

    # Verificăm dacă folderul cu imagini există; dacă nu, afișăm eroare și oprim programul
    if not os.path.exists(director_imagini):
        print(f"Eroare: Folderul '{director_imagini}' nu există!")
        return

    with open(fisier_log, "w", encoding="utf-8") as log:
        # Inițializăm fereastra OpenCV în modul fullscreen o singură dată,
        # înainte de a începe procesarea imaginilor
        cv2.namedWindow("Detectie", cv2.WINDOW_NORMAL)
        cv2.setWindowProperty("Detectie", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        for nume_fisier in os.listdir(director_imagini):
            cale_image = os.path.join(director_imagini, nume_fisier)
            imagine = cv2.imread(cale_image)

            if imagine is None:
                continue

            # Rulăm modelul YOLO pe imaginea curentă, filtrând doar persoane (classes=0)
            # cu o precizie minimă de 40% (conf=0.4); extragem direct cutiile de detecție
            detectii = model(imagine, classes=0, conf=0.4, verbose=False)[0].boxes

            # Pentru fiecare persoană detectată, extragem coordonatele și precizia,
            # le afișăm în consolă, le salvăm în log și desenăm chenarul verde pe imagine
            for box in detectii:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                precizie = float(box.conf[0])
                coordonate = f"X:{x1}, Y:{y1}, Latime:{x2-x1}, Inaltime:{y2-y1}"
                print(f"Imagine: {nume_fisier} | Coordonate: [{coordonate}] | Precizie: {precizie:.2f}")
                log.write(f"Imagine: {nume_fisier} | Coordonate: [{coordonate}] | Precizie: {precizie:.2f}\n")
                cv2.rectangle(imagine, (x1, y1), (x2, y2), (0, 255, 0), 2)

            print(f"  → {len(detectii)} persoană/persoane detectată/detectate în '{nume_fisier}'")
            # Afișăm imaginea procesată fullscreen timp de 1.5 secunde apoi trecem la următoarea
            cv2.imshow("Detectie", resize_fullscreen(imagine))
            cv2.waitKey(1500)

    cv2.destroyAllWindows()

if __name__ == "__main__":
    detecteaza_persoane()