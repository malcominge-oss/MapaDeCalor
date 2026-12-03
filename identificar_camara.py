
import cv2

indices = [1, 2, 3]

for indice in indices:

    print(f"Abriendo camara {indice}...")

    camara = cv2.VideoCapture(indice, cv2.CAP_DSHOW)

    if not camara.isOpened():
        print(f"No se pudo abrir la camara {indice}")
        continue

    print("Presiona ESPACIO para continuar con la siguiente.")
    print("Presiona Q para terminar.")

    while True:

        lectura, frame = camara.read()

        if not lectura:
            print("No se recibieron imagenes.")
            break

        alto, ancho = frame.shape[:2]

        cv2.putText(
            frame,
            f"CAMARA {indice} - {ancho}x{alto}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Identificacion de camaras", frame)

        tecla = cv2.waitKey(1) & 0xFF

        if tecla == ord("q"):
            camara.release()
            cv2.destroyAllWindows()
            exit()

        if tecla == ord(" "):
            break

    camara.release()
    cv2.destroyAllWindows()

print("Identificacion finalizada.")
 