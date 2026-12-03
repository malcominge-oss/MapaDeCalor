
import cv2

for indice in range(10):
    camara = cv2.VideoCapture(indice, cv2.CAP_DSHOW)

    if camara.isOpened():
        lectura, frame = camara.read()

        if lectura:
            alto, ancho = frame.shape[:2]

            print(
                f"Camara encontrada: {indice} | "
                f"Resolucion: {ancho}x{alto}"
            )

        camara.release()
