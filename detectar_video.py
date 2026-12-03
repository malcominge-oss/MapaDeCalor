import cv2

INDICE_CAMARA = 0  # Cambiar por el índice identificado

camara = cv2.VideoCapture(INDICE_CAMARA, cv2.CAP_DSHOW)

if not camara.isOpened():
    print("No fue posible abrir la cámara.")
    exit()

while True:
    lectura, frame = camara.read()

    if not lectura:
        print("No se pudo recibir el fotograma.")
        break

    cv2.imshow("Motion Heatmap AI - Captura", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camara.release()
cv2.destroyAllWindows()