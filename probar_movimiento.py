
import cv2

from src.motion_heatmap.capture.camera import CameraCapture
from src.motion_heatmap.processing.motion_detector import MotionDetector


camara = CameraCapture(camera_index=1)
detector = MotionDetector()

try:
    camara.open()

    print("Camara conectada.")
    print("Mueve un objeto frente a la camara.")
    print("Presiona Q para finalizar.")

    while True:

        frame = camara.read()

        if frame is None:
            print("Error al recibir el fotograma.")
            break

        # Detectar regiones de actividad
        mask = detector.detect(frame)

        # Mostrar imagen original
        cv2.imshow("Video original", frame)

        # Mostrar mascara de movimiento
        cv2.imshow("Actividad detectada", mask)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except Exception as error:
    print("Error:", error)

finally:
    camara.release()
    cv2.destroyAllWindows()
    print("Captura finalizada.")
