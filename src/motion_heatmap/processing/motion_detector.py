
import cv2


class MotionDetector:
    """
    Detecta regiones que cambian respecto al fondo
    mediante el algoritmo MOG2 de OpenCV.
    """

    def __init__(self, history=500, var_threshold=25):
        self.background_model = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=True
        )

        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (3, 3)
        )

    def detect(self, frame):
        """
        Recibe un fotograma y devuelve una mascara
        de las regiones detectadas como primer plano.
        """

        mask = self.background_model.apply(frame)

        # Eliminar sombras y conservar primer plano
        _, mask = cv2.threshold(
            mask,
            200,
            255,
            cv2.THRESH_BINARY
        )

        # Eliminar ruido pequeño
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            self.kernel
        )

        return mask
