
import cv2


class CameraCapture:
    """
    Administra la conexion con una camara y la
    recepcion de fotogramas mediante OpenCV.
    """

    def __init__(self, camera_index=1):
        self.camera_index = camera_index
        self.camera = None

    def open(self):
        """Abre la camara seleccionada."""

        self.camera = cv2.VideoCapture(
            self.camera_index,
            cv2.CAP_DSHOW
        )

        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            raise RuntimeError(
                f"No se pudo abrir la camara {self.camera_index}"
            )

        return True

    def read(self):
        """Obtiene un fotograma de la camara."""

        if self.camera is None:
            raise RuntimeError("La camara no esta abierta")

        success, frame = self.camera.read()

        if not success:
            return None

        return frame

    def get_resolution(self):
        """Obtiene la resolucion reportada por OpenCV."""

        if self.camera is None:
            raise RuntimeError("La camara no esta abierta")

        width = int(
            self.camera.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

        return width, height

    def release(self):
        """Libera el dispositivo de captura."""

        if self.camera is not None:
            self.camera.release()
            self.camera = None
