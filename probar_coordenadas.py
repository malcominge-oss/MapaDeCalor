
import cv2

from src.motion_heatmap.capture.camera import CameraCapture
from src.motion_heatmap.processing.motion_detector import MotionDetector
from src.motion_heatmap.processing.activity_extractor import ActivityExtractor


camara = CameraCapture(camera_index=1)
detector = MotionDetector()

extractor = ActivityExtractor(
    min_area=500,
    merge_kernel_size=15
)

try:
    camara.open()

    print("Captura iniciada.")
    print("Prueba el movimiento de tu mano.")
    print("Presiona Q para terminar.")

    while True:

        frame = camara.read()

        if frame is None:
            break

        mask = detector.detect(frame)

        results = extractor.extract(mask)

        
        # Obtener los dos resultados
        individual = results["individual"]
        consolidated = results["consolidated"]

        # Visualizacion individual
        view_individual = frame.copy()

        for activity in individual:

            x, y, w, h = activity["bounding_box"]

            cv2.rectangle(
                view_individual,
                (x, y),
                (x + w, y + h),
                (255, 0, 0),
                2
            )

            cv2.circle(
                view_individual,
                (activity["x"], activity["y"]),
                5,
                (0, 0, 255),
                -1
            )

        # Visualizacion consolidada
        view_consolidated = frame.copy()

        for activity in consolidated:

            x, y, w, h = activity["bounding_box"]

            cv2.rectangle(
                view_consolidated,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.circle(
                view_consolidated,
                (activity["x"], activity["y"]),
                5,
                (0, 0, 255),
                -1
            )

        cv2.putText(
            view_individual,
            f"Componentes: {len(individual)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

        cv2.putText(
            view_consolidated,
            f"Regiones: {len(consolidated)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("Componentes individuales", view_individual)
        cv2.imshow("Regiones consolidadas", view_consolidated)
        cv2.imshow("Mascara original", mask)


        visualization = frame.copy()

        # Dibujar componentes individuales en azul
        for activity in individual:

            x, y, w, h = activity["bounding_box"]

            cv2.rectangle(
                visualization,
                (x, y),
                (x + w, y + h),
                (255, 0, 0),
                2
            )

            cv2.circle(
                visualization,
                (activity["x"], activity["y"]),
                4,
                (255, 0, 0),
                -1
            )

        # Dibujar regiones consolidadas en verde
        for activity in consolidated:

            x, y, w, h = activity["bounding_box"]

            cv2.rectangle(
                visualization,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.circle(
                visualization,
                (activity["x"], activity["y"]),
                6,
                (0, 0, 255),
                -1
            )

        # Mostrar cantidad de regiones
        cv2.putText(
            visualization,
            f"Individuales: {len(individual)}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

        cv2.putText(
            visualization,
            f"Consolidadas: {len(consolidated)}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("Extractor dual", visualization)
        cv2.imshow("Mascara de actividad", mask)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

except Exception as error:
    print("Error:", error)

finally:
    camara.release()
    cv2.destroyAllWindows()
    print("Captura finalizada.")
    