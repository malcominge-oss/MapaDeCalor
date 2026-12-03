
import cv2
import time

from src.motion_heatmap.capture.camera import CameraCapture


camara = CameraCapture(camera_index=1)

try:
    camara.open()

    ancho, alto = camara.get_resolution()

    print("Camara conectada correctamente")
    print(f"Resolucion: {ancho}x{alto}")
    print("Presiona Q para finalizar.\n")

    total_frames = 0
    inicio = time.perf_counter()

    while True:

        frame = camara.read()

        if frame is None:
            print("No se recibio el fotograma.")
            break

        total_frames += 1

        tiempo = time.perf_counter() - inicio

        fps = total_frames / tiempo if tiempo > 0 else 0

        cv2.putText(
            frame,
            f"FPS: {fps:.2f}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Resolucion: {ancho}x{alto}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("Motion Heatmap AI - Captura", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    tiempo_total = time.perf_counter() - inicio

    if tiempo_total > 0:
        fps_promedio = total_frames / tiempo_total
    else:
        fps_promedio = 0

    print("\nResumen de captura")
    print(f"Fotogramas recibidos: {total_frames}")
    print(f"Tiempo: {tiempo_total:.2f} segundos")
    print(f"FPS promedio: {fps_promedio:.2f}")

except Exception as error:
    print("Error durante la captura:", error)

finally:
    camara.release()
    cv2.destroyAllWindows()
    print("Camara liberada.")
