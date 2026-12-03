
import cv2
import numpy as np
from pathlib import Path

from src.motion_heatmap.processing.activity_clusterer import ActivityClusterer
from src.motion_heatmap.processing.temporal_analyzer import TemporalAnalyzer
from src.motion_heatmap.capture.camera import CameraCapture
from src.motion_heatmap.processing.motion_detector import MotionDetector
from src.motion_heatmap.processing.activity_extractor import ActivityExtractor
from src.motion_heatmap.processing.activity_filter import ActivityFilter
from src.motion_heatmap.processing.temporal_recorder import TemporalRecorder
from src.motion_heatmap.processing.time_period_analyzer import TimePeriodAnalyzer
from src.motion_heatmap.processing.period_comparator import PeriodComparator
from src.motion_heatmap.processing.activity_evolution_analyzer import ActivityEvolutionAnalyzer
from src.motion_heatmap.database.oracle_manager import (
    OracleDatabaseManager
)

# --------------------------------------------------
# Control de captura
# --------------------------------------------------

stop_requested = False

BUTTON_X1 = 450
BUTTON_Y1 = 15
BUTTON_X2 = 625
BUTTON_Y2 = 55

MAIN_WINDOW = "Motion Heatmap AI - Captura"


def handle_mouse(event, x, y, flags, param):
    """
    Detecta el clic sobre el botón FINALIZAR.
    """

    global stop_requested

    if event == cv2.EVENT_LBUTTONDOWN:

        if (
            BUTTON_X1 <= x <= BUTTON_X2
            and BUTTON_Y1 <= y <= BUTTON_Y2
        ):
            stop_requested = True
            print("\nBoton FINALIZAR presionado.")


def draw_finish_button(frame):
    """
    Dibuja el botón de finalización sobre la ventana principal.
    """

    output = frame.copy()

    cv2.rectangle(
        output,
        (BUTTON_X1, BUTTON_Y1),
        (BUTTON_X2, BUTTON_Y2),
        (0, 0, 180),
        -1
    )

    cv2.rectangle(
        output,
        (BUTTON_X1, BUTTON_Y1),
        (BUTTON_X2, BUTTON_Y2),
        (255, 255, 255),
        2
    )

    cv2.putText(
        output,
        "FINALIZAR",
        (BUTTON_X1 + 24, BUTTON_Y1 + 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    return output


# --------------------------------------------------
# Configuracion de franjas horarias
# --------------------------------------------------

def select_time_mode():

    print("\nConfiguracion de franjas horarias")
    print("1. Modo automatico (segun el reloj)")
    print("2. Modo manual (duracion personalizada)")

    while True:

        option = input("Selecciona una opcion: ").strip()

        if option == "1":
            return "automatic", 60

        elif option == "2":

            while True:

                try:
                    minutes = int(
                        input("Duracion de cada franja en minutos: ")
                    )

                    if minutes > 0:
                        return "manual", minutes

                    print("Introduce una duracion mayor que cero.")

                except ValueError:
                    print("Introduce un numero entero valido.")

        else:
            print("Opcion no valida. Selecciona 1 o 2.")


# --------------------------------------------------
# Visualizacion del filtro
# --------------------------------------------------

def draw_filtered_regions(frame, regions):
    """
    Verde: candidata.
    Naranja: sospechosa.
    Rojo: rechazada.
    """

    output = frame.copy()

    colors = {
        "candidate": (0, 255, 0),
        "suspicious": (0, 165, 255),
        "rejected": (0, 0, 255)
    }

    for activity in regions:

        x, y, w, h = activity["bounding_box"]

        status = activity.get(
            "quality_status",
            "candidate"
        )

        color = colors.get(
            status,
            (255, 255, 255)
        )

        cv2.rectangle(
            output,
            (int(x), int(y)),
            (int(x + w), int(y + h)),
            color,
            2
        )

        cv2.putText(
            output,
            status.upper(),
            (int(x), max(20, int(y) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

        cv2.circle(
            output,
            (int(activity["x"]), int(activity["y"])),
            4,
            (255, 255, 255),
            -1
        )

    return output


# --------------------------------------------------
# Componentes del sistema
# --------------------------------------------------
oracle_manager = OracleDatabaseManager()

camara = CameraCapture(camera_index=1)

time_mode, interval_minutes = select_time_mode()

period_analyzer = TimePeriodAnalyzer()
period_comparator = PeriodComparator()
evolution_analyzer = ActivityEvolutionAnalyzer(
    sensitivity_threshold=10.0
)

detector = MotionDetector()

extractor = ActivityExtractor(
    min_area=500,
    merge_kernel_size=15
)

activity_filter = ActivityFilter(
    frame_width=640,
    frame_height=480,
    min_area=500
)

recorder = TemporalRecorder(
    sample_interval=0.2
)

analyzer = TemporalAnalyzer(
    grid_columns=20,
    grid_rows=15,
    max_match_distance=0.20
)

clusterer = ActivityClusterer(
    eps=1.5,
    min_samples=3,
    min_detections=1
)


# --------------------------------------------------
# Captura y procesamiento
# --------------------------------------------------

try:

    camara.open()

    recorder.start()

    # Crear ventana principal y asociar el evento del raton.
    cv2.namedWindow(MAIN_WINDOW)

    cv2.setMouseCallback(
        MAIN_WINDOW,
        handle_mouse
    )

    print("\nAnalisis temporal iniciado.")
    print("Frecuencia: 5 muestras por segundo.")
    print("Haz clic en FINALIZAR o presiona Q para terminar.\n")

    while True:

        if stop_requested:
            break

        # Obtener fotograma.
        frame = camara.read()

        if frame is None:
            break

        # Detectar actividad.
        mask = detector.detect(frame)

        # Extraer representaciones.
        results = extractor.extract(mask)

        individual = results["individual"]
        consolidated = results["consolidated"]

        # Aplicar filtro.
        filtered_results = activity_filter.filter_results(
            results
        )

        filtered_individual = filtered_results["individual"]
        filtered_consolidated = filtered_results["consolidated"]

        # --------------------------------------------------
        # Registro temporal
        # --------------------------------------------------

        if recorder.should_sample():

            recorder.record(filtered_results)

            summary = activity_filter.get_summary(
                filtered_results
            )

            individual_summary = summary["individual"]
            consolidated_summary = summary["consolidated"]

            print(
                f"Muestras: {recorder.sample_count} | "
                f"Tiempo: "
                f"{recorder.samples[-1]['elapsed_seconds']:.2f} s"
            )

            print(
                "Individuales: "
                f"{individual_summary['candidate']} candidatas, "
                f"{individual_summary['suspicious']} sospechosas, "
                f"{individual_summary['rejected']} rechazadas"
            )

            print(
                "Consolidadas: "
                f"{consolidated_summary['candidate']} candidatas, "
                f"{consolidated_summary['suspicious']} sospechosas, "
                f"{consolidated_summary['rejected']} rechazadas"
            )

        # --------------------------------------------------
        # Componentes individuales
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Regiones consolidadas
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Comparacion conjunta
        # --------------------------------------------------

        view_combined = frame.copy()

        for activity in individual:

            x, y, w, h = activity["bounding_box"]

            cv2.rectangle(
                view_combined,
                (x, y),
                (x + w, y + h),
                (255, 0, 0),
                2
            )

        for activity in consolidated:

            x, y, w, h = activity["bounding_box"]

            cv2.rectangle(
                view_combined,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.circle(
                view_combined,
                (activity["x"], activity["y"]),
                5,
                (0, 0, 255),
                -1
            )

        # --------------------------------------------------
        # Activity Filter
        # --------------------------------------------------

        view_filtered = draw_filtered_regions(
            frame,
            filtered_consolidated
        )

        # Añadir boton a la ventana principal.
        view_main = draw_finish_button(
            view_filtered
        )

        # --------------------------------------------------
        # Mostrar ventanas
        # --------------------------------------------------

        cv2.imshow(
            "Componentes individuales",
            view_individual
        )

        cv2.imshow(
            "Regiones consolidadas",
            view_consolidated
        )

        cv2.imshow(
            "Comparacion conjunta",
            view_combined
        )

        cv2.imshow(
            "Mascara de actividad",
            mask
        )

        cv2.imshow(
            "Activity Filter",
            view_filtered
        )

        cv2.imshow(
            MAIN_WINDOW,
            view_main
        )

        # Comprobar tecla Q.
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\nTecla Q presionada.")
            break


except Exception as error:

    print("Error durante la captura:", error)


# --------------------------------------------------
# Finalizacion y liberacion de recursos
# --------------------------------------------------

finally:

    camara.release()
    cv2.destroyAllWindows()

    if recorder.start_time is not None:

        summary = recorder.get_summary()

        print("\nResumen del analisis temporal")
        print("-----------------------------")

        print(
            "Total de muestras:",
            summary["total_samples"]
        )

        print(
            "Duracion:",
            summary["duration_seconds"],
            "segundos"
        )

        recorder.export_csv(
            "output/temporal_samples.csv"
        )

    print("\nCaptura finalizada.")

    # --------------------------------------------------
    # Analisis general de la sesion
    # --------------------------------------------------

    if recorder.samples:

        print("\nAnalizando actividad espacial...")

        analysis_results = analyzer.analyze(
            recorder.samples
        )

        print(
            "Correspondencias espaciales:",
            analysis_results["matched_pairs"]
        )

        print(
            "Desplazamiento acumulado normalizado:",
            round(
                analysis_results["total_displacement"],
                4
            )
        )

        analyzer.export_grid_csv(
            analysis_results,
            "output/activity_grid.csv"
        )

        analyzer.generate_heatmap(
            analysis_results,
            "output/activity_heatmap.png"
        )
        

        print("\nAgrupando actividad con DBSCAN...")

        cluster_results = clusterer.cluster(
            analysis_results
        )

        print("\nEtiquetas presentes en la cuadrícula:")

        print(
            np.unique(
                cluster_results["labels_grid"],
                return_counts=True
            )
        )

        print(
            "Celdas con actividad:",
            cluster_results["active_cells"]
        )

        print(
            "Celdas clasificadas como ruido:",
            cluster_results["noise_cells"]
        )

        print(
            "Agrupaciones encontradas:",
            len(cluster_results["clusters"])
        )

        clusterer.export_csv(
            cluster_results
        )

        clusterer.generate_image(
            cluster_results
        )

        clusterer.generate_intensity_map(
            analysis_results,
            cluster_results
        )
        

        # --------------------------------------------------
        # Analisis por franjas horarias
        # --------------------------------------------------

        print("\nDividiendo sesion en franjas horarias...")

        periods = period_analyzer.group_samples(
            recorder.samples,
            mode=time_mode,
            interval_minutes=interval_minutes
        )

        # Lista para almacenar los resultados de cada periodo.
        comparison_data = []

        for index, period in enumerate(periods, start=1):

            print(f"\nProcesando {period['label']}")

            period_dir = Path(
                f"output/time_periods/period_{index:03d}"
            )

            period_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # Analizar actividad.
            period_results = analyzer.analyze(
                period["samples"]
            )

            # Aplicar DBSCAN.
            period_clusters = clusterer.cluster(
                period_results
            )

            # Exportar cuadrícula y mapa de calor.
            analyzer.export_grid_csv(
                period_results,
                period_dir / "activity_grid.csv"
            )

            analyzer.generate_heatmap(
                period_results,
                period_dir / "activity_heatmap.png"
            )

            # Exportar agrupaciones.
            clusterer.export_csv(
                period_clusters,
                period_dir
            )

            clusterer.generate_image(
                period_clusters,
                period_dir / "activity_clusters.png"
            )

            clusterer.generate_intensity_map(
                period_results,
                period_clusters,
                period_dir / "activity_intensity_clusters.png"
            )

            comparison_data.append({
    "label": period["label"],
    "analysis_results": period_results,
    "cluster_results": period_clusters,
    "sample_count": len(period["samples"])
})

            print(
                "Muestras analizadas:",
                len(period["samples"])
            )

            print(
                "Agrupaciones encontradas:",
                len(period_clusters["clusters"])
            )

        print("\nAnalisis por franjas finalizado.")

        # --------------------------------------------------
        # Comparacion entre periodos
        # --------------------------------------------------

        if comparison_data:

            print("\nIniciando comparacion de periodos...")

            try:

                # Crear carpeta de comparación.
                comparison_dir = Path("output/comparison")

                comparison_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                # Comparar todos los periodos.
                comparison_results = period_comparator.compare(
                    comparison_data
                )

                # Exportar resumen y cuadrículas.
                period_comparator.export_csv(
                    comparison_results,
                    comparison_dir
                )

                # Generar mapas con escala común.
                period_comparator.generate_maps(
                    comparison_results,
                    comparison_dir
                )

                print("\nComparacion completada correctamente.")

                print(
                    "Archivos guardados en:",
                    comparison_dir.resolve()
                )

                print(
                    "Periodos comparados:",
                    len(comparison_results["periods"])
                )

            except Exception as comparison_error:

                print(
                    "\nError durante la comparacion:",
                    comparison_error
                )
                
                
        # --------------------------------------------------
        # Analisis de evolucion de actividad
        # --------------------------------------------------

        if len(comparison_data) >= 2:

            print("\nIniciando ActivityEvolutionAnalyzer...")
            
            try:

                # Comparar periodos consecutivos.
                evolution_results = (
                    evolution_analyzer.analyze_evolution(
                        comparison_data
                    )
                )

                # Exportar CSV.
                evolution_analyzer.export_csv(
                    evolution_results,
                    "output/evolution"
                )

                # Generar mapas de evolucion.
                evolution_analyzer.generate_maps(
                    evolution_results,
                    "output/evolution"
                )
            except:
                None
            try:
                print("\nEnviando resultados a Oracle FreeSQL...")

                oracle_manager.save_session(
                evolution_results=evolution_results,
                total_samples=len(recorder.samples),
                total_periods=len(periods),
                duration_seconds=None
                )

            except Exception as error:
                print("No fue posible guardar la sesion en Oracle.")
                print(error)

                print("\nAnalisis de evolucion finalizado.")

                print(
                    "Comparaciones realizadas:",
                    len(evolution_results["comparisons"])
                )

                print(
                    "Resultados guardados en:",
                    Path("output/evolution").resolve()
                )
            except Exception as evolution_error:

                print(
                    "\nError en ActivityEvolutionAnalyzer:",
                    evolution_error
                )
                

        else:

            print(
                "\nSe necesitan al menos dos periodos "
                "para analizar la evolucion."
            )
            



        # Datos que utilizará el comparador.
        comparison_data = []
        

        for index, period in enumerate(periods, start=1):

            print(f"\nProcesando {period['label']}")

            period_dir = Path(
                f"output/time_periods/period_{index:03d}"
            )

            period_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # Analizar actividad de esta franja.
            period_results = analyzer.analyze(
                period["samples"]
            )

            # Aplicar DBSCAN.
            period_clusters = clusterer.cluster(
                period_results
            )

            # Exportar cuadrícula y mapa de calor.
            analyzer.export_grid_csv(
                period_results,
                period_dir / "activity_grid.csv"
            )

            analyzer.generate_heatmap(
                period_results,
                period_dir / "activity_heatmap.png"
            )

            # Exportar agrupaciones.
            clusterer.export_csv(
                period_clusters,
                period_dir
            )

            clusterer.generate_image(
                period_clusters,
                period_dir / "activity_clusters.png"
            )

            clusterer.generate_intensity_map(
                period_results,
                period_clusters,
                period_dir / "activity_intensity_clusters.png"
            )

            # Guardar resultados para la comparación.
            comparison_data.append({
                "label": period["label"],
                "analysis_results": period_results,
                "cluster_results": period_clusters
            })

            print(
                "Muestras analizadas:",
                len(period["samples"])
            )

            print(
                "Agrupaciones encontradas:",
                len(period_clusters["clusters"])
            )

        print("\nAnalisis por franjas finalizado.")
        

        # --------------------------------------------------
        # Comparacion de periodos
        # --------------------------------------------------

        if comparison_data:

            print("\nComparando actividad entre periodos...")

            comparison_results = period_comparator.compare(
                comparison_data
            )

            period_comparator.export_csv(
                comparison_results
            )

            period_comparator.generate_maps(
                comparison_results
            )

            print("\nComparacion de periodos finalizada.")

    print("\nProcesamiento completo.")
    
    
    
