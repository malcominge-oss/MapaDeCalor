
import csv
from pathlib import Path

import cv2
import numpy as np


class ActivityEvolutionAnalyzer:
    """
    Analiza la evolucion de actividad entre periodos consecutivos.

    Compara dos metricas:
    - Actividad acumulada.
    - Actividad promedio por muestra.

    Genera clasificaciones por celda, estadisticas, CSV y mapas.
    """

    CATEGORIES = {
        0: "no_activity",
        1: "new_activity",
        2: "disappeared_activity",
        3: "increase",
        4: "decrease",
        5: "stable"
    }

    COLORS = {
        0: (230, 230, 230),  # Sin actividad: gris claro
        1: (0, 180, 0),      # Nueva: verde
        2: (0, 165, 255),    # Desaparecida: naranja
        3: (0, 0, 255),      # Aumento: rojo
        4: (255, 0, 0),      # Disminucion: azul
        5: (150, 150, 150)   # Estable: gris
    }

    def __init__(
        self,
        sensitivity_threshold=10.0,
        epsilon=1e-9
    ):

        if sensitivity_threshold < 0:
            raise ValueError(
                "La sensibilidad no puede ser negativa."
            )

        self.sensitivity_threshold = float(
            sensitivity_threshold
        )

        self.epsilon = float(epsilon)

    # --------------------------------------------------
    # Validacion de datos
    # --------------------------------------------------

    def _validate_grid(self, grid, name):

        grid = np.asarray(grid, dtype=np.float64)

        if grid.ndim != 2:
            raise ValueError(
                f"{name} debe ser una cuadrícula bidimensional."
            )

        if not np.all(np.isfinite(grid)):
            raise ValueError(
                f"{name} contiene valores no validos."
            )

        if np.any(grid < 0):
            raise ValueError(
                f"{name} contiene valores negativos."
            )

        return grid

    def _classify_pair(self, previous, current):
        """
        Clasifica cada celda comparando dos cuadrículas.

        Codigos:
        0 = sin actividad
        1 = actividad nueva
        2 = actividad desaparecida
        3 = aumento
        4 = disminucion
        5 = estable
        """

        if previous.shape != current.shape:
            raise ValueError(
                "Las cuadrículas deben tener las mismas dimensiones."
            )

        classification = np.zeros(
            previous.shape,
            dtype=np.uint8
        )

        difference = current - previous

        percentage = np.full(
            previous.shape,
            np.nan,
            dtype=np.float64
        )

        previous_active = previous > self.epsilon
        current_active = current > self.epsilon

        # Actividad nueva.
        new_activity = (
            ~previous_active & current_active
        )

        classification[new_activity] = 1

        # Actividad desaparecida.
        disappeared_activity = (
            previous_active & ~current_active
        )

        classification[disappeared_activity] = 2

        # Celdas con actividad en ambos periodos.
        both_active = (
            previous_active & current_active
        )

        percentage[both_active] = (
            difference[both_active]
            / previous[both_active]
        ) * 100.0

        increase = (
            both_active
            & (percentage >= self.sensitivity_threshold)
        )

        decrease = (
            both_active
            & (percentage <= -self.sensitivity_threshold)
        )

        stable = (
            both_active
            & ~increase
            & ~decrease
        )

        classification[increase] = 3
        classification[decrease] = 4
        classification[stable] = 5

        return {
            "classification": classification,
            "difference": difference,
            "percentage": percentage
        }

    # --------------------------------------------------
    # Estadisticas
    # --------------------------------------------------

    def calculate_statistics(self, classification):

        total_cells = classification.size

        statistics = {
            "total_cells": int(total_cells)
        }

        for code, name in self.CATEGORIES.items():

            count = int(
                np.count_nonzero(classification == code)
            )

            percentage = (
                (count / total_cells) * 100.0
                if total_cells > 0 else 0.0
            )

            statistics[f"{name}_cells"] = count

            statistics[f"{name}_percentage"] = round(
                percentage,
                4
            )

        return statistics

    # --------------------------------------------------
    # Comparacion de periodos consecutivos
    # --------------------------------------------------

    def compare_periods(self, periods):

        if len(periods) < 2:
            raise ValueError(
                "Se necesitan al menos dos periodos para comparar."
            )

        validated_periods = []

        expected_shape = None

        for index, period in enumerate(periods):

            analysis = period["analysis_results"]

            grid = self._validate_grid(
                analysis["activity_grid"],
                f"Cuadricula del periodo {index + 1}"
            )

            if expected_shape is None:
                expected_shape = grid.shape

            elif grid.shape != expected_shape:
                raise ValueError(
                    "Todos los periodos deben tener "
                    "cuadrículas del mismo tamaño."
                )

            sample_count = int(
                period["sample_count"]
            )

            if sample_count <= 0:
                raise ValueError(
                    f"El periodo {index + 1} no tiene muestras validas."
                )

            validated_periods.append({
                "label": period["label"],
                "grid": grid,
                "sample_count": sample_count
            })

        comparisons = []

        for index in range(len(validated_periods) - 1):

            previous = validated_periods[index]
            current = validated_periods[index + 1]

            previous_accumulated = previous["grid"]
            current_accumulated = current["grid"]

            previous_average = (
                previous_accumulated
                / previous["sample_count"]
            )

            current_average = (
                current_accumulated
                / current["sample_count"]
            )

            accumulated_result = self._classify_pair(
                previous_accumulated,
                current_accumulated
            )

            average_result = self._classify_pair(
                previous_average,
                current_average
            )

            comparisons.append({

                "comparison_index": index + 1,

                "previous_label": previous["label"],
                "current_label": current["label"],

                "previous_samples": previous["sample_count"],
                "current_samples": current["sample_count"],

                "accumulated": {
                    "previous_grid": previous_accumulated,
                    "current_grid": current_accumulated,
                    "result": accumulated_result,
                    "statistics": self.calculate_statistics(
                        accumulated_result["classification"]
                    )
                },

                "average": {
                    "previous_grid": previous_average,
                    "current_grid": current_average,
                    "result": average_result,
                    "statistics": self.calculate_statistics(
                        average_result["classification"]
                    )
                }

            })

        return {
            "sensitivity_threshold": self.sensitivity_threshold,
            "comparisons": comparisons
        }

    # --------------------------------------------------
    # Exportacion CSV
    # --------------------------------------------------

    def export_csv(
        self,
        evolution_results,
        output_dir="output/evolution"
    ):

        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        comparisons = evolution_results["comparisons"]

        # ----------------------------------------------
        # Resumen de evolucion
        # ----------------------------------------------

        summary_path = output_dir / "evolution_summary.csv"

        with summary_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "comparison",
                "previous_period",
                "current_period",
                "metric",
                "previous_samples",
                "current_samples",
                "previous_total",
                "current_total",
                "difference_total",
                "no_activity_cells",
                "new_activity_cells",
                "disappeared_activity_cells",
                "increase_cells",
                "decrease_cells",
                "stable_cells"
            ])

            for comparison in comparisons:

                for metric_name in ("accumulated", "average"):

                    metric = comparison[metric_name]

                    previous_grid = metric["previous_grid"]
                    current_grid = metric["current_grid"]

                    stats = metric["statistics"]

                    previous_total = float(
                        np.sum(previous_grid)
                    )

                    current_total = float(
                        np.sum(current_grid)
                    )

                    writer.writerow([
                        comparison["comparison_index"],
                        comparison["previous_label"],
                        comparison["current_label"],
                        metric_name,
                        comparison["previous_samples"],
                        comparison["current_samples"],
                        round(previous_total, 6),
                        round(current_total, 6),
                        round(current_total - previous_total, 6),
                        stats["no_activity_cells"],
                        stats["new_activity_cells"],
                        stats["disappeared_activity_cells"],
                        stats["increase_cells"],
                        stats["decrease_cells"],
                        stats["stable_cells"]
                    ])

        # ----------------------------------------------
        # Estadisticas por categoria
        # ----------------------------------------------

        statistics_path = (
            output_dir / "evolution_statistics.csv"
        )

        with statistics_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "comparison",
                "previous_period",
                "current_period",
                "metric",
                "category",
                "cell_count",
                "percentage"
            ])

            for comparison in comparisons:

                for metric_name in ("accumulated", "average"):

                    stats = comparison[metric_name]["statistics"]

                    for code, category in self.CATEGORIES.items():

                        writer.writerow([
                            comparison["comparison_index"],
                            comparison["previous_label"],
                            comparison["current_label"],
                            metric_name,
                            category,
                            stats[f"{category}_cells"],
                            stats[f"{category}_percentage"]
                        ])

        # ----------------------------------------------
        # Detalle de cada celda
        # ----------------------------------------------

        cells_path = output_dir / "evolution_cells.csv"

        with cells_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "comparison",
                "previous_period",
                "current_period",
                "grid_row",
                "grid_column",
                "previous_accumulated",
                "current_accumulated",
                "accumulated_difference",
                "accumulated_variation_percent",
                "accumulated_classification",
                "previous_average",
                "current_average",
                "average_difference",
                "average_variation_percent",
                "average_classification"
            ])

            for comparison in comparisons:

                accumulated = comparison["accumulated"]
                average = comparison["average"]

                accumulated_result = accumulated["result"]
                average_result = average["result"]

                rows, columns = (
                    accumulated["previous_grid"].shape
                )

                for row in range(rows):

                    for column in range(columns):

                        accumulated_code = int(
                            accumulated_result[
                                "classification"
                            ][row, column]
                        )

                        average_code = int(
                            average_result[
                                "classification"
                            ][row, column]
                        )

                        accumulated_percentage = (
                            accumulated_result["percentage"][row, column]
                        )

                        average_percentage = (
                            average_result["percentage"][row, column]
                        )

                        writer.writerow([
                            comparison["comparison_index"],
                            comparison["previous_label"],
                            comparison["current_label"],
                            row,
                            column,

                            round(
                                float(
                                    accumulated["previous_grid"][row, column]
                                ),
                                6
                            ),

                            round(
                                float(
                                    accumulated["current_grid"][row, column]
                                ),
                                6
                            ),

                            round(
                                float(
                                    accumulated_result["difference"][row, column]
                                ),
                                6
                            ),

                            (
                                round(float(accumulated_percentage), 4)
                                if np.isfinite(accumulated_percentage)
                                else ""
                            ),

                            self.CATEGORIES[accumulated_code],

                            round(
                                float(
                                    average["previous_grid"][row, column]
                                ),
                                8
                            ),

                            round(
                                float(
                                    average["current_grid"][row, column]
                                ),
                                8
                            ),

                            round(
                                float(
                                    average_result["difference"][row, column]
                                ),
                                8
                            ),

                            (
                                round(float(average_percentage), 4)
                                if np.isfinite(average_percentage)
                                else ""
                            ),

                            self.CATEGORIES[average_code]
                        ])

        print(f"Resumen de evolucion: {summary_path}")
        print(f"Estadisticas de evolucion: {statistics_path}")
        print(f"Detalle de celdas: {cells_path}")

    # --------------------------------------------------
    # Generacion de mapas
    # --------------------------------------------------

    def _create_classification_map(
        self,
        classification,
        output_path
    ):

        rows, columns = classification.shape

        image = np.zeros(
            (rows, columns, 3),
            dtype=np.uint8
        )

        for code, color in self.COLORS.items():

            image[classification == code] = color

        enlarged = cv2.resize(
            image,
            (640, 480),
            interpolation=cv2.INTER_NEAREST
        )

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        success = cv2.imwrite(
            str(output_path),
            enlarged
        )

        if not success:
            raise IOError(
                f"No se pudo guardar el mapa: {output_path}"
            )

        print(f"Mapa de evolucion: {output_path}")

    def generate_maps(
        self,
        evolution_results,
        output_dir="output/evolution"
    ):

        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for comparison in evolution_results["comparisons"]:

            index = comparison["comparison_index"]

            accumulated_classification = (
                comparison["accumulated"]["result"]["classification"]
            )

            average_classification = (
                comparison["average"]["result"]["classification"]
            )

            self._create_classification_map(
                accumulated_classification,
                output_dir / (
                    f"comparison_{index:03d}_accumulated.png"
                )
            )

            self._create_classification_map(
                average_classification,
                output_dir / (
                    f"comparison_{index:03d}_average.png"
                )
            )

    # --------------------------------------------------
    # Analisis completo
    # --------------------------------------------------

    def analyze_evolution(self, periods):

        results = self.compare_periods(periods)

        print("\nAnalisis de evolucion completado.")

        print(
            "Comparaciones realizadas:",
            len(results["comparisons"])
        )

        print(
            "Sensibilidad:",
            results["sensitivity_threshold"],
            "%"
        )

        return results
