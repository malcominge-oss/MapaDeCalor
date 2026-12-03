
import csv
from pathlib import Path

import cv2
import numpy as np


class TemporalAnalyzer:
    """
    Analiza la distribución espacial y temporal de la actividad.

    Utiliza regiones consolidadas para evitar duplicar actividad.
    No identifica ni sigue personas individualmente.
    """

    def __init__(
        self,
        grid_columns=20,
        grid_rows=15,
        max_match_distance=0.20
    ):

        self.grid_columns = grid_columns
        self.grid_rows = grid_rows
        self.max_match_distance = max_match_distance

    def _get_cell(self, x, y):
        """Obtiene la celda correspondiente a coordenadas normalizadas."""

        column = min(
            int(x * self.grid_columns),
            self.grid_columns - 1
        )

        row = min(
            int(y * self.grid_rows),
            self.grid_rows - 1
        )

        column = max(0, column)
        row = max(0, row)

        return row, column

    def _match_regions(self, previous, current):
        """
        Relaciona regiones consecutivas mediante proximidad espacial.

        Las correspondencias son aproximadas y no representan
        identidades ni trayectorias personales.
        """

        possible_matches = []

        for previous_index, old in enumerate(previous):

            for current_index, new in enumerate(current):

                dx = new["normalized_x"] - old["normalized_x"]
                dy = new["normalized_y"] - old["normalized_y"]

                distance = float(np.sqrt(dx**2 + dy**2))

                if distance <= self.max_match_distance:
                    possible_matches.append((
                        distance,
                        previous_index,
                        current_index
                    ))

        possible_matches.sort(key=lambda item: item[0])

        used_previous = set()
        used_current = set()
        matches = []

        for distance, old_index, new_index in possible_matches:

            if old_index in used_previous:
                continue

            if new_index in used_current:
                continue

            used_previous.add(old_index)
            used_current.add(new_index)

            matches.append({
                "distance": distance,
                "previous": previous[old_index],
                "current": current[new_index]
            })

        return matches

    def analyze(self, samples):
        """Genera la distribución de actividad de una sesión."""

        activity_grid = np.zeros(
            (self.grid_rows, self.grid_columns),
            dtype=np.float64
        )

        detection_grid = np.zeros(
            (self.grid_rows, self.grid_columns),
            dtype=np.int32
        )

        movement_grid = np.zeros(
            (self.grid_rows, self.grid_columns),
            dtype=np.float64
        )

        total_displacement = 0.0
        matched_pairs = 0

        previous_regions = []

        for sample in samples:

            regions = sample["representations"].get(
                "consolidated", {}
            ).get("regions", [])

            current_regions = []

            # Acumular actividad espacial.
            for region in regions:

                status = region.get(
                    "quality_status",
                    "candidate"
                )

                if status == "rejected":
                    continue

                weight = 0.5 if status == "suspicious" else 1.0

                x = float(region["normalized_x"])
                y = float(region["normalized_y"])

                row, column = self._get_cell(x, y)

                activity_grid[row, column] += weight
                detection_grid[row, column] += 1

                current_regions.append(region)

            # Comparar con la muestra anterior.
            matches = self._match_regions(
                previous_regions,
                current_regions
            )

            for match in matches:

                distance = match["distance"]

                old = match["previous"]
                new = match["current"]

                midpoint_x = (
                    old["normalized_x"] +
                    new["normalized_x"]
                ) / 2

                midpoint_y = (
                    old["normalized_y"] +
                    new["normalized_y"]
                ) / 2

                row, column = self._get_cell(
                    midpoint_x,
                    midpoint_y
                )

                movement_grid[row, column] += distance

                total_displacement += distance
                matched_pairs += 1

            previous_regions = current_regions

        return {
            "activity_grid": activity_grid,
            "detection_grid": detection_grid,
            "movement_grid": movement_grid,
            "total_displacement": total_displacement,
            "matched_pairs": matched_pairs,
            "grid_rows": self.grid_rows,
            "grid_columns": self.grid_columns
        }

    def export_grid_csv(self, results, output_path):
        """Exporta la cuadrícula de actividad a CSV."""

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "grid_row",
                "grid_column",
                "activity_score",
                "detections",
                "movement_score"
            ])

            for row in range(self.grid_rows):

                for column in range(self.grid_columns):

                    writer.writerow([
                        row,
                        column,
                        round(
                            results["activity_grid"][row, column],
                            4
                        ),
                        int(
                            results["detection_grid"][row, column]
                        ),
                        round(
                            results["movement_grid"][row, column],
                            5
                        )
                    ])

        print(f"Cuadricula exportada: {output_path}")

    def generate_heatmap(self, results, output_path):
        """Genera una imagen del mapa de calor."""

        grid = results["activity_grid"]

        normalized = cv2.normalize(
            grid,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        normalized = normalized.astype(np.uint8)

        enlarged = cv2.resize(
            normalized,
            (640, 480),
            interpolation=cv2.INTER_CUBIC
        )

        heatmap = cv2.applyColorMap(
            enlarged,
            cv2.COLORMAP_JET
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cv2.imwrite(str(output_path), heatmap)

        print(f"Mapa de calor generado: {output_path}")
