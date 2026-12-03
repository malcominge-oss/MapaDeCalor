
import csv
from pathlib import Path

import cv2
import numpy as np


class PeriodComparator:
    """
    Compara la actividad espacial entre diferentes periodos.

    Utiliza una escala de intensidad común para facilitar
    la comparación entre mapas.
    """

    def compare(self, periods):

        if not periods:
            raise ValueError("No existen periodos para comparar.")

        shape = periods[0]["analysis_results"]["activity_grid"].shape

        max_activity = 0.0

        for period in periods:

            grid = period["analysis_results"]["activity_grid"]

            if grid.shape != shape:
                raise ValueError(
                    "Las cuadrículas deben tener las mismas dimensiones."
                )

            max_activity = max(
                max_activity,
                float(np.max(grid))
            )

        if max_activity == 0:
            max_activity = 1.0

        results = []

        for index, period in enumerate(periods):

            grid = period["analysis_results"]["activity_grid"]

            normalized_grid = grid / max_activity

            cluster_count = len(
                period["cluster_results"]["clusters"]
            )

            results.append({
                "period_index": index + 1,
                "label": period["label"],
                "activity_grid": grid.copy(),
                "normalized_grid": normalized_grid,
                "total_activity": float(np.sum(grid)),
                "active_cells": int(np.count_nonzero(grid)),
                "peak_activity": float(np.max(grid)),
                "cluster_count": cluster_count
            })

        return {
            "periods": results,
            "max_activity": max_activity
        }

    def export_csv(self, comparison, output_dir="output/comparison"):

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        periods = comparison["periods"]

        # Resumen general de cada periodo.
        summary_path = output_dir / "period_summary.csv"

        with summary_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "period_index",
                "period",
                "total_activity",
                "active_cells",
                "peak_activity",
                "cluster_count"
            ])

            for period in periods:

                writer.writerow([
                    period["period_index"],
                    period["label"],
                    round(period["total_activity"], 4),
                    period["active_cells"],
                    round(period["peak_activity"], 4),
                    period["cluster_count"]
                ])

        # Comparación de cada celda entre periodos.
        grid_path = output_dir / "period_grid_comparison.csv"

        rows, columns = periods[0]["activity_grid"].shape

        with grid_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.writer(file)

            headers = ["grid_row", "grid_column"]

            for period in periods:
                headers.append(
                    f"period_{period['period_index']}_activity"
                )

            for period in periods:
                headers.append(
                    f"period_{period['period_index']}_normalized"
                )

            for index in range(1, len(periods)):
                headers.append(
                    f"difference_{index + 1}_minus_{index}"
                )

            writer.writerow(headers)

            for row in range(rows):
                for column in range(columns):

                    values = [row, column]

                    for period in periods:
                        values.append(
                            round(
                                float(
                                    period["activity_grid"][row, column]
                                ),
                                4
                            )
                        )

                    for period in periods:
                        values.append(
                            round(
                                float(
                                    period["normalized_grid"][row, column]
                                ),
                                4
                            )
                        )

                    for index in range(1, len(periods)):

                        difference = (
                            periods[index]["activity_grid"][row, column]
                            -
                            periods[index - 1]["activity_grid"][row, column]
                        )

                        values.append(round(float(difference), 4))

                    writer.writerow(values)

        print(f"Resumen comparativo: {summary_path}")
        print(f"Comparacion de cuadrículas: {grid_path}")

    def generate_maps(
        self,
        comparison,
        output_dir="output/comparison"
    ):

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for period in comparison["periods"]:

            normalized = period["normalized_grid"]

            image = np.clip(
                normalized * 255,
                0,
                255
            ).astype(np.uint8)

            enlarged = cv2.resize(
                image,
                (640, 480),
                interpolation=cv2.INTER_CUBIC
            )

            heatmap = cv2.applyColorMap(
                enlarged,
                cv2.COLORMAP_JET
            )

            output_path = (
                output_dir /
                f"period_{period['period_index']:03d}_common_scale.png"
            )

            cv2.imwrite(str(output_path), heatmap)

            print(f"Mapa comparativo: {output_path}")
