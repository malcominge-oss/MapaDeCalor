
import csv
from pathlib import Path

import cv2
import numpy as np
from sklearn.cluster import DBSCAN


class ActivityClusterer:
    """
    Agrupa celdas con actividad espacial mediante DBSCAN.

    No identifica personas ni genera trayectorias individuales.
    """

    def __init__(
        self,
        eps=1.5,
        min_samples=3,
        min_detections=1
    ):
        self.eps = eps
        self.min_samples = min_samples
        self.min_detections = min_detections

    def cluster(self, analysis_results):

        activity = analysis_results["activity_grid"]
        detections = analysis_results["detection_grid"]

        rows, columns = activity.shape

        labels_grid = np.full(
            (rows, columns),
            -2,
            dtype=np.int32
        )

        coordinates = []

        # Obtener las celdas que contienen actividad.
        for row in range(rows):
            for column in range(columns):

                if (
                    detections[row, column] >= self.min_detections
                    and activity[row, column] > 0
                ):
                    coordinates.append([column, row])

        if not coordinates:
            return {
                "labels_grid": labels_grid,
                "clusters": [],
                "active_cells": 0,
                "noise_cells": 0
            }

        coordinates = np.array(coordinates)

        # Aplicar DBSCAN.
        model = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples
        )

        labels = model.fit_predict(coordinates)

        clusters = {}

        for index, label in enumerate(labels):

            column, row = coordinates[index]

            labels_grid[row, column] = label

            if label == -1:
                continue

            if label not in clusters:
                clusters[label] = {
                    "coordinates": [],
                    "total_activity": 0.0,
                    "total_detections": 0
                }

            clusters[label]["coordinates"].append(
                [int(column), int(row)]
            )

            clusters[label]["total_activity"] += float(
                activity[row, column]
            )

            clusters[label]["total_detections"] += int(
                detections[row, column]
            )

        # Calcular estadísticas de cada agrupación.
        cluster_summaries = []

        for label, data in clusters.items():

            points = np.array(data["coordinates"])

            center_x = float(np.mean(points[:, 0]))
            center_y = float(np.mean(points[:, 1]))

            cluster_summaries.append({
                "cluster_id": int(label),
                "cell_count": len(points),
                "total_activity": round(
                    data["total_activity"], 4
                ),
                "total_detections": data["total_detections"],
                "center_column": round(center_x, 2),
                "center_row": round(center_y, 2),
                "normalized_x": round(
                    center_x / max(columns - 1, 1), 4
                ),
                "normalized_y": round(
                    center_y / max(rows - 1, 1), 4
                )
            })

        return {
            "labels_grid": labels_grid,
            "clusters": cluster_summaries,
            "active_cells": len(coordinates),
            "noise_cells": int(np.sum(labels == -1)),
            "eps": self.eps,
            "min_samples": self.min_samples
        }

    def export_csv(self, results, output_dir="output"):

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Exportar agrupaciones.
        summary_path = output_dir / "cluster_summary.csv"

        with summary_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            if results["clusters"]:
                writer = csv.DictWriter(
                    file,
                    fieldnames=list(results["clusters"][0].keys())
                )
                writer.writeheader()
                writer.writerows(results["clusters"])
            else:
                writer = csv.writer(file)
                writer.writerow(["cluster_id", "cell_count"])

        # Exportar clasificación de cada celda.
        cells_path = output_dir / "cluster_grid.csv"

        with cells_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "grid_row",
                "grid_column",
                "cluster_id"
            ])

            labels = results["labels_grid"]

            for row in range(labels.shape[0]):
                for column in range(labels.shape[1]):

                    writer.writerow([
                        row,
                        column,
                        int(labels[row, column])
                    ])

        print(f"Resumen de clusters: {summary_path}")
        print(f"Clasificacion de celdas: {cells_path}")

    def generate_image(self, results, output_path="output/activity_clusters.png"):

        labels = results["labels_grid"]

        rows, columns = labels.shape

        image = np.zeros(
            (rows, columns, 3),
            dtype=np.uint8
        )

        palette = [
            (0, 0, 255),
            (0, 200, 0),
            (255, 100, 0),
            (255, 0, 255),
            (0, 255, 255),
            (255, 255, 0),
            (150, 0, 255),
            (0, 150, 255)
        ]

        for row in range(rows):
            for column in range(columns):

                label = labels[row, column]

                if label == -2:
                    continue

                elif label == -1:
                    image[row, column] = (90, 90, 90)

                else:
                    image[row, column] = palette[
                        label % len(palette)
                    ]

        image = cv2.resize(
            image,
            (640, 480),
            interpolation=cv2.INTER_NEAREST
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cv2.imwrite(str(output_path), image)

        print(f"Mapa de agrupaciones: {output_path}")


    def generate_intensity_map(
        self,
        analysis_results,
        cluster_results,
        output_path="output/activity_intensity_clusters.png"
    ):
        """
        Combina las agrupaciones DBSCAN con la intensidad
        de actividad de cada celda.
        """

        activity = analysis_results["activity_grid"]
        labels = cluster_results["labels_grid"]

        rows, columns = activity.shape

        image = np.zeros(
            (rows, columns, 3),
            dtype=np.uint8
        )

        palette = [
            (0, 0, 255),
            (0, 200, 0),
            (255, 100, 0),
            (255, 0, 255),
            (0, 255, 255),
            (255, 255, 0),
            (150, 0, 255),
            (0, 150, 255)
        ]

        max_activity = float(np.max(activity))

        if max_activity == 0:
            max_activity = 1

        for row in range(rows):
            for column in range(columns):

                label = labels[row, column]

                if label == -2:
                    continue

                if label == -1:
                    image[row, column] = (90, 90, 90)
                    continue

                intensity = (
                    activity[row, column] / max_activity
                )

                intensity = max(0.15, min(intensity, 1.0))

                base_color = np.array(
                    palette[label % len(palette)],
                    dtype=np.float64
                )

                image[row, column] = (
                    base_color * intensity
                ).astype(np.uint8)

        image = cv2.resize(
            image,
            (640, 480),
            interpolation=cv2.INTER_NEAREST
        )

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cv2.imwrite(str(output_path), image)

        print(f"Mapa combinado generado: {output_path}")
