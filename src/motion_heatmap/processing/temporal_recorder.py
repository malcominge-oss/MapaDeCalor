
import csv
import time

from datetime import datetime
from pathlib import Path


class TemporalRecorder:
    """
    Registra muestras espaciales con marcas de tiempo.

    No almacena imágenes ni identifica personas.
    Conserva coordenadas y métricas agregadas de las regiones,
    incluyendo su clasificación de calidad.
    """

    def __init__(self, sample_interval=0.2):

        if sample_interval <= 0:
            raise ValueError("El intervalo debe ser mayor que cero.")

        self.sample_interval = sample_interval

        self.start_time = None
        self.last_sample_time = None
        self.session_datetime = None

        self.samples = []
        self.sample_count = 0

    def start(self):
        """Inicia el registro temporal."""

        self.start_time = time.monotonic()
        self.last_sample_time = self.start_time

        self.session_datetime = (
            datetime.now().astimezone().isoformat(
                timespec="milliseconds"
            )
        )

        self.samples = []
        self.sample_count = 0

        print("Registrador temporal iniciado.")

    def should_sample(self):
        """Comprueba si corresponde registrar otra muestra."""

        if self.start_time is None:
            return False

        current_time = time.monotonic()

        return (
            current_time - self.last_sample_time
            >= self.sample_interval
        )

    def record(self, results):
        """
        Registra las regiones individuales y consolidadas.

        results debe contener:
        {
            "individual": [...],
            "consolidated": [...]
        }
        """

        if self.start_time is None:
            raise RuntimeError(
                "Primero debes iniciar el registrador."
            )

        current_time = time.monotonic()

        if (
            current_time - self.last_sample_time
            < self.sample_interval
        ):
            return False

        elapsed = current_time - self.start_time

        sample = {
            "sample_number": self.sample_count + 1,
            "elapsed_seconds": round(elapsed, 3),
            "timestamp": datetime.now().astimezone().isoformat(
                timespec="milliseconds"
            ),
            "representations": {}
        }

        for representation in (
            "individual",
            "consolidated"
        ):

            regions = results.get(representation, [])
            recorded_regions = []

            for index, region in enumerate(regions):

                recorded_regions.append({
                    "region_index": index,

                    "x": int(region["x"]),
                    "y": int(region["y"]),

                    "normalized_x": round(
                        float(region["normalized_x"]), 5
                    ),

                    "normalized_y": round(
                        float(region["normalized_y"]), 5
                    ),

                    "area": int(region["area"]),

                    "bounding_box": tuple(
                        int(value)
                        for value in region["bounding_box"]
                    ),

                    "quality_status": region.get(
                        "quality_status",
                        "not_evaluated"
                    ),

                    "quality_reasons": "|".join(
                        region.get("quality_reasons", [])
                    ),

                    "area_ratio": region.get(
                        "area_ratio", 0
                    ),

                    "width_ratio": region.get(
                        "width_ratio", 0
                    ),

                    "height_ratio": region.get(
                        "height_ratio", 0
                    ),

                    "aspect_ratio": region.get(
                        "aspect_ratio", 0
                    )
                })

            sample["representations"][representation] = {
                "region_count": len(recorded_regions),
                "regions": recorded_regions
            }

        self.samples.append(sample)

        self.sample_count += 1
        self.last_sample_time = current_time

        return True

    def get_summary(self):
        """Devuelve un resumen de la captura."""

        if not self.samples:
            return {
                "total_samples": 0,
                "duration_seconds": 0
            }

        duration = self.samples[-1]["elapsed_seconds"]

        return {
            "total_samples": self.sample_count,
            "duration_seconds": duration
        }

    def export_csv(self, output_path):
        """Exporta las muestras a un archivo CSV."""

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        columns = [
            "sample_number",
            "session_datetime",
            "timestamp",
            "elapsed_seconds",
            "representation",
            "region_count",
            "region_index",
            "x",
            "y",
            "normalized_x",
            "normalized_y",
            "area",
            "bounding_box",
            "quality_status",
            "quality_reasons",
            "area_ratio",
            "width_ratio",
            "height_ratio",
            "aspect_ratio"
        ]

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=columns
            )

            writer.writeheader()

            for sample in self.samples:

                for representation, data in (
                    sample["representations"].items()
                ):

                    regions = data["regions"]

                    # Registrar muestras sin actividad.
                    if not regions:

                        writer.writerow({
                            "sample_number": sample["sample_number"],
                            "session_datetime": self.session_datetime,
                            "timestamp": sample["timestamp"],
                            "elapsed_seconds": sample["elapsed_seconds"],
                            "representation": representation,
                            "region_count": 0
                        })

                    for region in regions:

                        writer.writerow({
                            "sample_number": sample["sample_number"],
                            "session_datetime": self.session_datetime,
                            "timestamp": sample["timestamp"],
                            "elapsed_seconds": sample["elapsed_seconds"],
                            "representation": representation,
                            "region_count": data["region_count"],
                            "region_index": region["region_index"],
                            "x": region["x"],
                            "y": region["y"],
                            "normalized_x": region["normalized_x"],
                            "normalized_y": region["normalized_y"],
                            "area": region["area"],
                            "bounding_box": region["bounding_box"],
                            "quality_status": region["quality_status"],
                            "quality_reasons": region["quality_reasons"],
                            "area_ratio": region["area_ratio"],
                            "width_ratio": region["width_ratio"],
                            "height_ratio": region["height_ratio"],
                            "aspect_ratio": region["aspect_ratio"]
                        })

        print(f"Datos exportados: {output_path}")
