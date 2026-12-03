
class ActivityFilter:
    """
    Clasifica regiones de actividad según sus características
    espaciales.

    No identifica personas ni elimina regiones sospechosas.
    Conserva las regiones y agrega información de calidad.
    """

    def __init__(
        self,
        frame_width=640,
        frame_height=480,
        min_area=500,
        review_area_ratio=0.15,
        critical_area_ratio=0.30,
        max_width_ratio=0.90,
        max_height_ratio=0.90,
        border_margin=2
    ):

        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Las dimensiones deben ser positivas.")

        self.frame_width = frame_width
        self.frame_height = frame_height
        self.frame_area = frame_width * frame_height

        self.min_area = min_area
        self.review_area_ratio = review_area_ratio
        self.critical_area_ratio = critical_area_ratio

        self.max_width_ratio = max_width_ratio
        self.max_height_ratio = max_height_ratio
        self.border_margin = border_margin

    def evaluate_region(self, region):
        """Evalúa una región y agrega su clasificación."""

        result = region.copy()

        x, y, width, height = map(
            int,
            region["bounding_box"]
        )

        area = int(region["area"])

        area_ratio = area / self.frame_area
        width_ratio = width / self.frame_width
        height_ratio = height / self.frame_height

        aspect_ratio = (
            width / height if height > 0 else 0
        )

        # Comprobar si la región toca los bordes.
        touches_border = {
            "left": x <= self.border_margin,
            "top": y <= self.border_margin,
            "right": (
                x + width >=
                self.frame_width - self.border_margin
            ),
            "bottom": (
                y + height >=
                self.frame_height - self.border_margin
            )
        }

        border_count = sum(touches_border.values())

        status = "candidate"
        reasons = []

        # Área mínima.
        if area < self.min_area:
            status = "rejected"
            reasons.append("area_below_minimum")

        # Área excesivamente grande.
        if area_ratio >= self.critical_area_ratio:
            if status != "rejected":
                status = "suspicious"

            reasons.append("critical_area")

        elif area_ratio >= self.review_area_ratio:
            if status != "rejected":
                status = "suspicious"

            reasons.append("large_area")

        # Ancho excesivo.
        if width_ratio >= self.max_width_ratio:
            if status != "rejected":
                status = "suspicious"

            reasons.append("excessive_width")

        # Altura excesiva.
        if height_ratio >= self.max_height_ratio:
            if status != "rejected":
                status = "suspicious"

            reasons.append("excessive_height")

        # Contacto con tres o más bordes.
        if border_count >= 3:
            if status != "rejected":
                status = "suspicious"

            reasons.append("multiple_borders")

        result.update({
            "quality_status": status,
            "quality_reasons": reasons,
            "area_ratio": round(area_ratio, 5),
            "width_ratio": round(width_ratio, 5),
            "height_ratio": round(height_ratio, 5),
            "aspect_ratio": round(aspect_ratio, 5),
            "touches_border": touches_border
        })

        return result

    def filter_regions(self, regions):
        """Evalúa todas las regiones de una representación."""

        return [
            self.evaluate_region(region)
            for region in regions
        ]

    def filter_results(self, extraction_results):
        """
        Evalúa las representaciones individual y consolidada
        sin mezclarlas ni eliminar sus regiones.
        """

        return {
            "individual": self.filter_regions(
                extraction_results.get("individual", [])
            ),
            "consolidated": self.filter_regions(
                extraction_results.get("consolidated", [])
            )
        }

    def get_summary(self, filtered_results):
        """Cuenta las regiones según su clasificación."""

        summary = {}

        for representation, regions in filtered_results.items():

            counts = {
                "candidate": 0,
                "suspicious": 0,
                "rejected": 0
            }

            for region in regions:
                status = region.get(
                    "quality_status",
                    "candidate"
                )

                if status in counts:
                    counts[status] += 1

            summary[representation] = {
                **counts,
                "total": len(regions)
            }

        return summary
