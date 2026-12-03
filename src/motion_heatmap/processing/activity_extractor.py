
import cv2
import numpy as np


class ActivityExtractor:

    def __init__(self, min_area=500, merge_kernel_size=15):

        self.min_area = min_area

        self.merge_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (merge_kernel_size, merge_kernel_size)
        )

    def _extract_regions(self, source_mask, grouping_mask):

        height, width = source_mask.shape

        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                grouping_mask,
                connectivity=8
            )
        )

        activities = []

        for label in range(1, count):

            x = stats[label, cv2.CC_STAT_LEFT]
            y = stats[label, cv2.CC_STAT_TOP]
            w = stats[label, cv2.CC_STAT_WIDTH]
            h = stats[label, cv2.CC_STAT_HEIGHT]

            # Obtener exclusivamente los pixeles
            # pertenecientes a esta agrupacion.
            label_region = labels[y:y+h, x:x+w] == label

            original_region = source_mask[y:y+h, x:x+w]

            # Conservar solo la actividad original
            # que pertenece a la agrupacion.
            region_mask = cv2.bitwise_and(
                original_region,
                (label_region.astype(np.uint8) * 255)
            )

            area = cv2.countNonZero(region_mask)

            if area < self.min_area:
                continue

            moments = cv2.moments(
                region_mask,
                binaryImage=True
            )

            if moments["m00"] == 0:
                continue

            cx = int(x + moments["m10"] / moments["m00"])
            cy = int(y + moments["m01"] / moments["m00"])

            # Obtener los limites reales de la actividad,
            # sin incluir la expansion de la dilatacion.
            points = cv2.findNonZero(region_mask)

            if points is None:
                continue

            rx, ry, rw, rh = cv2.boundingRect(points)

            activities.append({
                "x": cx,
                "y": cy,
                "normalized_x": cx / (width - 1),
                "normalized_y": cy / (height - 1),
                "area": area,
                "bounding_box": (
                    x + rx,
                    y + ry,
                    rw,
                    rh
                )
            })

        return activities

    def extract_individual(self, mask):

        return self._extract_regions(
            mask,
            mask
        )

    def extract_consolidated(self, mask):

        grouping_mask = cv2.dilate(
            mask,
            self.merge_kernel,
            iterations=1
        )

        return self._extract_regions(
            mask,
            grouping_mask
        )

    def extract(self, mask):

        return {
            "individual": self.extract_individual(mask),
            "consolidated": self.extract_consolidated(mask)
        }
