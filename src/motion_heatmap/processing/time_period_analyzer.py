
from datetime import datetime, timedelta


class TimePeriodAnalyzer:
    """
    Divide las muestras de una sesión en franjas horarias.

    Modo automático: intervalos alineados con el reloj.
    Modo manual: intervalos contados desde el inicio de la sesión.
    """

    def group_samples(
        self,
        samples,
        mode="automatic",
        interval_minutes=60
    ):

        if not samples:
            return []

        if mode not in ("automatic", "manual"):
            raise ValueError(
                "El modo debe ser automatic o manual."
            )

        if interval_minutes <= 0:
            raise ValueError(
                "La duración debe ser mayor que cero."
            )

        grouped = {}

        session_start = datetime.fromisoformat(
            samples[0]["timestamp"]
        )

        interval_seconds = interval_minutes * 60

        for sample in samples:

            timestamp = datetime.fromisoformat(
                sample["timestamp"]
            )

            if mode == "automatic":

                # Agrupar según el reloj.
                minutes = timestamp.hour * 60 + timestamp.minute

                period_index = minutes // interval_minutes

                period_start_minutes = (
                    period_index * interval_minutes
                )

                start_hour = period_start_minutes // 60
                start_minute = period_start_minutes % 60

                period_start = timestamp.replace(
                    hour=start_hour % 24,
                    minute=start_minute,
                    second=0,
                    microsecond=0
                )

                period_end = period_start + timedelta(
                    minutes=interval_minutes
                )

                label = (
                    f"{period_start.strftime('%Y-%m-%d %H:%M')}"
                    f" - {period_end.strftime('%H:%M')}"
                )

            else:

                # Agrupar desde el inicio de la sesión.
                elapsed = (
                    timestamp - session_start
                ).total_seconds()

                period_index = int(
                    elapsed // interval_seconds
                )

                period_start = session_start + timedelta(
                    seconds=period_index * interval_seconds
                )

                period_end = period_start + timedelta(
                    minutes=interval_minutes
                )

                label = (
                    f"Periodo {period_index + 1}: "
                    f"{period_start.strftime('%H:%M:%S')} - "
                    f"{period_end.strftime('%H:%M:%S')}"
                )

            if period_index not in grouped:

                grouped[period_index] = {
                    "label": label,
                    "samples": [],
                    "start": period_start,
                    "end": period_end
                }

            grouped[period_index]["samples"].append(sample)

        return [
            grouped[index]
            for index in sorted(grouped)
        ]
