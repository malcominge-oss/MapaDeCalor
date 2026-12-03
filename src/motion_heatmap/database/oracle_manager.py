import os
import json
import oracledb

from pathlib import Path
from dotenv import load_dotenv


class OracleDatabaseManager:

    def __init__(self):

        # Ruta de la raiz del proyecto
        project_root = Path(__file__).resolve().parents[3]

        # Ruta exacta del archivo .env
        env_path = project_root / ".env"

        # Cargar configuracion
        load_dotenv(dotenv_path=env_path, override=True)

        self.user = os.getenv("ORACLE_USER")
        self.password = os.getenv("ORACLE_PASSWORD")
        self.dsn = os.getenv("ORACLE_DSN")

        print("\nConfiguracion Oracle:")
        print("Archivo .env encontrado:", env_path.exists())
        print("Usuario:", self.user)
        print("DSN:", repr(self.dsn))
        print("Contrasena cargada:", bool(self.password))

        if not all([self.user, self.password, self.dsn]):
            raise ValueError(
                "Faltan datos de conexion en el archivo .env"
            )

    def get_connection(self):
        return oracledb.connect(
            user=self.user,
            password=self.password,
            dsn=self.dsn
        )

    def test_connection(self):
        try:
            with self.get_connection() as connection:
                with connection.cursor() as cursor:

                    cursor.execute("""
                        SELECT
                            SYS_CONTEXT('USERENV', 'SESSION_USER')
                        FROM DUAL
                    """)

                    username = cursor.fetchone()[0]

            print("Conexion con Oracle FreeSQL exitosa.")
            print("Usuario conectado:", username)

            return True

        except Exception as error:
            print("Error de conexion con Oracle:")
            print(error)

            return False

    def save_session(
        self,
        evolution_results,
        total_samples,
        total_periods,
        duration_seconds=None
    ):

        comparisons = evolution_results["comparisons"]
        sensitivity = evolution_results["sensitivity_threshold"]

        insert_session = """
            INSERT INTO MH_SESSIONS (
                DURATION_SECONDS,
                TOTAL_SAMPLES,
                TOTAL_PERIODS,
                SENSITIVITY_THRESHOLD
            )
            VALUES (
                :duration,
                :samples,
                :periods,
                :sensitivity
            )
            RETURNING SESSION_ID INTO :session_id
        """

        insert_evolution = """
            INSERT INTO MH_EVOLUTION (
                SESSION_ID,
                COMPARISON_INDEX,
                PREVIOUS_LABEL,
                CURRENT_LABEL,
                METRIC_TYPE,
                PREVIOUS_SAMPLES,
                CURRENT_SAMPLES,
                STATISTICS_JSON
            )
            VALUES (
                :session_id,
                :comparison_index,
                :previous_label,
                :current_label,
                :metric_type,
                :previous_samples,
                :current_samples,
                :statistics_json
            )
        """

        try:
            with self.get_connection() as connection:

                with connection.cursor() as cursor:

                    session_id_var = cursor.var(oracledb.NUMBER)

                    cursor.execute(
                        insert_session,
                        {
                            "duration": duration_seconds,
                            "samples": total_samples,
                            "periods": total_periods,
                            "sensitivity": sensitivity,
                            "session_id": session_id_var
                        }
                    )

                    session_id = int(session_id_var.getvalue()[0])

                    records = []

                    for comparison in comparisons:

                        common_data = {
                            "session_id": session_id,
                            "comparison_index":
                                comparison["comparison_index"],
                            "previous_label":
                                comparison["previous_label"],
                            "current_label":
                                comparison["current_label"],
                            "previous_samples":
                                comparison["previous_samples"],
                            "current_samples":
                                comparison["current_samples"]
                        }

                        for metric_type in ("accumulated", "average"):

                            statistics = comparison[metric_type][
                                "statistics"
                            ]

                            records.append({
                                **common_data,
                                "metric_type": metric_type,
                                "statistics_json": json.dumps(
                                    statistics,
                                    ensure_ascii=False
                                )
                            })

                    if records:
                        cursor.executemany(
                            insert_evolution,
                            records
                        )

                connection.commit()

            print("Resultados enviados correctamente a Oracle.")
            print("ID de sesion:", session_id)
            print("Registros de evolucion:", len(records))

            return session_id

        except Exception as error:
            print("Error al guardar los resultados en Oracle:")
            print(error)

            raise
