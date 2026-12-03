
from src.motion_heatmap.database.oracle_manager import (
    OracleDatabaseManager
)

database = OracleDatabaseManager()

# Datos ficticios para comprobar la insercion
evolution_results = {
    "sensitivity_threshold": 10.0,

    "comparisons": [
        {
            "comparison_index": 1,
            "previous_label": "Periodo 1",
            "current_label": "Periodo 2",

            "previous_samples": 280,
            "current_samples": 274,

            "accumulated": {
                "statistics": {
                    "total_cells": 300,
                    "no_activity_cells": 180,
                    "new_activity_cells": 20,
                    "disappeared_activity_cells": 15,
                    "increase_cells": 35,
                    "decrease_cells": 25,
                    "stable_cells": 25
                }
            },

            "average": {
                "statistics": {
                    "total_cells": 300,
                    "no_activity_cells": 180,
                    "new_activity_cells": 18,
                    "disappeared_activity_cells": 16,
                    "increase_cells": 30,
                    "decrease_cells": 28,
                    "stable_cells": 28
                }
            }
        }
    ]
}

try:
    session_id = database.save_session(
        evolution_results=evolution_results,
        total_samples=554,
        total_periods=2,
        duration_seconds=120.5
    )

    print("\nPrueba de insercion completada.")
    print("ID de sesion:", session_id)

except Exception as error:
    print("\nLa prueba de insercion fallo:")
    print(error)
