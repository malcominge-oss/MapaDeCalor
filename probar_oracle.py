from src.motion_heatmap.database.oracle_manager import (
    OracleDatabaseManager
)

database = OracleDatabaseManager()
database.test_connection()