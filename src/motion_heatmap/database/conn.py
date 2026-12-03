import oracledb


conexion = oracledb.connect(
    user="MALCOMINGE_SCHEMA_SILO2",
    password="4JD8!Z92S408XJHQEGQBT1BXpQSGJB",
    dsn="tcps://db.freesql.com:2484/26ai_un3c1"
    )

cursor = conexion.cursor()
cursor.execute("SELECT * FROM DUAL")

conexion.commit()
cursor.close()
conexion.close()