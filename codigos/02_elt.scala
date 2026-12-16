/* =====================================================================================
 * 02_elt.scala - EJECUTA EL SCRIPT SPARK SQL DEL ELT Y VERIFICA LA BASE DE DATOS LOGICA
 * TIPO DE PREGUNTA : Creacion de base de datos logica (Transform del ELT)
 * EJECUCION        : spark-shell --master yarn --deploy-mode client --executor-memory 512m -i pc5/02_elt.scala
 *                    (nodo unico: spark-shell --master "local[*]" -i 02_elt.scala  con ELT_RAW_PATH y ELT_DB_LOCATION locales)
 * ===================================================================================== */
import scala.io.Source
spark.sparkContext.setLogLevel("ERROR")
def cfg(k: String, d: String): String = sys.props.get(k).orElse(sys.env.get(k)).getOrElse(d)
val SQL_FILE    = cfg("ELT_SQL", "pc5/02_elt_salud_san_martin.sql")
val RAW_PATH    = cfg("ELT_RAW_PATH", "hdfs://master:9000/pnda/salud/morbilidad_san_martin_2025/parquet/morbilidad_raw")
val DB_LOCATION = cfg("ELT_DB_LOCATION", "hdfs://master:9000/user/hive/warehouse/salud_san_martin.db")

val texto = Source.fromFile(SQL_FILE, "UTF-8").mkString.replace("${RAW_PATH}", RAW_PATH).replace("${DB_LOCATION}", DB_LOCATION)
val sentencias = texto.split("\n").filterNot(_.trim.startsWith("--")).mkString("\n").split(";").map(_.trim).filter(_.nonEmpty)
println(s"=== EJECUTANDO ${sentencias.length} sentencias de $SQL_FILE ===")
val t0 = System.nanoTime
sentencias.zipWithIndex.foreach { case (s, i) =>
  val ini = System.nanoTime
  spark.sql(s)
  println(f"[${i + 1}%2d/${sentencias.length}] ${s.split("\n")(0).take(80)}%-82s ${(System.nanoTime - ini) / 1e9}%6.1f s")
}
println(f"ELT completo en ${(System.nanoTime - t0) / 1e9}%.1f s")

println("\n=== VERIFICACION ===")
spark.sql("USE salud_san_martin")
spark.sql("DESCRIBE DATABASE EXTENDED salud_san_martin").show(false)
val tablas = spark.sql("SHOW TABLES").select("tableName").collect().map(_.getString(0)).sorted
tablas.foreach(t => println(f"   $t%-22s ${spark.table(t).count()}%10d filas"))
println("\nTipos de la tabla de hechos:"); spark.table("fact_morbilidad").printSchema()
println("Grupos de edad y edad media derivada (revise que ninguno quede NULL):")
spark.sql("SELECT * FROM dim_grupo_edad ORDER BY edad_media").show(30, false)
println("Capitulos CIE-10 presentes en el data mart:")
spark.sql("SELECT capitulo_cod, MAX(capitulo) capitulo, SUM(casos) casos, SUM(es_respiratorio) filas_resp FROM ml_morbilidad GROUP BY capitulo_cod ORDER BY casos DESC").show(25, false)
println("Muestra del data mart de ML:")
spark.sql("SELECT mes, es_mujer, ROUND(edad_media,2) edad_media, ROUND(latitud,4) lat, ROUND(longitud,4) lon, nivel_eess, ROUND(dist_km_capital,1) dist_km, es_sis, capitulo_cod, es_respiratorio, casos FROM ml_morbilidad LIMIT 8").show(false)
println(">>> Fin de la consulta 02 (ELT).")
