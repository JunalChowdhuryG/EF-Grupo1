/* =====================================================================================
 * CONSULTA 01 - WEB SCRAPING AUTOMATIZADO CON SPARK (PNDA -> HDFS -> Parquet)
 * TIPO DE PREGUNTA : Extraccion y carga automatizada (E y L del proceso ELT)
 * QUE HACE         : identifica los recursos del dataset en la pagina de la PNDA, los descarga
 *                    en paralelo desde los ejecutores de Spark directamente a HDFS (sin descarga
 *                    manual), y carga el CSV como Parquet en la zona raw. Deja una bitacora.
 * DATASET          : Casos de morbilidad registrados en establecimientos de salud de la region
 *                    San Martin 2025 - GORE San Martin (PNDA)
 * EJECUCION        : spark-shell --master yarn --deploy-mode client -i 01_scraping_pnda.scala
 *                    (nodo unico: spark-shell --master "local[*]" -i 01_scraping_pnda.scala)
 * CONFIGURACION    : variables de entorno o -D (en Windows edite los valores por defecto abajo)
 * ===================================================================================== */
import org.apache.spark.sql.functions._
import org.apache.hadoop.conf.Configuration
import org.apache.hadoop.fs.{FileSystem, Path}
import java.net.{URL, HttpURLConnection}
import java.security.MessageDigest
import spark.implicits._
spark.sparkContext.setLogLevel("ERROR")

def cfg(k: String, d: String): String = sys.props.get(k).orElse(sys.env.get(k)).getOrElse(d)
val PAGE_URL = cfg("PNDA_PAGE_URL", "https://www.datosabiertos.gob.pe/dataset/casos-de-morbilidad-registrados-en-establecimientos-de-salud-de-la-regi%C3%B3n-san-mart%C3%ADn-2025")
val FILE_URL = cfg("PNDA_FILE_URL", "https://www.datosabiertos.gob.pe/sites/default/files/morbilidad-2025.csv")
val META_URL = cfg("PNDA_META_URL", "https://www.datosabiertos.gob.pe/sites/default/files/Metadatos_morbilidad_2025.docx")
val BASE     = cfg("PNDA_HDFS_BASE", "hdfs:///pnda/salud/morbilidad_san_martin_2025")
val UA       = "CC531-Spark-Scraper/1.0 (curso Analisis de Macrodatos; uso academico)"

// Funciones que se ejecutan en el driver y en los ejecutores (no capturan estado del shell)
object PNDA extends Serializable {
  def abrir(url: String, ua: String): HttpURLConnection = {
    val c = new URL(url).openConnection().asInstanceOf[HttpURLConnection]
    c.setRequestProperty("User-Agent", ua); c.setConnectTimeout(20000); c.setReadTimeout(60000); c.setInstanceFollowRedirects(true); c
  }
  def texto(url: String, ua: String): String = {
    val s = scala.io.Source.fromInputStream(abrir(url, ua).getInputStream, "UTF-8"); try s.mkString finally s.close()
  }
  // Verificacion simplificada de robots.txt (regla "User-agent: *"; no interpreta comodines)
  def robotsPermite(url: String, ua: String): (Boolean, String) = try {
    val u = new URL(url)
    val lineas = texto(u.getProtocol + "://" + u.getAuthority + "/robots.txt", ua).split("\n").map(_.trim)
    var aplica = false; var reglas = List[String]()
    lineas.foreach { l => val b = l.toLowerCase
      if (b.startsWith("user-agent:")) aplica = l.substring(11).trim == "*"
      else if (aplica && b.startsWith("disallow:")) { val p = l.substring(9).trim; if (p.nonEmpty) reglas ::= p } }
    reglas.find(p => u.getPath.startsWith(p)) match {
      case Some(p) => (false, s"BLOQUEADO por 'Disallow: $p'")
      case None    => (true, s"permitido (${reglas.size} reglas Disallow para '*')")
    }
  } catch { case e: Exception => (true, "robots.txt no disponible: " + e.getMessage) }
  // Descarga en streaming a cualquier sistema de archivos de Hadoop (hdfs://, file://). Reintenta 3 veces.
  def descargar(url: String, destino: String, ua: String): (Long, Int, Long, String, String) = {
    var ultimo = ""
    for (intento <- 1 to 3) {
      val t0 = System.currentTimeMillis
      try {
        val c = abrir(url, ua); val http = c.getResponseCode
        if (http != 200) throw new RuntimeException("HTTP " + http)
        val dst = new Path(destino); val fs = dst.getFileSystem(new Configuration()); val tmp = new Path(destino + ".part")
        val in = c.getInputStream; val out = fs.create(tmp, true)
        val md = MessageDigest.getInstance("SHA-256"); val buf = new Array[Byte](1 << 16); var total = 0L; var n = in.read(buf)
        while (n >= 0) { out.write(buf, 0, n); md.update(buf, 0, n); total += n; n = in.read(buf) }
        out.close(); in.close()
        if (fs.exists(dst)) fs.delete(dst, false)
        fs.rename(tmp, dst)
        return (total, http, System.currentTimeMillis - t0, md.digest().map("%02x".format(_)).mkString, "")
      } catch { case e: Exception => ultimo = e.getMessage; Thread.sleep(1000L * intento) }
    }
    (0L, -1, 0L, "", ultimo)
  }
}

def ejecutar(): org.apache.spark.sql.DataFrame = {
  println("=== PASO 0. Verificacion de robots.txt ===")
  val (permitido, motivo) = PNDA.robotsPermite(FILE_URL, UA); println(s"   $FILE_URL -> $motivo")
  if (!permitido) { println("   Extraccion cancelada. Consulte al docente antes de continuar."); return null }

  println("\n=== PASO 1. Identificar recursos en la pagina del dataset ===")
  val patron = """(?i)href\s*=\s*["']([^"']+\.(?:csv|xlsx?|docx?|json|zip))(?:\?[^"']*)?["']""".r
  val enPagina: Seq[String] = try {
    val html = PNDA.texto(PAGE_URL, UA)
    patron.findAllMatchIn(html).map(m => new URL(new URL(PAGE_URL), m.group(1)).toString).toSeq
  } catch { case e: Exception => println("   No se pudo leer la pagina (" + e.getMessage + "); se usan las URL configuradas"); Seq() }
  val recursos = (enPagina.map(u => (u, "pagina")) ++ Seq((FILE_URL, "configurado"), (META_URL, "configurado")))
    .groupBy(_._1).map { case (u, xs) => (u, xs.map(_._2).distinct.mkString("+")) }.toSeq
    .map { case (u, o) => (u, u.split("/").last, u.split("\\.").last.toLowerCase, o) }
    .toDF("url", "nombre", "formato", "origen").filter($"formato".isin("csv", "docx")).orderBy("nombre").cache()
  recursos.show(false)

  println("=== PASO 2. EXTRACT: descarga distribuida (cada particion descarga a HDFS) ===")
  val base = BASE; val ua = UA
  val filas = recursos.select("url", "nombre").as[(String, String)].rdd.repartition(math.max(1, recursos.count().toInt))
    .map { case (url, nombre) => val d = s"$base/raw/$nombre"; (url, nombre, d) -> PNDA.descargar(url, d, ua) }.collect()
  val bitacora = filas.map { case ((url, nombre, destino), (bytes, http, ms, sha, err)) => (url, nombre, destino, bytes, http, ms, sha, err) }
    .toSeq.toDF("url", "nombre", "destino", "bytes", "http", "ms", "sha256", "error").withColumn("fecha_extraccion", current_timestamp())
  bitacora.write.mode("overwrite").parquet(BASE + "/bitacora_extraccion")
  bitacora.select("nombre", "bytes", "http", "ms", "error").show(false)

  println("=== PASO 3. LOAD: CSV en HDFS -> Parquet (zona raw, sin transformar) ===")
  val csv = filas.collectFirst { case ((_, n, d), (b, _, _, _, _)) if n.toLowerCase.endsWith(".csv") && b > 0 => (n, d) }
  if (csv.isEmpty) { println("   No se descargo ningun CSV."); return null }
  val raw = spark.read.option("header", "true").option("quote", "\"").option("escape", "\"").option("encoding", "UTF-8").csv(csv.get._2)
    .withColumn("_fuente_url", lit(FILE_URL)).withColumn("_archivo", lit(csv.get._1)).withColumn("_extraido_en", current_timestamp())
  raw.write.mode("overwrite").parquet(BASE + "/parquet/morbilidad_raw")
  val leido = spark.read.parquet(BASE + "/parquet/morbilidad_raw")
  println(s"   Filas en Parquet: ${leido.count()}  |  Columnas (con 3 de trazabilidad): ${leido.columns.length}")
  println("   Meses presentes: " + leido.groupBy("MES").count().orderBy(col("MES").cast("int")).collect().map(r => r.getString(0) + ":" + r.getLong(1)).mkString("  "))
  val malCod = leido.filter(concat_ws("|", leido.columns.map(col): _*).rlike("\u00C3|\uFFFD")).count()
  println(s"   Filas con posible error de codificacion (caracter A-tilde o U+FFFD): $malCod")
  leido.select("PK_REGISTRO", "NOMBRE_ESTABLECIMIENTO", "GRUPO_EDAD", "DIAGNOSTICO", "Casos").show(5, false)

  println("=== EVIDENCIA: contenido almacenado ===")
  val fs = new Path(BASE).getFileSystem(spark.sparkContext.hadoopConfiguration)
  val it = fs.listFiles(new Path(BASE), true)
  while (it.hasNext) { val f = it.next(); if (!f.getPath.getName.startsWith("_") && !f.getPath.getName.startsWith(".")) println(f"   ${f.getLen}%12d  ${f.getPath}") }
  leido
}
val morbilidad_raw = ejecutar()
println("\n>>> Fin de la consulta 01 (scraping).")
