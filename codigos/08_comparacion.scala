/* =====================================================================================
 * CONSULTA 08 - TABLAS COMPARATIVAS Y CLUSTER VS NODO UNICO
 * TIPO DE PREGUNTA : Comparacion de modelos y de entornos
 * CONSULTA QUE RESPONDE: Cuales son las metricas de cada modelo y cuanto mejora el cluster respecto al nodo unico?
 * COLUMNAS USADAS  : Lee OUT_BASE/metricas (generado por los scripts 04 a 07)
 * EJECUCION        : spark-shell --master yarn --deploy-mode client --executor-memory 512m -i pc5/08_comparacion.scala
 *                    (nodo unico: ENTORNO=nodo_unico OUT_BASE=file:///home/master/resultados spark-shell --master "local[*]" -i 08_comparacion.scala)
 * ===================================================================================== */
// ===================== BLOQUE COMUN (configuracion, datos desde la base de datos, metricas, graficos) =====================
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature._
import org.apache.spark.ml.classification._
import org.apache.spark.ml.evaluation._
import spark.implicits._
java.util.Locale.setDefault(java.util.Locale.US)
spark.sparkContext.setLogLevel("ERROR")
def cfg(k: String, d: String): String = sys.props.get(k).orElse(sys.env.get(k)).getOrElse(d)
val ENTORNO  = cfg("ENTORNO", "cluster")                                   // cluster | nodo_unico
val OUT_BASE = cfg("OUT_BASE", "hdfs://master:9000/pnda/salud/resultados")  // en el nodo unico: file:///home/master/resultados
val DB = "salud_san_martin"; val SEMILLA = 42L
new java.io.File("salidas/graficos").mkdirs()
val T_INICIO = System.nanoTime
def seg(t0: Long): Double = (System.nanoTime - t0) / 1e9
def titulo(s: String): Unit = println("\n" + ("=" * 90) + "\n" + s + "\n" + ("=" * 90))

// Datos: SIEMPRE desde la base de datos logica creada por el ELT (tabla ml_morbilidad)
val NUM = Array("edad_media", "es_mujer", "latitud", "longitud", "dist_km_capital", "nivel_eess", "es_sis", "mes")
def cargar(): DataFrame = {
  val d = spark.table(DB + ".ml_morbilidad")
    .select((NUM.map(c => col(c).cast("double")) :+ col("capitulo_cod") :+ col("es_respiratorio").cast("double")): _*).na.drop()
  val top = d.groupBy("capitulo_cod").count().orderBy(desc("count")).limit(5).collect().map(_.getString(0))
  d.withColumn("capitulo_grp", when(col("capitulo_cod").isin(top: _*), col("capitulo_cod")).otherwise("OTROS"))
}
def evalClas(pred: DataFrame): Seq[Double] = {
  def m(n: String) = new MulticlassClassificationEvaluator().setLabelCol("label").setPredictionCol("prediction").setMetricName(n).evaluate(pred)
  Seq(m("accuracy"), m("weightedPrecision"), m("weightedRecall"), m("f1"))
}
def evalReg(pred: DataFrame, real: String, estimado: String): Seq[Double] = {
  def m(n: String) = new RegressionEvaluator().setLabelCol(real).setPredictionCol(estimado).setMetricName(n).evaluate(pred)
  Seq(m("rmse"), m("mse"), m("mae"), m("r2"))
}
// Guarda una linea: modelo|tipo|entorno|4 metricas|segundos de entrenamiento|segundos totales
def guardarMetricas(modelo: String, tipo: String, v: Seq[Double], segFit: Double): Unit = {
  val fila = (Seq(modelo, tipo, ENTORNO) ++ v.map(x => "%.6f".format(x)) ++ Seq("%.1f".format(segFit), "%.1f".format(seg(T_INICIO)))).mkString("|")
  Seq(fila).toDF("linea").coalesce(1).write.mode("overwrite").text(OUT_BASE + "/metricas/" + tipo + "_" + modelo + "_" + ENTORNO)
  println("METRICAS_GUARDADAS: " + fila)
}
// Grafico de lineas en SVG (se abre en el navegador / se inserta en Word)
def graficoSVG(tit: String, xLab: String, yLab: String, series: Seq[(String, Seq[(Double, Double)])], archivo: String): Unit = {
  def n1(d: Double) = "%.1f".format(d)
  def fmt(v: Double) = if (v.abs >= 100) "%.0f".format(v) else if (v.abs >= 1) "%.2f".format(v) else "%.4f".format(v)
  val W = 860; val H = 520; val ml = 90; val mr = 30; val mt = 50; val mb = 85
  val todos = series.flatMap(_._2); val xs = todos.map(_._1).distinct.sorted
  val xmin = xs.head; val xr = if (xs.last == xmin) 1.0 else xs.last - xmin
  val y0 = todos.map(_._2).min; val y1 = todos.map(_._2).max; val pad = if (y1 == y0) 1.0 else (y1 - y0) * 0.08
  val ymin = y0 - pad; val ymax = y1 + pad
  def px(x: Double) = ml + (x - xmin) / xr * (W - ml - mr)
  def py(y: Double) = H - mb - (y - ymin) / (ymax - ymin) * (H - mt - mb)
  val col6 = Seq("#1f77b4", "#d62728", "#2ca02c"); val sb = new StringBuilder
  sb.append("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" + W + "\" height=\"" + H + "\" font-family=\"Arial, sans-serif\">\n")
  sb.append("<rect width=\"" + W + "\" height=\"" + H + "\" fill=\"white\"/>\n<text x=\"" + (W / 2) + "\" y=\"28\" text-anchor=\"middle\" font-size=\"18\" font-weight=\"bold\">" + tit + "</text>\n")
  for (i <- 0 to 5) { val v = ymin + (ymax - ymin) * i / 5; val y = py(v)
    sb.append("<line x1=\"" + ml + "\" y1=\"" + n1(y) + "\" x2=\"" + (W - mr) + "\" y2=\"" + n1(y) + "\" stroke=\"#ddd\"/><text x=\"" + (ml - 8) + "\" y=\"" + n1(y + 4) + "\" text-anchor=\"end\" font-size=\"12\">" + fmt(v) + "</text>\n") }
  val xt = if (xs.size <= 20) xs else (0 to 6).map(i => xmin + xr * i / 6)
  xt.foreach { x => sb.append("<text x=\"" + n1(px(x)) + "\" y=\"" + (H - mb + 20) + "\" text-anchor=\"middle\" font-size=\"12\">" + (if (x == x.floor) x.toLong.toString else fmt(x)) + "</text>\n") }
  sb.append("<line x1=\"" + ml + "\" y1=\"" + (H - mb) + "\" x2=\"" + (W - mr) + "\" y2=\"" + (H - mb) + "\" stroke=\"#333\"/><line x1=\"" + ml + "\" y1=\"" + mt + "\" x2=\"" + ml + "\" y2=\"" + (H - mb) + "\" stroke=\"#333\"/>\n")
  sb.append("<text x=\"" + ((ml + W - mr) / 2) + "\" y=\"" + (H - mb + 45) + "\" text-anchor=\"middle\" font-size=\"14\">" + xLab + "</text>\n")
  sb.append("<text transform=\"translate(22," + ((mt + H - mb) / 2) + ") rotate(-90)\" text-anchor=\"middle\" font-size=\"14\">" + yLab + "</text>\n")
  series.zipWithIndex.foreach { case ((nom, pts), i) => val c = col6(i % 3)
    sb.append("<polyline points=\"" + pts.map { case (x, y) => n1(px(x)) + "," + n1(py(y)) }.mkString(" ") + "\" fill=\"none\" stroke=\"" + c + "\" stroke-width=\"2.2\"/>\n")
    if (pts.size <= 30) pts.foreach { case (x, y) => sb.append("<circle cx=\"" + n1(px(x)) + "\" cy=\"" + n1(py(y)) + "\" r=\"3.5\" fill=\"" + c + "\"/>\n") }
    val lx = ml + i * 230
    sb.append("<line x1=\"" + lx + "\" y1=\"" + (H - 18) + "\" x2=\"" + (lx + 28) + "\" y2=\"" + (H - 18) + "\" stroke=\"" + c + "\" stroke-width=\"3\"/><text x=\"" + (lx + 34) + "\" y=\"" + (H - 14) + "\" font-size=\"13\">" + nom + "</text>\n") }
  sb.append("</svg>\n"); java.nio.file.Files.write(java.nio.file.Paths.get(archivo), sb.toString.getBytes("UTF-8")); println("   Grafico guardado: " + archivo)
}
// ===================== FIN BLOQUE COMUN =====================

// No entrena: lee las metricas guardadas por los scripts 04 a 07 en OUT_BASE/metricas y arma las tablas
val filas = spark.read.text(OUT_BASE + "/metricas/*/part-*").as[String].collect().map(_.split("\\|")).filter(_.length == 9)
case class R(modelo: String, tipo: String, entorno: String, v: Array[Double], fit: Double, total: Double)
val rs = filas.map(a => R(a(0), a(1), a(2), a.slice(3, 7).map(_.toDouble), a(7).toDouble, a(8).toDouble))
val entornos = rs.map(_.entorno).distinct.sorted
println("Entornos con resultados: " + entornos.mkString(", ") + "  |  Modelos: " + rs.map(_.modelo).distinct.sorted.mkString(", "))
for (e <- entornos) {
  titulo("TABLA DE CLASIFICACION - entorno: " + e)
  println(f"${"Modelo"}%-14s ${"Accuracy"}%9s ${"Precision"}%10s ${"Recall"}%8s ${"F1"}%8s")
  rs.filter(r => r.entorno == e && r.tipo == "clasificacion").sortBy(_.modelo).foreach(r => println(f"${r.modelo}%-14s ${r.v(0)}%9.4f ${r.v(1)}%10.4f ${r.v(2)}%8.4f ${r.v(3)}%8.4f"))
  titulo("TABLA DE REGRESION - entorno: " + e)
  println(f"${"Modelo"}%-14s ${"RMSE"}%9s ${"MSE"}%10s ${"MAE"}%8s ${"R2"}%8s")
  rs.filter(r => r.entorno == e && r.tipo == "regresion").sortBy(_.modelo).foreach(r => println(f"${r.modelo}%-14s ${r.v(0)}%9.4f ${r.v(1)}%10.4f ${r.v(2)}%8.4f ${r.v(3)}%8.4f"))
}
if (entornos.length >= 2) {
  val A = if (entornos.contains("cluster")) "cluster" else entornos(0); val B = if (entornos.contains("nodo_unico")) "nodo_unico" else entornos(1)
  titulo("COMPARACION " + A + " vs " + B + " (speedup = tiempo de " + B + " / tiempo de " + A + ")")
  println(f"${"Modelo"}%-14s ${"fit " + A}%14s ${"fit " + B}%16s ${"speedup fit"}%12s ${"total " + A}%15s ${"total " + B}%17s ${"speedup total"}%14s")
  for (x <- rs.filter(_.entorno == A).sortBy(_.modelo); y <- rs.find(r => r.entorno == B && r.modelo == x.modelo))
    println(f"${x.modelo}%-14s ${x.fit}%14.1f ${y.fit}%16.1f ${y.fit / x.fit}%12.2f ${x.total}%15.1f ${y.total}%17.1f ${y.total / x.total}%14.2f")
  titulo("MISMAS METRICAS EN AMBOS ENTORNOS? (diferencia absoluta maxima entre " + A + " y " + B + ")")
  for (x <- rs.filter(_.entorno == A).sortBy(_.modelo); y <- rs.find(r => r.entorno == B && r.modelo == x.modelo))
    println(f"${x.modelo}%-14s ${x.v.zip(y.v).map { case (a, b) => (a - b).abs }.max}%.6f")
} else println("\nSolo hay un entorno: ejecute tambien los scripts en el otro entorno (ENTORNO=nodo_unico) para ver la comparacion.")

println("\n>>> Fin de la consulta 08.")
