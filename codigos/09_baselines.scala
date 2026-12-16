/* =====================================================================================
 * CONSULTA 09 - BASELINES (MODELOS TRIVIALES)
 * TIPO DE PREGUNTA : Referencia para interpretar las metricas
 * CONSULTA QUE RESPONDE: Cuanto mejoran los modelos de 04 a 07 frente a predecir siempre la clase mas frecuente o la media?
 * COLUMNAS USADAS  : ml_morbilidad: capitulo_cod, es_respiratorio, edad_media
 * EJECUCION        : spark-shell --master yarn --deploy-mode client --executor-memory 512m -i pc5/09_baselines.scala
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

titulo("BASELINES: modelos triviales para saber si las metricas de 04 a 07 aportan algo")
val datos = cargar().cache()
val Array(tr, te) = datos.randomSplit(Array(0.8, 0.2), SEMILLA)
val trN = tr.count().toDouble; val nTe = te.count().toDouble
println(f"Filas: ${datos.count()}  |  entrenamiento: ${trN.toLong}  |  prueba: ${nTe.toLong}")

titulo("CAPITULO (Random Forest y KNN): modelo trivial = predecir siempre la clase mas frecuente")
val dist = tr.groupBy("capitulo_grp").count().orderBy(desc("count")).collect().map(r => (r.getString(0), r.getLong(1)))
dist.foreach { case (c, n) => println(f"   $c%-8s ${100.0 * n / trN}%5.1f %% de las filas de entrenamiento") }
val mayor = dist.head._1
println(f"   Accuracy del modelo trivial (siempre '$mayor') en prueba = ${te.filter($"capitulo_grp" === mayor).count() / nTe}%.4f")

titulo("RESPIRATORIO SI/NO (SVM): modelo trivial = predecir siempre NO")
val tasa = te.agg(avg("es_respiratorio")).first().getDouble(0)
println(f"   Respiratorio = ${100 * tasa}%.1f %% de la prueba | modelo trivial: Accuracy = ${1 - tasa}%.4f y Recall de respiratorio = 0")

titulo("EDAD MEDIA (MLP): modelo trivial = predecir siempre la media de entrenamiento")
val mediaTr = tr.agg(avg("edad_media")).first().getDouble(0)
val r = te.agg(sqrt(avg(pow(col("edad_media") - lit(mediaTr), 2))), avg(abs(col("edad_media") - lit(mediaTr))), stddev_pop("edad_media")).first()
println(f"   Media de entrenamiento = $mediaTr%.2f anios | RMSE trivial = ${r.getDouble(0)}%.4f | MAE trivial = ${r.getDouble(1)}%.4f | desv. estandar de la edad = ${r.getDouble(2)}%.4f | R2 trivial = 0")
val pr = tr.groupBy("edad_media").count().collect().map(_.getLong(1) / trN)
println(f"   Log-loss del modelo trivial (distribucion de clases) = ${-pr.map(p => p * math.log(p)).sum}%.4f   (el MLP termino en 1.7355)")

println("\n>>> Fin de la consulta 09.")
