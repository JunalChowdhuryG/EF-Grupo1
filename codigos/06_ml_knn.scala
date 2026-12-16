/* =====================================================================================
 * CONSULTA 06 - CLASIFICACION - KNN
 * TIPO DE PREGUNTA : Clasificacion multiclase (vecinos mas cercanos, implementado a mano)
 * CONSULTA QUE RESPONDE: Se puede predecir el capitulo CIE-10 por similitud con atenciones parecidas (k vecinos)?
 * COLUMNAS USADAS  : ml_morbilidad: edad_media, es_mujer, latitud, longitud, dist_km_capital, nivel_eess, es_sis, mes -> capitulo_grp
 * EJECUCION        : spark-shell --master yarn --deploy-mode client --executor-memory 512m -i pc5/06_ml_knn.scala
 *                    (nodo unico: ENTORNO=nodo_unico OUT_BASE=file:///home/master/resultados spark-shell --master "local[*]" -i 06_ml_knn.scala)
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

titulo("DATOS: se leen de salud_san_martin.ml_morbilidad (base de datos logica creada por el ELT)")
val datos = cargar().cache(); println("Filas: " + datos.count())
val Array(tr0, te0) = datos.randomSplit(Array(0.8, 0.2), SEMILLA)
val indexer = new StringIndexer().setInputCol("capitulo_grp").setOutputCol("label").fit(tr0)
val asm = new VectorAssembler().setInputCols(NUM).setOutputCol("features_raw")
val esc = new StandardScaler().setInputCol("features_raw").setOutputCol("features").setWithMean(true).setWithStd(true).fit(asm.transform(indexer.transform(tr0)))
def prep(d: DataFrame) = esc.transform(asm.transform(indexer.transform(d)))
val NTR = cfg("KNN_TRAIN", "30000").toInt; val NTE = cfg("KNN_TEST", "10000").toInt
val trM = prep(tr0).select("features", "label").orderBy(rand(SEMILLA)).limit(NTR).collect()
val teM = prep(te0).select("features", "label").orderBy(rand(SEMILLA)).limit(NTE).cache()
println("KNN de fuerza bruta distribuida: " + trM.length + " puntos de entrenamiento (difundidos) x " + teM.count() + " puntos de prueba")

titulo("ENTRENAMIENTO/PREDICCION: KNN (no existe en Spark MLlib: implementado con broadcast + distancias por particion)")
val ks = Array(1, 3, 5, 7, 9, 11, 15); val K = 7
val bc = spark.sparkContext.broadcast((trM.map(_.getAs[org.apache.spark.ml.linalg.Vector](0).toArray), trM.map(_.getDouble(1)), indexer.labels.length, ks))
val t0 = System.nanoTime
val res = teM.rdd.map { r =>
  val x = r.getAs[org.apache.spark.ml.linalg.Vector](0).toArray; val (tf, tl, nClases, kk) = bc.value; val kMax = kk.max
  val bd = Array.fill(kMax)(Double.MaxValue); val bl = new Array[Double](kMax)
  var i = 0
  while (i < tf.length) {
    var s = 0.0; var j = 0; val t = tf(i)
    while (j < x.length) { val dif = x(j) - t(j); s += dif * dif; j += 1 }
    if (s < bd(kMax - 1)) { var p = kMax - 1; while (p > 0 && bd(p - 1) > s) { bd(p) = bd(p - 1); bl(p) = bl(p - 1); p -= 1 }; bd(p) = s; bl(p) = tl(i) }
    i += 1 }
  val preds = kk.map { k => val v = new Array[Int](nClases); var q = 0; while (q < k) { v(bl(q).toInt) += 1; q += 1 }
    var mejor = bl(0).toInt; var c = 0; while (c < nClases) { if (v(c) > v(mejor)) mejor = c; c += 1 }; mejor.toDouble }
  (r.getDouble(1), preds) }.collect()
val segFit = seg(t0); println("TIEMPO_FIT: " + "%.1f".format(segFit) + " s  (calculo de distancias)")
val pred = res.map { case (l, p) => (l, p(ks.indexOf(K))) }.toSeq.toDF("label", "prediction"); val m = evalClas(pred)
println(f"k=$K  Accuracy=${m(0)}%.4f  Precision=${m(1)}%.4f  Recall=${m(2)}%.4f  F1=${m(3)}%.4f")

titulo("GRAFICA DE PERDIDA: error (1 - accuracy) segun k")
val curva = ks.zipWithIndex.map { case (k, i) => val e = 1 - res.count { case (l, p) => p(i) == l }.toDouble / res.length; println(f"   k=$k%2d  error_prueba=$e%.4f"); (k.toDouble, e) }.toSeq
graficoSVG("KNN: error vs k", "k (vecinos)", "Error (1 - accuracy)", Seq(("Prueba", curva)), "salidas/graficos/knn_perdida.svg")

titulo("EJEMPLOS DE PRUEBA")
new IndexToString().setInputCol("prediction").setOutputCol("capitulo_predicho").setLabels(indexer.labels).transform(pred.withColumn("real", col("label"))).select("real", "capitulo_predicho").show(8, false)
guardarMetricas("KNN", "clasificacion", m, segFit)

println("\n>>> Fin de la consulta 06.")
