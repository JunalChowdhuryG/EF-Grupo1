-- =====================================================================================
-- 02_elt_salud_san_martin.sql  -  ELT con Spark SQL
-- Crea la base de datos logica SALUD_SAN_MARTIN: metadatos en el Hive Metastore, datos fisicos en HDFS (Parquet).
-- E (Extract) y L (Load a la zona raw) los hizo 01_scraping_pnda.scala. Aqui: L hacia tablas y T (Transform).
-- Los marcadores ${RAW_PATH} y ${DB_LOCATION} los reemplaza 02_elt.scala.
-- =====================================================================================

-- 1. BASE DE DATOS LOGICA ------------------------------------------------------------
DROP DATABASE IF EXISTS salud_san_martin CASCADE;
CREATE DATABASE salud_san_martin COMMENT 'Morbilidad en establecimientos de salud de San Martin 2025 (PNDA)' LOCATION '${DB_LOCATION}';
USE salud_san_martin;

-- 2. LOAD: tabla externa sobre el Parquet crudo (no copia datos; todas las columnas son texto) -----
CREATE TABLE stg_morbilidad_raw USING PARQUET LOCATION '${RAW_PATH}';

-- 3. TRANSFORM: dimensiones (modelo en estrella) ---------------------------------------
-- 3.1 Establecimiento: una fila por establecimiento; coordenadas validas dentro de Peru; nivel numerico (I-4 -> 1.4)
CREATE TABLE dim_establecimiento USING PARQUET AS
SELECT id_establecimiento, nombre_establecimiento, categoria_eess, red, microred, ubigeo, departamento, provincia, distrito, latitud, longitud,
       (CASE WHEN categoria_eess LIKE 'III-%' THEN 3 WHEN categoria_eess LIKE 'II-%' THEN 2 WHEN categoria_eess LIKE 'I-%' THEN 1 END)
       + COALESCE(CAST(regexp_extract(categoria_eess, '-([0-9])', 1) AS DOUBLE), 0) / 10.0 AS nivel_eess
FROM (SELECT CODIGO_UNICO AS id_establecimiento,
             MAX(UPPER(TRIM(NOMBRE_ESTABLECIMIENTO))) AS nombre_establecimiento,
             MAX(UPPER(TRIM(CATEGORIA_EESS))) AS categoria_eess,
             MAX(RED) AS red, MAX(MICRORED) AS microred, MAX(UBIGEO) AS ubigeo,
             MAX(DEPARTAMENTO) AS departamento, MAX(PROVINCIA) AS provincia, MAX(DISTRITO) AS distrito,
             AVG(CASE WHEN CAST(LATITUD AS DOUBLE) BETWEEN -19 AND 0.5 THEN CAST(LATITUD AS DOUBLE) END) AS latitud,
             AVG(CASE WHEN CAST(LONGITUD AS DOUBLE) BETWEEN -82 AND -68 THEN CAST(LONGITUD AS DOUBLE) END) AS longitud
      FROM stg_morbilidad_raw WHERE CODIGO_UNICO IS NOT NULL GROUP BY CODIGO_UNICO) e;

-- 3.2 Diagnostico: codigo CIE-10 y capitulo (numero romano extraido del texto)
CREATE TABLE dim_diagnostico USING PARQUET AS
SELECT CODIGO_ITEM AS id_diagnostico, MAX(UPPER(TRIM(DIAGNOSTICO))) AS diagnostico, MAX(CATEGORIA) AS categoria, MAX(GRUPO) AS grupo,
       MAX(CAPITULO) AS capitulo, regexp_extract(MAX(CAPITULO), '(?i)cap.tulo ([IVXLC]+)', 1) AS capitulo_cod
FROM stg_morbilidad_raw WHERE CODIGO_ITEM IS NOT NULL GROUP BY CODIGO_ITEM;

-- 3.3 Financiador, UPS y etnia
CREATE TABLE dim_financiador USING PARQUET AS
SELECT ID_FINANCIADOR AS id_financiador, MAX(UPPER(TRIM(DESCRIPCION_FINANCIADOR))) AS descripcion_financiador
FROM stg_morbilidad_raw WHERE ID_FINANCIADOR IS NOT NULL GROUP BY ID_FINANCIADOR;
CREATE TABLE dim_ups USING PARQUET AS
SELECT ID_UPS AS id_ups, MAX(UPPER(TRIM(DESCRIPCION_UPS))) AS descripcion_ups
FROM stg_morbilidad_raw WHERE ID_UPS IS NOT NULL GROUP BY ID_UPS;
CREATE TABLE dim_etnia USING PARQUET AS
SELECT ID_ETNIA AS id_etnia, MAX(UPPER(TRIM(DESCRIPCION_ETNIA))) AS descripcion_etnia
FROM stg_morbilidad_raw WHERE ID_ETNIA IS NOT NULL GROUP BY ID_ETNIA;

-- 3.4 Grupo de edad: edad media en anios (decimal derivado). "60 a mas" se aproxima como 60 + 10 (supuesto).
CREATE TABLE dim_grupo_edad USING PARQUET AS
SELECT grupo_edad,
       (CASE WHEN n2 IS NOT NULL THEN (n1 + n2) / 2.0 ELSE n1 + 10.0 END)
       / (CASE WHEN grupo_edad RLIKE '(?i)mes' THEN 12.0 WHEN grupo_edad RLIKE '(?i)d.as' THEN 365.0 ELSE 1.0 END) AS edad_media
FROM (SELECT grupo_edad,
             CAST(regexp_extract(grupo_edad, '^([0-9]+)', 1) AS DOUBLE) AS n1,
             CAST(NULLIF(regexp_extract(grupo_edad, ' a ([0-9]+)', 1), '') AS DOUBLE) AS n2
      FROM (SELECT DISTINCT TRIM(GRUPO_EDAD) AS grupo_edad FROM stg_morbilidad_raw WHERE GRUPO_EDAD IS NOT NULL) g) t;

-- 4. TRANSFORM: tabla de hechos (tipos correctos, sin nulos en claves) -----------------------
CREATE TABLE fact_morbilidad USING PARQUET AS
SELECT PK_REGISTRO AS id_registro, CODIGO_UNICO AS id_establecimiento, CODIGO_ITEM AS id_diagnostico,
       ID_FINANCIADOR AS id_financiador, ID_UPS AS id_ups, ID_ETNIA AS id_etnia,
       TRIM(GRUPO_EDAD) AS grupo_edad, UPPER(TRIM(GENERO)) AS genero,
       CAST(ANIO AS INT) AS anio, CAST(MES AS INT) AS mes, CAST(Casos AS INT) AS casos
FROM stg_morbilidad_raw
WHERE PK_REGISTRO IS NOT NULL AND CODIGO_UNICO IS NOT NULL AND CODIGO_ITEM IS NOT NULL AND Casos IS NOT NULL;

-- 5. DATA MART PARA MACHINE LEARNING: hechos + dimensiones, con variables decimales derivadas ------
--    dist_km_capital = distancia (haversine) al establecimiento a Moyobamba (-6.0342, -76.9714)
CREATE TABLE ml_morbilidad USING PARQUET AS
SELECT f.id_registro, f.mes, f.casos,
       CASE WHEN f.genero = 'F' THEN 1.0 ELSE 0.0 END AS es_mujer,
       g.edad_media, e.latitud, e.longitud, e.nivel_eess,
       2 * 6371.0 * asin(sqrt(pow(sin(radians(e.latitud + 6.0342) / 2), 2)
           + cos(radians(e.latitud)) * cos(radians(-6.0342)) * pow(sin(radians(e.longitud + 76.9714) / 2), 2))) AS dist_km_capital,
       CASE WHEN fi.descripcion_financiador LIKE 'S.I.S%' OR fi.descripcion_financiador = 'SIS' THEN 1.0 ELSE 0.0 END AS es_sis,
       d.capitulo_cod, d.capitulo,
       CASE WHEN d.capitulo RLIKE '(?i)respiratori' THEN 1.0 ELSE 0.0 END AS es_respiratorio
FROM fact_morbilidad f
JOIN dim_establecimiento e ON f.id_establecimiento = e.id_establecimiento
JOIN dim_diagnostico d ON f.id_diagnostico = d.id_diagnostico
JOIN dim_grupo_edad g ON f.grupo_edad = g.grupo_edad
LEFT JOIN dim_financiador fi ON f.id_financiador = fi.id_financiador
WHERE e.latitud IS NOT NULL AND e.longitud IS NOT NULL AND g.edad_media IS NOT NULL AND d.capitulo_cod <> '';
