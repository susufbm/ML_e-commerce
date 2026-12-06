# Decisiones del proyecto: predicción de `price` (Práctica 1, Ingeniería del Conocimiento)

> Bitácora viva. Se actualiza al cerrar cada fase. Si un dato se contradice con una fase posterior, manda la entrada más reciente.
> Última actualización: 2026-12-05 (Fase 4 cerrada con CatBoost y blend ejecutados en Colab).

## 1. Contexto fijo (del enunciado)
- Problema: regresión. Predecir `price` (euros) de productos de e-commerce.
- Datos: train-1.csv (con `price`) y test-1.csv (sin `price`, es el que hay que predecir).
- Métrica de evaluación: RMSE sobre el test oculto, escala original (euros). Menor es mejor. Usar el RMSE de la web como definitivo.
- Umbral: un RMSE de 57 o inferior equivale a un 5. La nota máxima depende de los resultados de todos los grupos.
- Reparto de nota: 80 % rendimiento, 20 % vídeo (máx. 10 min, YouTube "oculto").
- Entrega: `submission_NombreAlumno.csv` (columnas `id`, `prediction`; una fila por id de test) + notebook .ipynb con portada (nombre y URL del vídeo).
- Comprobación de puntuación: https://ic2526p1.streamlit.app/ .
- Nombre para la web y el submission: **Manuel Tijeras**. Modalidad en la web: **Presencial** (siempre).

## 2. Hechos verificados sobre los datos (fase 0, revisión inicial)
- train: 8.000 filas x 16 columnas. test: 2.000 filas x 15 columnas (las mismas, sin `price`).
- `id` es único, sin solapamiento entre train y test. No es predictora.
- Sin filas duplicadas en train.
- Variables categóricas (7): category (6), brand (6), brand_tier (3: Budget/Media/Premium), material (5), season (4), channel (2: Online/Retail), country (4: ES/FR/IT/PT). Las categorías de test son las mismas que las de train.
- Variables numéricas (7): weight_kg, rating, reviews, shipping_cost, margin, discount, is_promo (0/1).
- Faltantes: solo `material` (3,15 % en train, 2,90 % en test). Sin otras columnas con faltantes.
- Rangos: weight_kg 0,05–21,5 (mediana 0,80); rating 2,15–5; reviews 3–1.578; shipping_cost 0–7,97; margin 0,05–0,58; discount 0–0,45.
- Objetivo `price`: media 158,0; mediana 139,8; desviación 78,7; mín 29,96; máx 1.238,25; asimetría 2,88 (cola larga a la derecha). 43 filas con price > 500 y 108 con price > 400.
- Correlación lineal con `price` (preliminar): weight_kg 0,57; shipping_cost 0,37; margin 0,24; discount -0,16; is_promo -0,14; reviews 0,11; rating 0,10.

## 3. Referencias iniciales (no definitivas)
Medidas con 5-fold CV aleatoria (semilla 42), imputación por moda + one-hot de las categóricas, sin ajuste de hiperparámetros. Sirven solo para orientarse.

| Modelo | RMSE CV | MAE CV |
|---|---|---|
| Predecir la media | 78,66 | n/d |
| Regresión lineal | 54,25 | 34,81 |
| Regresión lineal con objetivo log (sin corrección de sesgo) | 112,54 | 36,46 |
| HistGradientBoosting | 54,84 | 35,49 |
| HistGradientBoosting con objetivo log (sin corrección de sesgo) | 54,40 | 34,25 |

Lecturas provisionales:
- Ya hay modelos por debajo de 57 en CV, pero no hay mucho margen y la CV puede no coincidir con el test oculto.
- Invertir el log sin corregir el sesgo puede destrozar el RMSE (caso de la regresión lineal). Hay que tratarlo bien si se usa.
- El RMSE (≈ 54) es muy superior al MAE (≈ 35): la cola de precios altos domina el error. Es el punto clave a trabajar.
- Reproducido en Fase 1: regresión lineal + one-hot (moda), 5-fold seed 42 → RMSE 54,25 / MAE 34,81 (coincide).
- Convención de RMSE: "RMSE OOF" = RMSE de todas las predicciones fuera de fold juntas (cifra de la Fase 1, 54,255 en LR). "RMSE media de folds" = media de los RMSE de cada fold (54,103 en LR); sale algo menor. En las Fases 2 y 3 se reportan ambas.

## 4. Decisiones por fase

### Fase 1: EDA (CERRADA, 2026-12-02)
Notebook: `Fase1_EDA.ipynb` (+ 11 figuras en `Fase1_figuras.zip`). Semilla 42.

**Decisiones tomadas**
- CV aleatoria KFold(5, shuffle, seed=42) como validación base: la validación adversaria train/test da AUC 0,52 (semillas 0/1/2: 0,523 / 0,515 / 0,509), sin shift relevante. Test no tiene categorías nuevas.
- `id` fuera de las predictoras (sin orden informativo: Spearman con price = -0,002). Nota: un clasificador adversario con `id` separa train y test con AUC ≈ 1,0 solo porque los ids de train son 0-7999 y los de test 8000-9999; es un artefacto, no un problema.
- `material` faltante (3,2 % train / 2,9 % test): sin señal en price (Mann-Whitney p=0,87). El tratamiento definitivo se mide en Fase 2 (categoría "desconocido" vs moda).
- `brand_tier` es función exacta de `brand` (A,B = Premium; C,D = Media; E,F = Budget): redundante. Se medirá en CV si se mantiene.
- Cola de precios como foco: el 1 % más caro = 31 % de la varianza de price y 34 % del SSE de la regresión lineal; RMSE 54,25 → 44,34 sin ese 1 %.
- Ruido multiplicativo (coef. de variación de price casi constante 0,37–0,43 entre deciles de peso; asimetría 2,88 → 0,37 con log): justifica comparar log con corrección de sesgo en Fase 3.

**Hechos medidos**
- price: media 158,0; mediana 139,8; std 78,7; p99 = 427,9; máx 1.238,25; curtosis exceso 19,3. >300: 392 filas; >400: 108; >500: 43; >700: 10.
- Correlación (Pearson / Spearman): weight_kg 0,57 / 0,54; shipping_cost 0,37 / 0,40; margin 0,24 / 0,28; discount -0,16 / -0,17; is_promo -0,14 / -0,15; reviews 0,11 / 0,13; rating 0,10 / 0,12. corr(discount, is_promo) = 0,80; is_promo ≈ (discount > 0,18).
- Categóricas (rango de medias): category 46,7 €; brand 34,1; brand_tier 32,3; season 8,3 (p=0,001); material 7,2 (p=0,08); country 5,9 (p=0,34); channel 4,5 (p=0,018). Electrónica 184,9 € de media vs Belleza 138,2 €.
- Importancia por permutación (HistGB, 1 hold-out, orientativa; aumento de RMSE en €): weight_kg 22,8; margin 6,2; shipping_cost 5,2; category 4,6; discount 1,7; brand 1,4; reviews 1,4; rating 0,7; resto ≈ 0.
- Interacciones visibles: peso × category (más fuerte en Electrónica), category × brand. Precios > 500 sobre-representados en Electrónica (+16,7 pp), MarcaB (+18,5 pp) y Premium (+23,8 pp); peso mediano 4,7 kg.
- Train vs test: la mezcla de category (p<0,001) y channel (Online 70,2 % → 75,8 %, p<0,001) es distinta; material p=0,025; discount KS p=0,029. Efecto nulo sobre el precio medio esperado (157,98 con la mezcla de test vs 158,00 con la de train). Máx weight_kg test 12,8 vs 21,5 train; weight > 5: 1,00 % test vs 1,03 % train.

**Descartado en esta fase**
- Nada descartado todavía como variable (se decide en CV). Parecen aportar poco: country, channel, season, material, is_promo.

**Pasa a fases siguientes**
- F2: tratamiento de material; ¿quitar brand_tier?; ¿mantener is_promo junto con discount?
- F3: objetivo directo vs log con corrección de sesgo vs Huber, con las mismas particiones.
- F4: log(weight_kg), log(reviews), shipping_cost/weight_kg, weight × category, brand × category, indicador discount > 0,18.
- F5: confirmar la CV con otra semilla; vigilar la cola con los pocos casos > 500.

### Fase 2: Preprocesado (CERRADA, 2026-12-02)
Notebook: `Fase2_Preprocesado.ipynb` (+ `fase2_resumen.csv`, figura `f2_efecto_decisiones.png`). CV KFold(5, shuffle, 42); confirmación con semillas de CV 123 y 2024 (15 pares por fold). Modelos con hiperparámetros fijos (no ajustados): LinearRegression, Ridge(alpha=1), HistGB (defecto, random_state=42), ExtraTrees(200, min_samples_leaf=3). Versiones del sandbox: sklearn 1.9.1, pandas 3.0.5, numpy 2.5.3.

**Decisiones tomadas (receta de preprocesado)**
- Variables: conjunto B (12), sin `brand_tier` ni `is_promo`. Se mantienen country, channel, season y material.
- `material`: imputación por la moda (empate técnico con "desconocido"; |Δ| ≤ 0,05 en los modelos principales).
- Codificación: one-hot en lineales; TargetEncoder (dentro del Pipeline, con CV interna) en árboles. La codificación nativa de HGB es una alternativa equivalente.
- Escalado: StandardScaler solo en lineales.
- log1p: solo `reviews`.
- Outliers de price: no se recortan por defecto. Hipótesis para F3: HGB con drop/clip de price>700 en entrenamiento.

**Descartado**
- Quitar country/channel/season/material (conjunto C): LR/Ridge +0,052, HGB +0,139.
- log1p(weight_kg): LR/Ridge +0,303.
- Codificación ordinal como número en lineales: +2,214.
- Indicador de faltante de `material`: idéntico a la categoría "desconocido" con one-hot.
- Recortar price>500 en entrenamiento: empeora (HGB +0,20, ET +1,17, LR +0,10).
- Escalado en árboles (sin efecto).

**Métricas medidas (Δ RMSE en €, media por fold, 3 semillas, 15 pares; Δ<0 mejor)**
- Receta vs referencia Fase 1: LR −0,223 (15/15); HGB+TE −0,236 (10/15); ET+TE −0,727 (14/15).
- RMSE OOF semilla 42, receta: LR 54,022; HGB 54,541 (TE) / 54,464 (nativa); ET 54,902. Referencia Fase 1: 54,255 / 54,840 / 55,491.
- B vs A: LR/Ridge −0,002; HGB +0,056; ET −0,079. C vs A: LR/Ridge +0,052; HGB +0,139; ET −0,326.
- material desc vs moda: LR/Ridge +0,003; HGB +0,052; ET +0,039.
- Codificación vs one-hot: TE LR +0,125 / HGB −0,292 / ET −0,633; nativa HGB −0,180; ordinal LR +2,214 / HGB −0,007 / ET −0,233.
- log1p(reviews): LR/Ridge −0,221 (15/15), HGB 0 exacto, ET −0,022. log1p(weight_kg): LR/Ridge +0,303, HGB 0, ET +0,078.
- Outliers: HGB drop>700 −0,464 (11/15), clip@700 −0,419 (13/15); LR/Ridge ≈ 0; ET drop>700 +0,094.
- Peso de las 10 filas con price>700 (0,125 % de los datos): 18,0 % del SSE CV en LR (HGB 16,8 %, ET 18,1 %). RMSE OOF de LR: 54,25 con todas vs 49,16 sin ellas en la validación.

**Avisos**
- El preprocesado aporta poco (0,2–0,6 € de RMSE). La palanca está en el objetivo/pérdida (F3) y en las variables nuevas (F4).
- Las diferencias de ExtraTrees menores de 0,2 son ruido: en una prueba previa, solo reordenar las columnas movió ET|A|moda de 55,485 a 55,363.
- La receta se eligió sobre la misma CV con la que se mide (algo optimista), aunque confirmada con 3 semillas.
- El test tiene máximo 884,72: recortar los price>700 de entrenamiento puede perjudicar allí.

**Pasa a fases siguientes**
- F3: objetivo directo vs log con corrección de sesgo vs Huber sobre esta receta; hipótesis del recorte price>700 (HGB); categóricas nativas en LightGBM/CatBoost.
- F4: weight_kg sin log pero con interacciones (weight × category) y el resto de ratios.

### Fase 3: Línea base y comparación de modelos (CERRADA, 2026-12-04; ejecutada en Colab con LightGBM, XGBoost y CatBoost)
Notebook: `Fase3_Modelos.ipynb` (ejecutado en Colab, incluye la celda 2b de boosters) + `fase3_resumen.csv` (279 variantes) + figura `f3_comparacion_modelos.png`. Receta de la Fase 2 fija, hiperparámetros FIJOS, KFold(5, shuffle, 42); finalistas confirmados con semillas de CV 123 y 2024 (15 pares). Entorno de las cifras de esta sección (**Colab, fuente de verdad**): python 3.13.18, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, sklearn 1.6.1, lightgbm 4.6.0, xgboost 3.4.1, catboost 1.2.10. Una primera ejecución en el sandbox (sklearn 1.9.1, sin boosters) dio cifras casi idénticas en las ramas principales (±0,02); la HistGB con categóricas nativas difiere más (mejor variante 53,832 en Colab frente a 53,624 en el sandbox; posible efecto de la versión de sklearn, sin comprobar). Referencia de todas las comparaciones pareadas: `LR|directo` (regresión lineal, receta F2). Hiperparámetros fijos de los boosters: LightGBM 300 árboles, lr 0,05, 15 hojas; XGBoost 300, lr 0,05, profundidad 4; CatBoost 500 iteraciones, lr 0,05, profundidad 6 (categóricas nativas).

**Decisiones tomadas**
- Métrica de decisión: RMSE medio de folds (se reporta también RMSE OOF, MAE y R²); diferencias pareadas por fold; con 15 pares (3 semillas) para finalistas.
- **Pasan a F4/F5 estas ramas:** (1) modelo multiplicativo (log-log): GLM Tweedie p=1,5 con enlace log + `log1p(weight_kg)`, equivalente a Lasso/Ridge/LR con objetivo log + smearing de Duan + `log1p(weight_kg)`; (2) **CatBoost** con objetivo log + smearing con residuos fuera de muestra (CV interna) y categóricas nativas: sustituye a GBR como rama de boosting (mejor que GBR en las 3 semillas; GBR queda de reserva); (3) MLP (64,32) con `log1p(weight_kg)` y objetivo raíz cuadrada + smearing; (4) blend por media simple de 1-2 (GLM + CatBoost) o 1-3 (+ MLP). NNLS no mejora la media simple.
- Objetivo: el log solo funciona si el modelo ve `log1p(weight_kg)`; sin él (lineales) el log empeora mucho. Con objetivo directo se mantiene la decisión de la Fase 2 (log1p solo en reviews).
- Corrección del sesgo de retransformación: smearing de Duan (generalizado a cualquier transformación) o corrección lognormal (equivalentes); para modelos flexibles estimar el factor con residuos fuera de muestra (CV interna).
- Función de pérdida: error cuadrático (con log+smearing en boosting). Pérdidas robustas no se adoptan.
- No se recorta `price>700` en el entrenamiento (tampoco en los boosters nuevos).
- Guarda de rango: en variantes con objetivo transformado, las predicciones se acotan al rango de precios de entrenamiento del fold.

**Descartado**
- RandomForest, ExtraTrees (+0,52 y +0,76 vs LR directo, semilla 42; RF +0,573 en 3 semillas), SVR (+1,97 con log-w; +2,20 sin) y KNN (+3,56 a +4,13): peores que la regresión lineal.
- XGBoost (mejor 53,211, Δ −0,612 en 3 semillas, 13/15), LightGBM (LGBM_huber 53,359, Δ −0,521, 11/15; LGBM_nat 53,442) y HistGB (HGB_te log+smearing inner 53,623, Δ −0,054, 9/15): mejoran a LR pero no superan a CatBoost ni al GLM; sin rama propia. Se reconsideran en F5 solo si el ajuste de CatBoost lo justifica. XGB_gamma directo (53,277; Δ −0,588 s42; 3/5 folds) sin mejora confirmada.
- CatBoost con pérdida Huber (delta 60 €) y objetivo directo: 57,610 (+3,745 vs LR). Estima algo parecido a la mediana y destroza el RMSE.
- Objetivo log sin corrección del sesgo; log en lineales sin `log1p(weight_kg)` (RMSE OOF ≈ 58,7, medido en el sandbox).
- Box-Cox y Yeo-Johnson (λ por fold): no mejoran al log en los modelos finalistas (Yeo-Johnson solo sale mejor en RF y ET, ya descartados, y empata con log en CatBoost: 52,908 vs 52,847). Raíz cuadrada: solo mejor variante en MLP y SVR.
- GLM Gamma/Poisson/Tweedie con enlace log sin `log1p(weight_kg)`: explotan (RMSE OOF 141,7 / 68,6 / 92,3) por extrapolar exp(lineal en peso).
- HuberRegressor (+0,496 vs LR), absolute_error (GBR +0,912; HGB +0,969), HGB Poisson (+0,326) y HGB Gamma (+0,258): sin mejora frente a LR. GBR Huber (53,118, −0,746) no mejora a GBR (53,018).
- Recorte (drop o clip) de `price>700` en entrenamiento: solo ayuda con objetivo directo y boosting, empeora todas las ramas con log y casi siempre el error en los 43 precios >500.

**Métricas medidas (Colab; semilla 42: RMSE medio de folds ± std / RMSE OOF; Δ pareado frente a LR|directo)**
- Líneas base: media 78,576 ± 4,257 (OOF 78,668); LR referencia Fase 1 54,103 ± 4,528 (OOF 54,255, reproducido); LR receta F2 53,865 ± 4,612 (OOF 54,022, reproducido; MAE 34,620; R² 0,5293).
- GLM Tweedie(1,5) log-link + log1p(weight): 52,638 ± 4,402 (OOF 52,785; MAE 33,592; R² 0,5504). Gamma y Poisson iguales (52,650 / 52,640). Lasso_logw log + smearing: 52,650 ± 4,492 (OOF 52,803). LR/Ridge con log + smearing: 52,669 (OOF 52,820); con log naive: 52,98 (el smearing recupera ≈0,31).
- **CatBoost** log + smearing inner: 52,847 ± 4,568 (OOF 53,005; MAE 33,894; R² 0,5471). MLP + log1p(weight), raíz + smearing: 52,974 ± 4,303 (OOF 53,114). GBR log + smearing inner: 53,018 ± 4,423 (OOF 53,165). XGB_te log lognormal inner: 53,211 (OOF 53,353). LGBM_huber log + smearing: 53,359. HGB_te log inner: 53,623. RF 54,387; ET 54,619; SVR_logw 55,836; KNN_logw 57,421 (mejores variantes).
- Confirmación en 3 semillas (media de RMSE medio de folds; Δ medio, pares mejores de 15): GLM Tweedie 52,601 (−1,208; 15/15); Lasso log+smearing 52,603 (−1,206; 15/15); **CatBoost 52,950 (−0,859; 15/15)**; GBR 53,040 (−0,769; 14/15); MLP 53,109 (−0,700; 13/15); XGB 53,197 (−0,612; 13/15); LGBM_huber 53,288 (−0,521; 11/15); HGB_te 53,756 (−0,054; 9/15); RF 54,382 (+0,573; 4/15). CatBoost supera a GBR en las 3 semillas (52,847/52,982/53,021 vs 53,018/53,043/53,059), pero la diferencia es ≈0,09 €.
- Efecto del objetivo dentro de cada modelo (mejor variante vs su objetivo directo, 15 pares): Lasso_logw −1,495 (15/15); GBR −0,815 (15/15); HGB_te −0,726 (13/15); MLP_logw −0,633 (13/15); XGB_te −0,482 (13/15); CatBoost −0,383 (12/15); RF −0,029 (8/15).
- Recorte de `price>700` (Δ medio de 15 pares, negativo mejor; drop / clip) en boosters nuevos: con objetivo directo LGBM_nat −0,253 / −0,290; XGB_te −0,100 / −0,162; CatBoost −0,114 / −0,195 (antes: HGB_nat −0,403 / −0,417; GBR −0,251 / −0,341; ET +0,155 / −0,031). Con log+smearing: LGBM +0,188 / +0,084; XGB +0,256 / +0,020; CatBoost +0,249 / +0,057; todos peores. RMSE en las 43 filas >500 con CatBoost log: 374,3 → 385,1 (drop).
- Blending (media de 3 semillas; top-k por RMSE s42 de los finalistas; mejor individual 52,601): media top-2 (GLM+CatBoost) 52,413 (Δ −0,188 vs mejor individual; 12/15); media top-3 (+MLP) 52,432 (−0,169; 12/15); media top-4 (+GBR) 52,431 (−0,171; 10/15); NNLS top-3 52,446 (−0,155; 13/15); NNLS top-5 52,470; NNLS 8 finalistas 52,450. Pesos NNLS (semilla 42): GLM 0,480; CatBoost 0,222; MLP 0,148; HGB_te 0,126; GBR 0,025; XGB/LGBM/RF 0. Ganancia total del blend frente a LR directo: ≈ −1,38 €.
- Cola (OOF, semilla 42): los mejores modelos predicen de media 353–390 € en las 43 filas >500 (real 659,2; GLM 390,0; CatBoost 352,8; MLP 358,4; GBR 359,0). SSE de los 10 precios >700: 18,2–18,9 %; de los 43 >500: 25,3–26,7 %; del 1 % más caro: 31,6–32,9 %; del 5 % más caro: 48,5–49,5 %. RMSE sin los 43 >500: 45,60–45,79. Sesgo (pred−real) GLM: <150 +17,4; 150-300 −12,4; 300-500 −83,4; >500 −269,2 (CatBoost: +18,3 / −11,7 / −87,3 / −306,5). RMSE por tramo GLM: 31,8 / 47,6 / 121,2 / 362,1. Por category (GLM): RMSE Electrónica 61,05 (27,5 % del SSE), Deporte 60,20, Hogar 52,57, Juguetes 47,89, Moda 45,58, Belleza 42,84; sesgo ≈ 0 en todas.
- Corrección del sesgo (sandbox, RMSE OOF medio sobre modelos; esa celda quedó sin salida en la ejecución de Colab): log naive − directo = +1,29; smear − naive = −0,24; lognormal − smear = +0,01.

**Avisos**
- Las diferencias entre las ramas 1-3 (≈0,3–0,5 €) son comparables al ruido de la CV; la clara es la brecha de ≈1,2 € de la rama log-log frente a LR directo y la de ≈0,86 € de CatBoost. El blend (≈0,17–0,19 € sobre el mejor individual) es pequeño pero consistente.
- La rama se ha elegido sobre la misma CV con la que se mide (algo optimista), aunque confirmada con 3 semillas. Hiperparámetros sin ajustar: el orden puede cambiar en F5 (CatBoost, con 500 iteraciones y profundidad 6 sin ajustar, es el candidato con más margen).
- Subida a la web (2026-12-04): solo la rama log-log (GLM Tweedie), 55,484 (CV OOF 52,785; gap ≈ +2,70). Referencia: LR directo dio 56,535 con 54,25 de CV (gap ≈ +2,3). CatBoost y el blend no se han subido.
- En el `Fase3_Modelos.ipynb` guardado, las celdas de las tablas de tratamiento del objetivo y de pérdidas robustas quedaron sin salida (se perdió al reconectar Colab) y la salida del barrido inner no muestra la línea de CatBoost; los resultados sí están en `fase3_resumen.csv`. Si hacen falta esas tablas para la memoria, reejecutar esas celdas.

**Pasa a fases siguientes**
- F4: ingeniería de variables en espacio log sobre la rama log-log (donde las interacciones ayudan más, al ser lineal) y sobre CatBoost: log(weight_kg) en variantes (log vs log1p), weight × category, brand × category, shipping_cost/weight_kg, indicador discount>0,18, margin. Atacar el sesgo a la baja en los precios altos (tramo >300; −269 € a −306 € en >500).
- F5: ajustar alpha y power del GLM Tweedie / Lasso, hiperparámetros de CatBoost (profundidad, learning rate, iteraciones, l2), MLP, y los pesos del blend; confirmar con otra semilla.
- Subida a la web: hecha para la rama log-log (55,484). El blend GLM + CatBoost se sube más adelante (Fase 5/6), una vez ajustado.

### Fase 4: Ingeniería de variables (CERRADA, 2026-12-05; ejecutada en Colab, rama lineal y CatBoost)
Notebook: `Fase4_Variables.ipynb` (ejecutado en Colab; ≈ 35 min en total: ≈ 2 min la parte lineal y ≈ 33 min la de CatBoost, porque solo hubo que medir la semilla 42 al no preseleccionarse ninguna hipótesis) + `fase4_resumen.csv` (207 filas, escrito por el notebook en Colab) + figura `f4_comparacion_variables.png`. Protocolo: receta de la Fase 2; hiperparámetros FIJOS (los de la Fase 3); KFold(5, shuffle, 42); confirmación con semillas 123 y 2024 (15 pares); semillas NUEVAS 7 y 2025 (10 pares) solo para confirmar la combinación elegida; referencias pareadas: `LR|directo` y la base de cada rama sin variables nuevas. Las variables se crean en un transformador (`FE`) dentro del Pipeline, ajustado solo con X del entrenamiento del fold (no usa `price` ni `id`). Entorno de las cifras (**Colab, fuente de verdad**): python 3.13.18, numpy 2.4.6, pandas 2.2.3, scipy 1.16.3, sklearn 1.6.1, catboost 1.2.10. Las cifras de la rama lineal coinciden al milésimo con las de una ejecución previa en el sandbox (sklearn 1.9.1), y las bases con la Fase 3 (GLM 52,638 ± 4,402; LR 53,865; CatBoost 52,847 ± 4,568).
Regla de entrada (fijada antes de mirar los resultados): Δ medio de 15 pares < −0,05 € y mejora en ≥ 10/15 pares; combinación hacia delante (la variable se queda si mejora a la combinación actual ≥ 0,02 € y en ≥ 9/15 pares); confirmación en semillas nuevas (Δ < 0 y ≥ 6/10 pares). Para CatBoost solo se confirman en 3 semillas las hipótesis con Δ(s42) ≤ −0,05.

**Decisiones tomadas**
- **Rama lineal (GLM Tweedie y Lasso log + Duan): entran** el spline cúbico de `shipping_cost` (5 nudos por cuantiles del fold; se conserva también `shipping_cost` lineal) y la **raíz cuadrada de `margin`** (sustituye a `margin`). Salen de la selección hacia delante (H8c y luego H1c2). Se mantiene `log1p(weight_kg)` y `log1p(reviews)`.
- **CatBoost: no entra ninguna variable nueva.** Se queda con la base de la Fase 3 (peso en bruto, categóricas nativas).
- **Blend:** la combinación a llevar a la Fase 5 es **GLM con las variables nuevas + CatBoost base**, por media simple.
- La configuración lineal es provisional hasta la Fase 5: con 7 columnas más de spline, el `alpha` fijo (1e-3) podría dejar de ser el mejor.
- Los splines por variable (H8) y las variantes con raíz cuadrada (H1b2, H1c2) las añadí yo como control de la forma funcional **después de ver las bases**; no estaban en la lista original de hipótesis. Están marcadas como tales.

**Descartado (Δ medio de 15 pares frente a la base, negativo mejor; GLM / Lasso)**
- `log(weight_kg)` en vez de `log1p`: +0,967 (1/15) / +1,200 (0/15).
- weight × category: −0,018 (8/15) / −0,001 (5/15). brand × category: +0,161 (3/15) / +0,051 (7/15). margin × category: −0,005 (9/15) / +0,014. margin × brand: −0,035 (9/15) / −0,019 (7/15).
- shipping_cost / weight_kg (log1p): +0,053 (3/15) / +0,053 (4/15).
- Indicador discount > 0,18: +0,003 / +0,002 (≈ 0; es prácticamente `is_promo`, 99,8 % de coincidencia, ya descartada en F2). Precio efectivo log(1 − discount): −0,001 / +0,001.
- Spline de `weight` (5 nudos): −0,036 (9/15) / +0,004; polinomio grado 2: −0,017 (11/15) / −0,013; grado 3: −0,015 (10/15) / −0,015. Ninguno cumple la regla.
- Splines de rating (+0,051 / +0,025), de log1p(reviews) (+0,035 / +0,021) y de discount (+0,036 / +0,012): no aportan.
- Cumplen la regla aislados pero quedan redundantes dentro de la combinación: `log1p(shipping_cost)` (H1b −0,158; 14/15), raíz de `shipping_cost` (H1b2 −0,152; 14/15), `log(margin)` (H1c −0,056; 11/15) y spline de `margin` (H8d −0,076; 13/15).
- **CatBoost (Δ de la semilla 42, 5 pares):** log(w) +0,001, log1p(w) 0,000, log1p(shipping) −0,000, log(margin) +0,002 (los árboles son invariantes a transformaciones monótonas); weight × category (categoría|tramo de peso) +0,067; brand × category +0,152; shipping/weight +0,142; discount>0,18 +0,107; log(1 − discount) +0,297; margin × category (categoría|tramo de margin) −0,015; margin × brand +0,184. Ninguna llega a −0,05, así que no se confirmó ninguna en 3 semillas ni se probó combinación.

**Métricas medidas (Colab; RMSE medio de folds ± std, semilla 42 / OOF; Δ pareado)**
- Base GLM: 52,638 ± 4,402 (OOF 52,785; MAE 33,592; R² 0,5504); media de 3 semillas 52,601. Frente a `LR|directo` −1,208 (15/15).
- **GLM final (spline shipping + raíz margin):** 52,305 ± 4,320 (OOF 52,448; MAE 33,354; R² 0,5561). Δ vs base: −0,333 / −0,339 / −0,329 (media −0,334; 15/15; std Δ 0,133). Δ vs `LR|directo` −1,541. **Semillas nuevas 7 y 2025: Δ −0,326 / −0,300 (media −0,313; 10/10).** El optimismo de la selección es ≈ 0,02 €.
- COMBO_all (H1b+H1c+H1b2+H1c2+H8c+H8d): 52,321; Δ −0,315 (14/15); semillas nuevas −0,282 (10/10). Peor que la selección hacia delante: hay redundancia. En la selección hacia delante: H8c solo −0,250; + H1c2 −0,333; añadir después H8d (−0,321), H1b (−0,245) o H1b2 (−0,241) no mejora.
- Aislados, GLM: H8c (spline shipping) −0,259 (15/15) es el mejor; H1c2 (raíz margin) −0,081 (13/15).
- Lasso log + Duan: base 52,650 ± 4,492 (OOF 52,803); final 52,371 ± 4,459 (OOF 52,522); Δ −0,276 (15/15); semillas nuevas −0,272 (9/10). Entran las mismas variables: las conclusiones no dependen del modelo lineal.
- CatBoost: base 52,847 ± 4,568 (OOF 53,005; MAE 33,894; R² 0,5471), reproduce la Fase 3 exactamente.
- **Blend por media simple GLM + CatBoost (RMSE medio de folds, semillas 42 / 123 / 2024; Δ de 15 pares frente al blend base):** GLM base + CB base 52,366 / 52,485 / 52,388 (media 52,413; coincide con la Fase 3). **GLM final + CB base 52,301 / 52,414 / 52,320 (media 52,345; Δ −0,068; 12/15).** La mejora del GLM (−0,334) se diluye a una quinta parte en el blend porque CatBoost ya recoge parte de esa curvatura. (Con el GBR de sklearn como sustituto en el sandbox salió −0,078 en la semilla 42: la predicción era correcta.)

**Sesgo en la cola y por category (OOF, semilla 42)**
- GLM base → GLM final: RMSE OOF 52,785 → 52,448. Sesgo (pred − real) agrupando por precio real: >300 −103,8 → −105,8; >500 −269,2 → −275,3 (n=43); RMSE en >500 362,06 → 362,08; peso en el SSE de los >500 25,3 % → 25,6 %; predicción media en los >500 390,0 → 384,0 (real 659,2). **Las variables no corrigen ese sesgo.**
- CatBoost base: RMSE OOF 53,005; sesgo >300 −111,3; >500 −306,5; predicción media en los >500 352,8; RMSE en >500 371,1 (26,3 % del SSE).
- Calibración (agrupando por la predicción): pendiente de `real ~ pred` GLM 0,979 → 0,993; CatBoost 1,015. Sesgo en el 5 % de mayor predicción: GLM +3,5 → +2,1; CatBoost −2,5. Con pred > 300: GLM +3,8 (n=251) → −2,4 (n=240); CatBoost −10,9 (n=236). Los modelos están calibrados: el sesgo negativo «por precio real» es en gran parte un efecto de selección (al condicionar a un precio real alto, el ruido positivo está sobre-representado).
- Simulación (modelo calibrado por construcción + ruido lognormal con σ=0,267 en escala log, 300 réplicas): GLM simulado sesgo >300 −81,3 y >500 −170,2 (n≈33; RMSE simulado 45,95) frente a observado −103,8, −269,2 (n=43; RMSE 52,79). CatBoost simulado −83,7 y −201,5 (RMSE 45,88) frente a observado −111,3 y −306,5. La selección explica una parte; el resto apunta a ruido con colas más pesadas que una lognormal.
- Por category (RMSE; GLM base → final): Belleza 42,84 → 42,73; Deporte 60,20 → 59,82; Electrónica 61,05 → 60,92; Hogar 52,57 → 51,62 (la mayor mejora); Juguetes 47,89 → 47,92; Moda 45,58 → 45,35. Sesgo medio ≈ 0 (|sesgo| < 0,4 €). Electrónica sigue aportando el 27,7 % del SSE. CatBoost base: Belleza 42,42; Deporte 60,00; Electrónica 61,43; Hogar 52,37; Juguetes 49,59; Moda 45,77 (sesgo de −1,2 a +2,4 €).

**Avisos**
- La ganancia total de variables es pequeña: −0,334 € en el GLM y solo −0,068 € en el blend. Frente a la ventaja de ≈ 1,2 € del modelo log-log de la Fase 3, las variables no son la palanca principal.
- Selección sobre las mismas semillas de CV: el optimismo medido con semillas nuevas es ≈ 0,02 € en el GLM. El −0,068 del blend no se ha confirmado con semillas nuevas.
- La std entre folds (≈ 4,4) es común a todo; la comparación válida es la pareada.
- Tiempos: la estimación inicial para CatBoost (55-70 min) era para el caso de confirmar varias hipótesis; como no se preseleccionó ninguna, tardó ≈ 33 min.

**Pasa a fases siguientes**
- F5: ajustar `alpha` y `power` del GLM/Lasso con la configuración final (spline de shipping + raíz de margin); hiperparámetros de CatBoost (base, sin variables nuevas); pesos del blend; confirmar con otra semilla.
- F5 (idea): apilar la predicción del GLM como entrada de CatBoost (stacking) en lugar de solo promediar, porque el GLM recoge la forma multiplicativa y CatBoost el resto.
- Cola: el sesgo no se arregla con más variables; el siguiente paso útil es la pérdida/objetivo (ya medido en F3) o aceptar el ruido irreducible.
- Subida a la web: pendiente decidir (ver sección 7).

### Fase 5: Ajuste de hiperparámetros y conjunto final
-

### Fase 6: Submission y validación
- Pendiente el submission final (`submission_Manuel_Tijeras.csv`). Ver el registro de subidas en la sección 7.

### Fase 7: Notebook final y guion del vídeo
-

## 5. Descartado (con motivo)
- Objetivo log sin corrección de sesgo con regresión lineal: RMSE CV 112,54 (destroza el RMSE al revertir).
- Escribir el CSV en una carpeta del Mac: el acceso a `~/UCAM` fue denegado; las subidas a la web se hacen adjuntando el CSV construido dentro de la página.
- (Fase 2) Conjunto C, log1p(weight_kg), ordinal numérico en lineales, indicador de faltante de material, recorte de price>500 y escalado en árboles: ver Fase 2.
- (Fase 3) RF, ET, SVR, KNN, XGBoost, LightGBM, HistGB, CatBoost con pérdida Huber, Box-Cox/Yeo-Johnson, pérdidas robustas (Huber, absolute_error, Poisson), GLM con enlace log sin log1p(weight_kg), recorte de price>700: ver Fase 3.
- (Fase 4) log(weight_kg) en vez de log1p, weight × category, brand × category, margin × category/brand, shipping_cost/weight_kg, indicador discount>0,18, precio efectivo log(1−discount), splines y polinomios de weight, splines de rating/reviews/discount en la rama lineal; ninguna variable nueva en CatBoost: ver Fase 4.

## 6. Pendiente / ideas por probar
- (Hecho 2026-12-05) Ratios e interacciones en espacio log, en GLM y en CatBoost, y su efecto en el blend: ver Fase 4.
- (Hecho 2026-12-04) LightGBM, XGBoost y CatBoost ejecutados en Colab; ver Fase 3.
- Validación adversaria con otras semillas/modelos solo si algo cambia (ya hecha en Fase 1: AUC 0,52).
- Modelos por segmento (Electrónica) y más trabajo sobre la cola. Nota de la Fase 4: el sesgo de −269 € en los precios >500 es en buena parte un efecto de selección (el modelo está calibrado por predicción: pendiente 0,98-0,99); no se corrige con variables.
- Recorte de price>700: medido en Fase 3 y no adoptado; solo ayuda con objetivo directo en boosting.
- Ideas para F5: re-ajustar `alpha`/`power` del GLM con el spline de shipping_cost; apilar (stacking) la predicción del GLM como entrada de CatBoost en lugar de solo promediar.

## 7. Registro de subidas a la web (https://ic2526p1.streamlit.app/)
Uso acordado: la web sí se usa para ajustar, pero con moderación (una subida por familia de modelos relevante, no por cada cambio pequeño; cada envío es público y lleva el nombre). Nombre: Manuel Tijeras. Modalidad: Presencial.

| Fecha | Modelo | RMSE web | RMSE CV | Notas |
|---|---|---|---|---|
| 2026-12-02 | Regresión lineal + one-hot (moda), entrenada con todo train | **56,535** | 54,25 | Predicciones redondeadas a 1 decimal (efecto despreciable). Web: n_user = 2000, pred 20,3–663; target del test: mín 42,18, máx 884,72. |
| 2026-12-04 | GLM Tweedie p=1,5 log-link + log1p(weight_kg) (rama log-log, receta F2), entrenado con todo train | **55,484** | 52,785 (OOF) / 52,638 (media de folds) | Predicciones con 4 decimales; pred 58,8–719,8 (media 158,7). Web: n_user = 2000, target del test mín 42,18, máx 884,72. Gap CV→web ≈ +2,70 (OOF). |

Lecturas:
- La web da ~2,3 € más que la CV: la CV es un buen reflejo del test, algo optimista.
- Referencia del ranking el 2026-12-02: mejor resultado real ≈ 52,709 (Alberto Conesa), después 53,68 y 53,96. Objetivo realista: bajar de 52,7. (La entrada "test2" con 19,99 parece una prueba.)
- Con RMSE 56,54 ya se estaba por debajo del umbral de 57, con poco margen.
- 2026-12-04, GLM log-log: web 55,484 frente a 56,535 de la regresión lineal (−1,05 €); en CV la mejora respecto a esa misma regresión lineal (OOF 54,255) es −1,47 €, así que la web recoge ≈70 % de la ganancia de CV. El gap CV→web sube de +2,28 (LR) a +2,70 (GLM): la CV es algo más optimista con el modelo log-log. Ya se está 1,5 € por debajo de 57. Distancia al mejor del ranking (≈52,709 el 2026-12-02): ≈2,8 €; la cola (target máx 884,72 vs pred máx 719,8) es la causa más probable de parte del gap, a vigilar en la Fase 4.
- 2026-12-05, Fase 4: no se ha subido nada. Pendiente decidir si se sube ya el blend GLM final + CatBoost base (CV media de 3 semillas 52,345 frente a 52,413 del blend base; una mejora esperable en la web de solo décimas) o se espera al ajuste de la Fase 5.
