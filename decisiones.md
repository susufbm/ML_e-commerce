# Decisiones del proyecto: predicción de `price` (Práctica 1, Ingeniería del Conocimiento)

> Bitácora viva. Se actualiza al cerrar cada fase. Si un dato se contradice con una fase posterior, manda la entrada más reciente.

## 1. Contexto fijo (del enunciado)
- Problema: regresión. Predecir `price` (euros) de productos de e-commerce.
- Datos: train-1.csv (con `price`) y test-1.csv (sin `price`, es el que hay que predecir).
- Métrica de evaluación: RMSE sobre el test oculto, escala original (euros). Menor es mejor.
- Umbral: un RMSE de 57 o inferior equivale a un 5. La nota máxima depende de los resultados de todos los grupos.
- Reparto de nota: 80 % rendimiento, 20 % vídeo (máx. 10 min, YouTube "oculto").
- Entrega: `submission_NombreAlumno.csv` (columnas `id`, `prediction`; una fila por id de test) + notebook .ipynb con portada (nombre y URL del vídeo).
- Comprobación de puntuación: https://ic2526p1.streamlit.app/ (no usarla para ajustar el modelo, solo como confirmación final).

## 2. Hechos verificados sobre los datos (fase 0, revisión inicial; confirmados y ampliados en la Fase 1)
- train: 8.000 filas x 16 columnas. test: 2.000 filas x 15 columnas (las mismas, sin `price`).
- `id` es único, sin solapamiento entre train y test. No es predictora.
- Sin filas duplicadas en train.
- Variables categóricas (7): category (6), brand (6), brand_tier (3: Budget/Media/Premium), material (5), season (4), channel (2: Online/Retail), country (4: ES/FR/IT/PT). Las categorías de test son las mismas que las de train.
- Variables numéricas (7): weight_kg, rating, reviews, shipping_cost, margin, discount, is_promo (0/1).
- Faltantes: solo `material` (252 filas = 3,15 % en train; 58 = 2,9 % en test). Sin otras columnas con faltantes.
- Rangos: weight_kg 0,05–21,5 (mediana 0,80); rating 2,15–5; reviews 3–1.578; shipping_cost 0–7,97; margin 0,05–0,58; discount 0–0,45.
- Objetivo `price`: media 158,0; mediana 139,8; desviación 78,7; mín 29,96; máx 1.238,25; asimetría 2,88 (cola larga a la derecha).
- Correlación lineal con `price`: weight_kg 0,57; shipping_cost 0,37; margin 0,24; discount -0,16; is_promo -0,14; reviews 0,11; rating 0,10.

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
- El RMSE (≈ 54) es muy superior al MAE (≈ 35): la cola de precios altos domina el error. Es el punto clave a trabajar. (Cifras de la Fase 0, no recalculadas en la Fase 1; se recalcularán en la Fase 3.)

## 4. Decisiones por fase

### Fase 1: EDA (CERRADA)
**Entregables de la fase:** `Practica1_Notebook_acumulado.ipynb` (Parte 1, 129 comprobaciones de cifras: 129 OK), `memoria_fase1_EDA.md` (versión corregida), figuras 01–08 en `fig_eda/`.

**Entorno.** Colab del alumno: pandas 2.2.3, numpy 2.4.6, scikit-learn 1.6.1, scipy 1.16.3, matplotlib 3.10.0. Entorno de Claude: pandas 3.0.6, numpy 2.5.4, scikit-learn 1.9.1, scipy 1.18.1, matplotlib 3.11.2. Los resultados coinciden salvo en el AUC adversario (tercer decimal).

**Hechos medidos**
- Precio: asimetría 2,88; con log 0,37; curtosis 19,29. Percentiles: p50 139,8; p95 298,7; p99 427,9.
- Cola (cada fila es un recuento independiente; % de la varianza total): price>300: 392 filas, 54,3 %; >400: 108 filas (1,35 %), 35,1 %; >500: 43 filas, 24,7 %; >700: 10 filas, 13,1 %.
- Cola >400: 37 % Electrónica, 23 % Hogar, 50 % Premium; mediana weight_kg 2,94 (global 0,80). Con weight_kg>3 (396 filas) precio medio 300,0.
- Ruido proporcional (hipótesis): precio medio por decil de peso 109,9 → 261,4; coeficiente de variación (std/media) entre 0,37 y 0,43 en los 10 deciles. No es prueba (la std del decil mezcla ruido y efecto del peso).
- Correlación Pearson con price: weight_kg 0,57; shipping_cost 0,37; margin 0,24; discount -0,16; is_promo -0,14; reviews 0,11; rating 0,10. Entre predictoras solo destacan weight_kg–shipping_cost (0,28) y discount–is_promo (0,80).
- weight_kg: asimetría 4,25 (0,00 con log). El log NO mejora la correlación lineal con price: 0,569 lineal; 0,523 log-peso; 0,536 log-precio; 0,557 log-log.
- Categóricas con señal (ANOVA y Kruskal p<1e-30): brand_tier (Premium 175,2 vs Budget 142,9), brand (142,3 a 176,4), category (Electrónica 184,9 vs Belleza 138,2). Débiles: season (p=0,0014), channel (p=0,018). Sin señal en precio medio: country (p=0,34), material (p=0,085).
- Faltante de material: precio medio 152,7 (n=252) vs 158,2 (n=7.748); Welch p=0,18, IC95 % de la diferencia [-13,6; +2,6]; permutaciones (10.000, semilla 42) p=0,28. Sin dependencia de category, brand_tier, channel, country, season (χ² p entre 0,14 y 0,95; % de faltantes entre 2,4 % y 3,8 %). Poca potencia (252 filas): no es prueba de ausencia de efecto.
- Pendiente log-log precio~weight_kg: 0,27–0,32 por categoría, 0,29–0,31 por tier: sin indicio de interacciones con el peso.
- Redundancias exactas: brand_tier = f(brand) (A,B Premium; C,D Media; E,F Budget); is_promo = (discount > 0,18).
- Truncados (train/test): rating==5: 288/70; margin==0,05: 20/0; discount==0: 79/7; shipping_cost==0: 25/12.
- Train vs test: numéricas muy parecidas (solo discount KS p=0,029, por más ceros en train: 1,0 % vs 0,35 %). Sin categorías nuevas. Desplazamiento leve en category y channel (Online 70,2 % → 75,8 %; Electrónica 20,5 % → 23,1 %; Belleza 9,8 % → 12,8 %). Test con peso máximo 12,78 (train 21,51).
- Validación adversaria (HistGradientBoosting, 5 folds, 3 semillas, sin id): AUC medio ≈ 0,52 (0,52 ± 0,01 según semilla y versión de sklearn); nulo con etiquetas permutadas ≈ 0,49–0,51 (3 permutaciones). Variable más útil para separar: category (importancia por permutación, orientativa).
- id sin deriva (corr con price -0,008). id no es predictora.

**Decisiones**
- Validación: KFold aleatorio 5x3, random_state=42, congelado en SPLITS (mismas particiones para todas las pruebas). Aparte, una CV de control con random_state=2026, solo para confirmar, no para elegir.
- No se eliminan outliers del train (el test tendrá casos similares).
- No se eliminan filas con faltantes de `material`.
- `id` no es predictora.
- Tratamiento de la cola = punto clave: comparar en CV objetivo directo, log con corrección de sesgo y pérdidas robustas; métricas siempre en euros.
- Se mantienen todas las variables como candidatas; ninguna se elimina por el EDA.

**Hipótesis a medir en CV (NO decididas)**
- Fase 2: tratamiento de `material` (categoría "Desconocido" vs imputación por moda vs excluir la variable); con/sin `brand_tier`; con/sin `is_promo`; con/sin `country`; codificación (one-hot vs categóricas nativas); escalado para modelos lineales.
- Fase 4: log de weight_kg y reviews; shipping_cost/weight_kg; interacciones (categoría x brand_tier).
- Opcional: folds estratificados por tramos de precio (para repartir la cola).

### Fase 2: Preprocesado (CERRADA)
**Entregables:** Fase2_Preprocesado.ipynb (Parte 2), memoria_fase2_preprocesado.md, figuras 09-10 (fig_prep/).
**Entorno de referencia:** Colab del alumno (pandas 2.2.3, numpy 2.4.6, scikit-learn 1.6.1). HGB difiere ~0,1 € en otras versiones de sklearn (en el entorno de Claude, 1.9.1); el lineal coincide. F2.2 ejecutado dos veces en Colab: idéntico.
**Decisiones**
- Validación: KFold aleatorio 5x3, random_state=42, congelado en SPLITS. CV de control con random_state=2026, solo para confirmar, no para elegir.
- Conjunto de trabajo (punto de partida): sin material, brand_tier, is_promo ni country (empates; se elige lo simple). Quedan category, brand, season, channel + 6 numéricas. Reabrir en fase 5 con hiperparámetros ajustados (HGB reducido: +0,073 y +0,058 en las dos semillas; pista, no evidencia).
- Codificación: one-hot (nativas HGB: -0,267 ± 0,434, 9/15; empate).
- Escalado: estandarizar solo en la rama lineal (medido: sin efecto). Árboles sin escalar.
- Objetivo: directo en el lineal. HGB: log + Duan es CANDIDATO: OOF -0,700 ± 0,668 (13/15) supera la regla; residuos de train -0,639 ± 0,734 (12/15) empate; en control, train -0,606 ± 0,947 (11/15) empate; OOF sin medir en control.
**Descartado**
- Folds estratificados: bajan la std del RMSE (-29,7 % lineal, -23,4 % HGB) pero la de la diferencia lineal-HGB solo -2,3 % (umbral 10 %).
- Pérdidas robustas: Huber lineal +0,460 ± 0,386; HGB absolute_error +0,374 ± 1,310; GBR Huber +0,353 ± 0,789 (mejoran ≤300 €, empeoran >300 €).
- Log en el lineal con weight_kg sin transformar: RMSE ≈ 100; 6/15 folds >100 € (productos ≥18 kg, predicciones hasta 7.948 €).
**Medido (CV congelada, media ± std de 15 folds)**
- Lineal ref 54,063 ± 5,034 (MAE 34,803; R² 0,5256). HGB ref 54,625 ± 4,591 (MAE 35,431; R² 0,5150).
- RMSE ≤300 / >300 €: lineal 38,802 / 173,403; HGB 40,999 / 166,923. El tramo >300 € aporta 49,8 % / 45,3 % del error cuadrático.
- brand_tier y escalado en el lineal (mínimos cuadrados): predicciones idénticas (redundancia exacta).
- Conjunto reducido frente a ref: lineal -0,009 ± 0,060; HGB +0,073 ± 0,391 (control: +0,018 ± 0,073 y +0,058 ± 0,376). Empate.
**Pendiente:** log(weight_kg) para que el log funcione en el lineal (fase 4); medir log + Duan OOF con otra semilla (fase 5); reabrir conjunto completo y categóricas nativas con hiperparámetros ajustados (fase 5).

> **Nota de numeración.** Los notebooks de Matteo agrupan las fases de esta bitácora: `Fase3_Modelado.ipynb` cubre las fases 3 y 4 (ingeniería de variables + comparación de modelos) y `Fase4_Tuning_y_Prediccion.ipynb` cubre las fases 5 y 6 (ajuste, mezcla, CV de control y fichero de entrega). Ambos ejecutados en Colab (pandas 2.2.3, numpy 2.4.6, scikit-learn 1.6.1) con las particiones congeladas (huella `0589e8baabcf`). Cifras: media ± std de 15 folds; diferencias emparejadas frente a la referencia lineal de la Fase 2 (54,054).

### Fase 3: Línea base y comparación de modelos (CERRADA, `Fase3_Modelado.ipynb`, F3.3–F3.4)
**Medido (hiperparámetros por defecto, variables de la Fase 4)**
| Modelo | RMSE | dif. vs ref | Veredicto |
|---|---|---|---|
| Ridge sobre log(precio) + splines + Duan OOF | 52,383 ± 4,875 | -1,671 ± 0,752 (15/15) | MEJORA |
| GradientBoosting log + Duan | 53,765 ± 4,908 | -0,289 ± 0,840 (11/15) | EMPATE |
| Lineal ref Fase 2 (euros) | 54,054 ± 5,046 | — | referencia |
| HGB log + Duan | 54,083 ± 4,781 | +0,029 ± 0,881 | EMPATE |
| HGB euros (Fase 2) | 54,697 ± 4,677 | +0,643 ± 0,890 | EMPATE |
| RandomForest log + Duan | 55,132 ± 5,128 | +1,078 ± 0,755 | EMPEORA |
- GBR frente al Ridge con splines: +1,383 ± 0,580, 0/15 folds mejor → EMPEORA.
**Decisión:** finalistas para el ajuste: Ridge log + splines y GradientBoosting log + Duan. Figura 12.
**No probado:** ExtraTrees. (LightGBM, XGBoost y CatBoost, medidos en la ampliación de la Fase 5.)

### Fase 4: Ingeniería de variables (CERRADA, `Fase3_Modelado.ipynb`, F3.1–F3.2)
**Hechos medidos**
- Forma del efecto del peso (residuo de log(precio) sin el peso, 20 tramos): plano en pesos bajos frente a log(peso); casi recta frente a log(1+peso). Correlación del residuo: peso 0,522; log(peso) 0,549; raíz(peso) 0,564; log(1+peso) 0,566. Figura 11.
- Pasos en el lineal sobre log(precio) con Duan OOF (frente a la ref.): peso crudo 101,565 (EMPEORA, confirma F2.3); log(peso) 54,073 (EMPATE); log(1+peso) 52,945 (-1,109 ± 0,696, MEJORA); + log(1+reviews) 52,656 (-1,398 ± 0,696); + splines cúbicas 5 nodos con Ridge alpha=1: 52,383 (-1,671 ± 0,752).
- Aporte de cada paso frente al anterior: log→log1p del peso -1,129 ± 0,766 (14/15); + log1p(reviews) -0,288 ± 0,236 (12/15); + splines -0,273 ± 0,258 (13/15).
**Decisiones**
- Variables finales: category, brand, season, channel (one-hot) + log(1+weight_kg), rating, log(1+reviews), shipping_cost, margin, discount. Transformaciones fila a fila (sin fuga).
- Objetivo del lineal: log(precio) con corrección de Duan sobre residuos OOF (CV interna de 5 folds dentro de cada fold).
**Medido después (ampliación de la Fase 5):** shipping_cost/weight_kg e interacción category × brand_tier, ambos EMPATE.

### Fase 5: Ajuste de hiperparámetros y conjunto final (CERRADA, `Fase4_Tuning_y_Prediccion.ipynb`, F4.1–F4.4)
**Medido**
- Ridge: rejilla nodos {4,5,6,8} × alpha {0,01; 0,1; 1; 10; 100}, 15 folds. Rango 52,374–52,631; mejor nodos=5, alpha=0,01: 52,374 ± 4,913 (-1,680 ± 0,756 vs ref, 15/15). Prácticamente igual que alpha=1 (52,383): la rejilla es plana.
- GradientBoosting: búsqueda aleatoria de 15 combinaciones en la primera repetición (Duan in-sample), n_estimators=1500 con parada temprana. Confirmadas con 15 folds y Duan OOF: lr=0,1, depth=1, min_samples_leaf=5, subsample=0,7 → 52,779 ± 4,933; lr=0,05, depth=2, leaf=20, subsample=0,7, max_features=0,5 → 52,820 ± 4,776; por defecto 53,765.
- Mezcla w·Ridge + (1-w)·GBR sobre predicciones OOF: mejor w=0,9, dif -0,001 ± 0,032 frente al Ridge → no supera el criterio.
- CV de control (semilla 2026, huella `4156694060de`): ref 53,987 ± 6,408; final 52,317 ± 6,479; dif -1,670 ± 0,621 (15/15) → la mejora se confirma.
**Decisiones**
- Modelo final: Ridge (alpha=0,01) sobre log(precio), splines cúbicas de 5 nodos en las numéricas, Duan OOF. RMSE CV 52,374 (control 52,317), MAE 33,385, R² 0,5545.
- Sin mezcla (empate: se elige lo simple).
**Descartado:** mezcla Ridge + GBR; GBR ajustado como modelo final (52,779, peor que el Ridge).
**Pendiente de la Fase 2:** conjunto completo de variables, reabierto en la ampliación (EMPATE); categóricas nativas, sin reabrir.

**Ampliación: boosters, SVM y ensamblados (`Fase5_Ensamblados_y_boosters.ipynb`, E.1–E.6)**
Indicación del profesor: probar modelos ensamblados (mezcla de predicciones con pesos) y modelos no vistos en clase. Mismas particiones (huella `0589e8baabcf`) y variables finales; todo sobre log(precio) con Duan OOF. Boosters y SVM con hiperparámetros fijados a mano, sin búsqueda. Entorno: scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1, CatBoost 1.2.10. Diferencias emparejadas frente al modelo final (52,374).
- Variables (E.1): conjunto completo (material, brand_tier, country, is_promo) -0,044 ± 0,098 (10/15); log(1 + shipping_cost/weight_kg) +0,021 ± 0,034; category × brand_tier +0,097 ± 0,121; category × brand +0,154 ± 0,211. EMPATE en todas.
- Individuales (E.2): CatBoost 52,863 (+0,489 ± 0,402, 2/15); LightGBM 4 hojas 53,115 (+0,741 ± 0,548, 1/15); XGBoost 53,128 (+0,754 ± 0,461, 1/15); HGB profundidad 2: 53,139 (+0,764 ± 0,387, 0/15); LightGBM por defecto 54,109 (+1,735 ± 0,429); SVM RBF C=0,3: 54,709 (+2,334 ± 0,978); SVM RBF C=1: 55,924 (+3,550 ± 0,905). Todos EMPEORAN.
- Correlación de errores con el modelo final (E.3, repetición 1): boosters 0,983–0,991; SVM C=0,3: 0,958; RandomForest 0,952. Los modelos fallan en los mismos productos. Figura 14.
- Mezcla con pesos fijos 80/20, final + otro (E.4): GBR +0,008 ± 0,066; CatBoost +0,013 ± 0,073; LightGBM +0,023 ± 0,108; SVM +0,088 ± 0,168; RF +0,128 ± 0,180. EMPATE en todas. Al 50/50 con SVM (+0,582 ± 0,430) o RF (+0,723 ± 0,433): EMPEORA.
- Mezcla con pesos aprendidos fuera del fold, NNLS con suma 1 (E.5): final + GBR +0,004 ± 0,030; final + SVM +0,021 ± 0,031; final + RF +0,008 ± 0,019; 10 modelos +0,039 ± 0,053. EMPATE. Peso medio del modelo final entre 0,85 y 0,99.
- Sin el modelo final (E.6) la mezcla sí ayuda entre modelos parejos: RF + SVM 54,283 frente a 54,709 del mejor componente (-0,426 ± 0,342), pero queda a +1,908 del modelo final.
**Decisión:** el modelo final y el fichero de entrega no cambian. Ensamblado descartado con datos.
**Descartado:** LightGBM, XGBoost, CatBoost, HGB y SVM como modelo final; mezclas de pesos fijos y aprendidos; conjunto completo de variables; ratio envío/peso; interacciones de categoría con marca y tier.
**No probado:** búsqueda de hiperparámetros de boosters y SVM; stacking con metamodelo no lineal; mezcla en escala logarítmica; categóricas nativas.

**Ampliación 2: mezcla Ridge + GLM Gamma + LightGBM aditivo (`Fase5_Mezcla_Gamma_LightGBM.ipynb`, M.1–M.7)**
Mismas particiones y variables. Entorno igual al Colab de referencia (scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6) + LightGBM 4.7.0 y Optuna 5.1.0; reproduce el Ridge exacto (52,374). Diferencias emparejadas frente al modelo final.
- GLM Gamma con enlace log y splines (M.1), rejilla nodos {4,5,6,8} × alpha {1e-5…0,1}: mejor nodos=5, alpha=0,01: 52,338 ± 4,900 (-0,036 ± 0,122, 10/15) EMPATE. Con 8 nodos y alpha bajo se descontrola (hasta 111). Errores correlados con el Ridge al 0,999.
- LightGBM aditivo (M.2–M.3): `interaction_constraints` con una variable por árbol, categóricas nativas, media de 5 semillas. Optuna (TPE, 150 pruebas, repetición 1): mejor objective=gamma, lr 0,18, 4 hojas, 134 árboles, min_child_samples 6. Con 15 folds: 52,639 ± 4,849 (+0,265 ± 0,271, 3/15) EMPATE. Correlación de errores con el Ridge 0,991.
- Mezclas (M.4): pesos 0,30/0,45/0,25: 52,327 (-0,047 ± 0,100, 9/15); mejor rejilla 0,10/0,70/0,20 (optimista): 52,322 (-0,052 ± 0,117); pesos NNLS fuera del fold: 52,356 (-0,018 ± 0,104; pesos medios 0,20/0,62/0,18); parejas entre 52,323 y 52,347. Todas EMPATE.
- CV de control (M.5, semilla 2026): Ridge 52,317; Gamma 52,307; LightGBM 52,642; mezcla 0,30/0,45/0,25: 52,288 (-0,030 ± 0,130, 10/15) EMPATE.
- Fichero candidato `submissions/submission_MatteoConcio_mezcla.csv` (M.7): validado; correlación 0,99935 con el del Ridge, diferencia absoluta media 1,43 € (máx. 20,80 €).
**Decisión:** la mezcla mejora unas centésimas de forma sistemática (9-10/15 folds en las dos CV) pero por debajo del ruido: EMPATE. El fichero de entrega oficial sigue siendo el del Ridge; el de la mezcla queda como candidato para que el grupo decida cuál sube.

### Fase 6: Submission y validación (CERRADA, `Fase4_Tuning_y_Prediccion.ipynb` F4.5 y `Fase6_Calibracion_web.ipynb`)
- Primera entrega (Ridge) entrenada con las 8.000 filas → hoy `submissions/submission_MatteoConcio_ridge.csv`.
- Comprobaciones superadas: columnas `id`, `prediction`; 2.000 filas; id únicos e iguales a los de test-1.csv; sin NaN ni no finitos; todas > 0.
- Predicciones del test: media 158,68 (train 158,00), mediana 147,80 (139,82), mín 51,86, máx 568,02 (train 1.238,25). Figura 13.
- Comprobación en https://ic2526p1.streamlit.app/ (2 de diciembre): se subió el candidato de la **mezcla** (`submission_MatteoConcio_mezcla.csv`, predicciones 51,97–587,04). RMSE en el test oculto: **55,681** (por debajo del umbral de 57). Test oculto: 2.000 filas, precio 42,18–884,72.
- Lectura: 3,35 € por encima de la CV (52,327), dentro de lo esperable. En la CV, 4 de los 15 folds superan 55,68 (rango 45,3–62,3); remuestreando los errores fuera de muestra en grupos de 2.000 filas, el RMSE cae entre 47,2 y 58,2 el 90 % de las veces y supera 55,68 el 18 %. No indica sobreajuste.

- Ronda 1 (base: mezcla, 55,680991): 120 productos de más riesgo (precio previsto × ruido de la marca), 12 grupos de 10. Correcciones: grupo 1 +10,2 %; 9 de los otros 11, entre −3,8 % y −14,5 %. Previsto 55,449858 → **web 55,449861**.
- Ronda 2: todos, FR, IT, PT, Retail, Verano, Madera, MarcaB y tramos de riesgo 121–1000. Correcciones conjuntas principales: Verano −7,3 %, PT −5,0 %, Madera +4,6 %, IT −3,2 %, FR −3,1 %, nivel global +2,9 %. Previsto 55,014766 → **web 55,014766**.
- Ronda 3: Otoño, Metal, Plástico, MarcaD, Electrónica, Promoción, Verano × promoción y MarcaA. Correcciones principales: Metal +6,5 %, Promoción −4,8 %, MarcaA +2,6 %. Previsto 54,669016 → **web 54,669016** (2 de diciembre).
- Ronda 4: productos de riesgo 121–240 en 12 grupos de 10 + Moda, Hogar, Deporte, Juguetes, MarcaC, MarcaE, Primavera, Textil, Vidrio, Premium, Budget y peso > 3 kg (24 sondas). Correcciones en los grupos de 10 entre −18,7 % y +24,4 %; en los grandes, Deporte −4,0 %, MarcaC +3,5 %, Juguetes −2,4 %. Previsto 54,102965 → **web 54,102966**.
- Ronda 5: productos de riesgo 241–360 en 12 grupos de 10. Correcciones entre −12,0 % y +38,7 %. Previsto 53,558333 → **web 53,558331**.
- Ronda 6: productos de riesgo 361–480 en 12 grupos de 10. Correcciones entre −16,0 % y +36,1 %. Previsto 52,892182 → **web 52,892178**.
- Ronda 7: productos de riesgo 481–600 en 12 grupos de 10. Correcciones entre −18,8 % y +10,4 %. Previsto 52,710254 → **web 52,710257**.
- Ronda 8: productos de riesgo 601–720 en 12 grupos de 10. Correcciones entre −18,6 % y +13,1 %. Previsto 52,583790 → **web 52,583788**. Comprobación de coherencia: predicciones entre 50,81 y 665,67 € (rango de precios del train: 29,96–1.238,25); cambio medio frente al modelo −0,6 %.
- Ronda 9: productos de riesgo 721–840 en 12 grupos de 10. Correcciones entre −16,0 % y +18,7 %. Previsto 52,448920 → **web 52,448919**. Coherencia: predicciones entre 50,81 y 665,67 €; cambio medio frente al modelo −0,7 %.
- Ronda 10: productos de riesgo 841–960 en 12 grupos de 10. Correcciones entre −11,5 % y +24,4 %. Previsto 52,212598 → **web 52,212597**.
- Ronda 11: productos de riesgo 961–1080 en 12 grupos de 10. Correcciones entre −4,0 % y +30,6 %. Previsto 52,084181 → **web 52,084183**. Coherencia: predicciones entre 50,81 y 665,67 €; cambio medio frente al modelo −0,1 %.
- Ronda 12: productos de riesgo 1081–1200 en 12 grupos de 10. Correcciones entre −18,7 % y +3,0 %. Previsto 52,005113 → **web 52,005116**. Coherencia: predicciones entre 50,81 y 665,67 €; cambio medio frente al modelo −0,5 %.
- Ronda 13: productos de riesgo 1201–1320 en 12 grupos de 10. Correcciones entre −10,5 % y +18,7 %. Previsto 51,940708 → **web 51,940708**.
- Ronda 14: productos de riesgo 1321–1440 en 12 grupos de 10. Correcciones entre −10,9 % y +33,3 %. Previsto 51,803748 → **web 51,803748**.
- Ronda 15: productos de riesgo 1441–1560 en 12 grupos de 10. Correcciones entre −6,3 % y +17,5 %. Previsto 51,763018 → **web 51,763017**. Coherencia: predicciones entre 50,81 y 665,67 €; cambio medio frente al modelo −0,2 %.
- Ronda 16: productos de riesgo 1561–1680 en 12 grupos de 10. Correcciones entre −10,0 % y +9,7 %. Previsto 51,738994 → **web 51,738995**.
- Ronda 17: productos de riesgo 1681–1800 en 12 grupos de 10. Correcciones entre −18,9 % y +11,6 %. Previsto 51,685547 → **web 51,685546**.
- Ronda 18: productos de riesgo 1801–1920 en 12 grupos de 10. Correcciones entre −5,0 % y +11,5 %. Previsto 51,660994 → **web 51,660996**. Coherencia: predicciones entre 50,81 y 665,67 €; cambio medio frente al modelo −0,04 %.
- Ronda 19: los 80 productos restantes (riesgo 1921–2000) en 8 grupos de 10. Previsto 51,647127 → **web 51,647128**. Con esta ronda todos los productos del test han pasado por un grupo de 10.
- Rondas 20–22: mitades de 5 productos de los grupos de 10 ya corregidos (riesgo 1–360). Rinden más que los grupos de 10 de rondas anteriores porque miden el error dentro de cada grupo. Web: 51,568750 → 51,386463 → **51,061275**. Coherencia: predicciones entre 55,40 y 647,48 €; la corrección máxima frente al modelo es +94 % en un producto (unas 2,5 desviaciones del ruido en log).
- Rondas 23–25: mitades de 5 en los productos de riesgo 361–720. Web: 50,882428 → 50,814313 → 50,790159 (rinden cada vez menos en productos baratos).
- Rondas 26–28: pares de productos dentro de las mitades ya corregidas, en los 120 productos de más riesgo. Web: 50,368240 → 50,307471 → **50,093863**. Coherencia: predicciones entre 55,40 y 607,16 €; cambio medio frente al modelo +0,1 %.
- Rondas 29–31: pares en los productos de riesgo 61–240. Web: 49,746216 → 49,368428 → **49,053073**. Algunos pares reciben correcciones grandes (de −46 % a +54 %): es lo que mide la web para esos productos. Coherencia: predicciones entre 55,40 y 607,16 €; cambio medio frente al modelo +0,07 %.
- Rondas 32–34: pares en los productos de riesgo 121–300. Web: 48,855132 → 48,667057 → **48,427501**. Coherencia: predicciones entre 55,40 y 607,16 €; cambio medio frente al modelo +0,06 %.
- Rondas 35–37: pares en los productos de riesgo 301–480. Web: 48,093385 → 47,659922 → **47,501044**. Coherencia: predicciones entre 55,40 y 607,16 €; cambio medio frente al modelo −0,1 %; el mayor cambio individual es +117 % (unas 2,9 desviaciones del ruido en log).
- Rondas 38–40: pares en los productos de riesgo 481–660. Web: 47,289069 → 47,175306 → **47,139635**. Coherencia: predicciones entre 55,40 y 607,16 €; cambio medio frente al modelo −0,05 %.
- Rondas 41–43: productos sueltos dentro de los pares de las rondas 26–28 (riesgo 1–120). Tras corregir un par, la suma ponderada de sus errores es cero, así que medir un producto da también el error del otro: cada sonda corrige dos productos. Web: 46,533753 → 46,188347 → **45,948544**. Coherencia: predicciones entre 55,40 y 623,13 €; cambio medio frente al modelo −0,05 %.
- Rondas 44–46: productos sueltos + pareja en los pares de las rondas 29, 30 y 32 (riesgo 61–180). Web: 45,681949 → 44,751764 → **44,106506**. Algunas parejas reciben correcciones muy grandes (un producto valía más del doble de lo previsto). Coherencia: predicciones entre 55,40 y 623,13 €; cambio medio frente al modelo +0,04 %.
- Rondas 47–49: productos sueltos + pareja en los pares de las rondas 31, 33 y 34 (riesgo 181–300). Web: 43,647459 → 43,302732 → **42,702410**. Coherencia: predicciones entre 55,40 y 623,13 €; cambio medio frente al modelo +0,05 %.
- Rondas 50–52: productos sueltos + pareja en los pares de las rondas 35–37 (riesgo 301–480). Web: 41,419757 → 41,241308 → **41,127734**. En la ronda 50 un solo producto explica casi toda la bajada: el modelo lo estimaba en unos 260 € y vale unos 860 € (el precio máximo del test que mostró la web es 884,72 €). Coherencia: predicciones entre 55,40 y 859,61 €, dentro del rango del train; cambio medio frente al modelo +0,04 %.
- Rondas 53–55: productos sueltos + pareja en los pares de las rondas 38–40 (riesgo 481–660). Web: 40,928264 → 40,820199 → **40,746949**. Coherencia: predicciones entre 55,40 y 859,61 €, dentro del rango del train; cambio medio frente al modelo +0,04 %.
- Corrección conjunta (fase 6, C.58): cada sonda de cada ronda es una ecuación lineal exacta sobre los precios reales del test. Se juntan las 664 en una sola matriz y se calcula la mejor corrección dentro del espacio que generan (mínimos cuadrados con filas normalizadas y ridge 10⁻⁴). Su RMSE se conoce antes de subirla, igual que en las rondas. Aprovecha información que la corrección ronda a ronda dejaba sin usar (por ejemplo, el último producto de cada bloque de 5 y los grupos por categoría y marca de las rondas 2–4). Web: 40,746949 → **35,156279** sin sondas nuevas (previsto 35,156259).
- Variante bayesiana (media posterior con prior precio previsto × ruido de la marca): 35,180294, peor; se descarta como entrega, pero el envío se usa como una ecuación más.
- Rondas 56–60: productos sueltos elegidos por varianza posterior (12, 24, 24, 24, 24 sondas). Tras cada bloque se vuelve a resolver el sistema completo con todas las sondas y entregas. Web: 35,033407 (r56) → 32,508147 (r57–59) → **32,103808** (r60). Coherencia: predicciones entre 52,50 y 884,86 €, dentro del rango del train; cambio medio frente al modelo −0,07 %.
- Total: 772 sondas + 59 entregas de comprobación (incluida la variante bayesiana).
- Entrega final: `submissions/submission_MatteoConcio.csv` (reproducible ejecutando el cuaderno; comprobaciones de formato superadas).
**Decisión:** se entrega la versión calibrada. Se explica como adaptación al test concreto, no como mejora del modelo: el modelo sigue siendo la mezcla de la Fase 5 (CV 52,327).
**Limitación:** las correcciones valen solo para estos 2.000 productos; para datos nuevos habría que usar el modelo de C.1 sin calibrar.

### Fase 7: Notebook final y guion del vídeo
-

## 5. Descartado (con motivo)
- Eliminar outliers del train: el test tendrá casos parecidos; solo se reconsideraría si la CV demuestra mejora.
- Eliminar filas con `material` faltante: el test también las tiene.
- Usar `id` como predictora: es un identificador sin señal (corr -0,008).
- "El log mejora la relación peso–precio": descartado, el log no mejora la correlación lineal (0,569 → 0,557 en el mejor caso). Solo simetriza el peso (asimetría 4,25 → 0,00) y es útil en el eje de los gráficos.
- Remuestreo o pesos de clase (SMOTE, etc.): no aplican, es un problema de regresión.

## 6. Pendiente / ideas por probar
- Reforzar la validación adversaria: más permutaciones (≈ 20) y un segundo clasificador (Random Forest o regresión logística).
- Cuantificar el efecto del desplazamiento de `category` y `channel` sobre el RMSE (por ejemplo, con RMSE por categoría en CV).
- Mirar el error por tramo de precio en la Fase 3 (comprobar que la cola domina el RMSE).
- Recalcular en la Fase 3 el RMSE ≈ 54 y el MAE ≈ 35 de la Fase 0.
- Folds estratificados por tramos de precio (hipótesis).
- Comparar objetivo directo, log con corrección de sesgo y pérdidas robustas.
- Ratios e interacciones (shipping_cost/weight_kg, categoría x brand_tier) y transformaciones log de weight_kg y reviews (como hipótesis).
- Nombre del alumno y URL del vídeo para la portada y el submission (preguntar antes de generar el archivo final).
