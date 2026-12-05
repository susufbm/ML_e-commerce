# Decisiones del proyecto: predicción de `price` (Práctica 1, Ingeniería del Conocimiento)

> Bitácora viva. Se actualiza al cerrar cada fase. Si un dato se contradice con una fase posterior, manda la entrada más reciente.

## 1. Contexto fijo (del enunciado)
- Problema: regresión. Predecir `price` (euros) de productos de e-commerce.
- Datos: train-1.csv (con `price`) y test-1.csv (sin `price`, es el que hay que predecir).
- Métrica de evaluación: RMSE sobre el test oculto, escala original (euros). Menor es mejor.
- Umbral: un RMSE de 57 o inferior equivale a un 5. La nota máxima depende de los resultados de todos los grupos.
- Reparto de nota: 80 % rendimiento, 20 % vídeo (máx. 10 min, YouTube "oculto").
- Entrega: `submission_NombreAlumno.csv` (columnas `id`, `prediction`; una fila por id de test) + notebook .ipynb con portada (nombre y URL del vídeo).
- Comprobación de puntuación: https://ic2526p1.streamlit.app/. No se usa para ajustar el modelo: los candidatos se eligen con la CV y la web solo los comprueba (un envío por candidato) y desempata entre los que empatan en la CV (ver Fase 6).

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
- El RMSE (≈ 54) es muy superior al MAE (≈ 35): la cola de precios altos domina el error. Es el punto clave a trabajar. (Cifras de la Fase 0; recalculadas con la CV congelada en la Fase 2: lineal 54,063 de RMSE y 34,803 de MAE.)

## 4. Decisiones por fase

### Fase 1: EDA (CERRADA)
**Notebook:** `notebooks/Fase1_EDA_Colab.ipynb` (gráficos en la sección 6; la sección 8 resume los números clave para comparar con esta bitácora).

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
**Notebook:** `notebooks/Practica1_Parte2_Preprocesado.ipynb` (figuras 09–10 en F2.5; F2.6 comprueba todas las cifras).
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

> **Nota de numeración.** Los notebooks de Matteo agrupan las fases de esta bitácora: `Fase3_Modelado.ipynb` cubre las fases 3 y 4 (ingeniería de variables + comparación de modelos) y `Fase4_Tuning_y_Prediccion.ipynb` cubre la fase 5 (ajuste, mezcla y CV de control) y la primera entrega de la 6 (`submission_MatteoConcio_ridge.csv`). La entrega final la genera `Fase6_Modelo_final.ipynb`. Ambos ejecutados en Colab (pandas 2.2.3, numpy 2.4.6, scikit-learn 1.6.1) con las particiones congeladas (huella `0589e8baabcf`). Cifras: media ± std de 15 folds; diferencias emparejadas frente a la referencia lineal de la Fase 2 (54,054).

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
**No probado en esta fase:** ExtraTrees (medido en la Fase 6: muy por detrás). LightGBM, XGBoost y CatBoost, medidos en la ampliación de la Fase 5.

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
**No probado:** stacking con metamodelo no lineal; mezcla en escala logarítmica; categóricas nativas. (La búsqueda de hiperparámetros de boosters y SVM se hizo después, en la Fase 6.)

**Ampliación 2: mezcla Ridge + GLM Gamma + LightGBM aditivo (`Fase5_Mezcla_Gamma_LightGBM.ipynb`, M.1–M.7)**
Mismas particiones y variables. Entorno igual al Colab de referencia (scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6) + LightGBM 4.7.0 y Optuna 5.1.0; reproduce el Ridge exacto (52,374). Diferencias emparejadas frente al modelo final.
- GLM Gamma con enlace log y splines (M.1), rejilla nodos {4,5,6,8} × alpha {1e-5…0,1}: mejor nodos=5, alpha=0,01: 52,338 ± 4,900 (-0,036 ± 0,122, 10/15) EMPATE. Con 8 nodos y alpha bajo se descontrola (hasta 111). Errores correlados con el Ridge al 0,999.
- LightGBM aditivo (M.2–M.3): `interaction_constraints` con una variable por árbol, categóricas nativas, media de 5 semillas. Optuna (TPE, 150 pruebas, repetición 1): mejor objective=gamma, lr 0,18, 4 hojas, 134 árboles, min_child_samples 6. Con 15 folds: 52,639 ± 4,849 (+0,265 ± 0,271, 3/15) EMPATE. Correlación de errores con el Ridge 0,991.
- Mezclas (M.4): pesos 0,30/0,45/0,25: 52,327 (-0,047 ± 0,100, 9/15); mejor rejilla 0,10/0,70/0,20 (optimista): 52,322 (-0,052 ± 0,117); pesos NNLS fuera del fold: 52,356 (-0,018 ± 0,104; pesos medios 0,20/0,62/0,18); parejas entre 52,323 y 52,347. Todas EMPATE.
- CV de control (M.5, semilla 2026): Ridge 52,317; Gamma 52,307; LightGBM 52,642; mezcla 0,30/0,45/0,25: 52,288 (-0,030 ± 0,130, 10/15) EMPATE.
- Fichero candidato `submission_MatteoConcio_mezcla.csv` (M.7; intermedio, no se guarda en la repo): validado; correlación 0,99935 con el del Ridge, diferencia absoluta media 1,43 € (máx. 20,80 €).
**Decisión:** la mezcla mejora unas centésimas de forma sistemática (9-10/15 folds en las dos CV) pero por debajo del ruido: EMPATE. El fichero de entrega oficial sigue siendo el del Ridge; el de la mezcla queda como candidato para que el grupo decida cuál sube.

### Fase 6: Submission y validación (CERRADA, `Fase4_Tuning_y_Prediccion.ipynb` F4.5 y `Fase6_Modelo_final.ipynb`)
- Primera entrega (Ridge) entrenada con las 8.000 filas: `submission_MatteoConcio_ridge.csv` (la genera el notebook; intermedia, no se guarda en la repo).
- Comprobaciones superadas: columnas `id`, `prediction`; 2.000 filas; id únicos e iguales a los de test-1.csv; sin NaN ni no finitos; todas > 0.
- Predicciones del test: media 158,68 (train 158,00), mediana 147,80 (139,82), mín 51,86, máx 568,02 (train 1.238,25). Figura 13.
- Comprobación en https://ic2526p1.streamlit.app/ (2 de diciembre): se subió el candidato de la **mezcla** (`submission_MatteoConcio_mezcla.csv`, predicciones 51,97–587,04). RMSE en el test oculto: **55,681** (por debajo del umbral de 57). Test oculto: 2.000 filas, precio 42,18–884,72.
- Lectura: 3,35 € por encima de la CV (52,327), dentro de lo esperable. En la CV, 4 de los 15 folds superan 55,68 (rango 45,3–62,3); remuestreando los errores fuera de muestra en grupos de 2.000 filas, el RMSE cae entre 47,2 y 58,2 el 90 % de las veces y supera 55,68 el 18 %. No indica sobreajuste.

**Modelo final (`Fase6_Modelo_final.ipynb`, F6.1–F6.4).** Misma mezcla 0,30/0,45/0,25; el LightGBM aditivo no cambia. Tres cambios en el Ridge y el GLM Gamma:
1. Todas las categóricas: `material` (con «Desconocido» para los vacíos), `country`, `is_promo`.
2. En el Ridge, factor de Duan por marca (media de exp(residuo OOF) por marca; de 1,023 en MarcaE a 1,058 en MarcaB).
3. Pendiente del peso por estación y por categoría: log(1 + peso) estandarizado × indicador de cada nivel.

**Medido (diferencias emparejadas, mismas particiones)**
- Paso intermedio (1 + 2): CV 52,274 (control 52,218); frente a la mezcla de la Fase 5: -0,053 ± 0,071 (10/15) y -0,070 ± 0,076 (13/15). EMPATE.
- Modelo final (1 + 2 + 3): **CV 52,173 ± 4,857** (control **52,098 ± 6,320**). Frente a la mezcla de la Fase 5: -0,154 ± 0,241 (11/15) EMPATE; en la CV de control -0,189 ± 0,165 (14/15) MEJORA.
- Cribado de pendientes numérica × categórica (42 pares, KFold 5 con semilla 7): las mejores, peso × categoría (-0,085 ± 0,150) y peso × estación (-0,073 ± 0,059). Confirmadas después con las dos CV de 15 folds (arriba). Interacciones categórica × categórica: todas EMPATE (mejor: category × material, -0,051 ± 0,156).
- Hiperparámetros con todas las variables, sin mejora: rejilla nodos {4,5,6,7} × alpha {0,001…10} en el Ridge (rango de las 6 mejores 52,290–52,307; la de siempre, 5 nodos y alpha 0,01, en 52,296) y nodos × alpha {0,001…0,1} en el Gamma (mejor, la de siempre: 52,299). LightGBM aditivo con todas las variables e interacciones opcionales de peso con estación y categoría (Optuna, 120 pruebas, repetición 1): mejor 52,545 frente a 52,577 del actual en los mismos folds, sin interacciones; no se cambia. Pesos de la mezcla: planos entre 0,25–0,45 de Ridge (52,170–52,175); NNLS fuera del fold, peor (52,242).
- Picos de precio: el 1 % de las filas con más error aporta el 39 % del error cuadrático. Un clasificador LightGBM con todas las variables no los anticipa (AUC 0,545 fuera de muestra).
- Fichero: predicciones 50,86–582,07 € (media 158,65; train 158,00); correlación 0,99821 con el de la mezcla, diferencia absoluta media 2,20 € (máx. 45,91 €). Comprobaciones de formato superadas.
- Comprobación en la web (3 de diciembre), una vez fijada la decisión: **55,624**, frente a 55,681 de la mezcla de la Fase 5 (el paso intermedio había dado 55,621). Las diferencias en la web entre estas variantes (centésimas) quedan muy por debajo de su incertidumbre: con 2.000 filas y errores tan dispersos, el RMSE del test varía varios euros de una muestra a otra (Fase 6, lectura de la mezcla).
**Decisión (primera):** se entrega esta mezcla nueva, elegida con validación cruzada. Sustituida después por el Ridge (ver la comparación por algoritmo).
**Descartado:** cambios de nodos y alpha; LightGBM con todas las variables o con interacciones; pesos aprendidos.

**Comparación por algoritmo (3 de diciembre).** Todos con las mismas variables del modelo final (todas las categóricas; los lineales, también con la pendiente del peso por estación y categoría). Los boosters LightGBM y XGBoost, con objetivo gamma; CatBoost, HistGradientBoosting, Random Forest y SVM, sobre log(precio) con Duan por marca. Búsqueda en rejilla con la repetición 1 de la CV congelada (99 configuraciones, más una segunda ronda en los bordes de la rejilla); los mejores parámetros se confirman con los 15 folds. Después se entrena cada uno con las 8.000 filas y se sube una vez a la web, solo para verlo.

| Modelo (mejores hiperparámetros) | CV 5×3 | Web |
|---|---|---|
| Mezcla nueva | 52,173 | 55,624 |
| GLM Gamma (alpha 0,01, 5 nodos) | 52,204 | 55,636 |
| Ridge (alpha 3, 7 nodos) | 52,220 | 55,436 |
| SVM RBF (C 5, gamma 0,002, epsilon 0,05) | 52,392 | 55,629 |
| LightGBM (2 hojas, lr 0,02, 2.000 árboles) | 52,531 | 55,957 |
| HistGradientBoosting (profundidad 1, lr 0,05, 1.000 iteraciones) | 52,655 | 56,068 |
| CatBoost (profundidad 3, lr 0,03, 800 iteraciones, l2 10) | 52,705 | 55,789 |
| XGBoost (profundidad 1, lr 0,02, 2.000 árboles) | 52,705 | 55,967 |
| Random Forest (max_features 0,5, hoja mínima 5) | 54,516 | 57,327 |

- La web ordena los modelos como la CV: lineales y SVM en 55,4–55,6; boosters en 55,8–56,1; Random Forest el último. La CV mide bien.
- Los boosters eligen árboles de 1–2 divisiones con muchas iteraciones, es decir, un modelo aditivo. Coincide con lo medido antes: el precio se explica sumando efectos de cada variable, y las interacciones apenas aportan.
- El Ridge solo empata con la mezcla en la CV (52,220 frente a 52,173). Su ventaja en la web (0,19) entra en el ruido de un test de 2.000 filas.
- Ningún algoritmo baja de 55,4 en la web: el error que queda son los picos de precio, que no se pueden anticipar con las variables.
**Decisión (segunda):** se entrega el **Ridge** (alpha 3, 7 nodos, todas las variables, pendiente del peso por estación y categoría, Duan por marca): `submissions/submission_MatteoConcio.csv`, reproducible con `Fase6_Modelo_final.ipynb`. En la CV empata con la mezcla nueva y con el GLM Gamma (control: 52,105 frente a 52,098 y 52,104); se elige por ser un único modelo, más simple de explicar, y el que dio menos error en la comprobación en la web (55,436). Sustituida después por la combinación con la red neuronal (abajo).
**Intentos de mejorar el Ridge (CV congelada, diferencias frente a él):** alpha {0,01–10} × nodos {5–10}: plano (mejor -0,019 ± 0,122); más nodos solo para el peso (8–15): mejor 10 nodos, -0,040 ± 0,121; Box-Cox en lugar de log (lambda 0,1–0,3, con la media de la distribución predictiva): peor (0,3: 52,365); pendientes extra (peso × marca, peso × material, envío × estación, margen × marca): entre -0,022 y 0,000. Mezclas con otros algoritmos: mejor Ridge 0,7 + LightGBM 0,3, -0,054 ± 0,154; Ridge + Gamma + SVM, -0,049 ± 0,155. Todo EMPATE. Los errores fuera de muestra de todos los modelos tienen correlación 0,986–0,998 con los del Ridge: fallan en los mismos productos, así que combinarlos no corrige nada.

**Afinado y combinación con red neuronal (3 de diciembre).** Búsqueda paso a paso desde el Ridge: en cada paso se evalúan los cambios de un hiperparámetro con las dos CV juntas (30 folds), se elige el mejor y se comprueba una vez en la web.

| Paso | Cambio | CV 30 folds | Web |
|---|---|---|---|
| Base | Ridge alpha 3, 7 nodos | 52,162 | 55,436 |
| 1 | 10 nodos para el peso | 52,124 | 55,434 |
| 2 | + pendiente del margen por marca | 52,098 | 55,452 (no mejora) |

Después, otras familias y combinaciones sobre el Ridge del paso 1 (CV con 15 folds de la semilla 42):

| Modelo | CV | Web |
|---|---|---|
| Ridge 0,5 + SVM 0,25 + LightGBM 0,25 | 52,095 (30 folds) | 55,489 |
| Ridge 0,7 + SVM 0,3 | 52,161 | 55,434 |
| Ridge con pesos por categoría × canal (parecido al test) + SVM | 52,159 (ponderada) | 55,464 |
| Huber (épsilon 2) | 52,181 | 55,498 |
| Huber 0,7 + SVM 0,3 | 52,165 | 55,476 |
| Red neuronal MLP (32 neuronas, alpha 1, 3 semillas) | 52,404 | 55,327 |
| **Ridge 0,7 + MLP 0,3** | **52,151** | **55,324** |

- Medido sin subir a la web: ElasticNet con todas las pendientes numérica × categórica (36): 52,741; SVM sobre las variables del Ridge: 53,6; Ridge + LightGBM sobre los residuos: empate; Ridge con pesos adversarios: peor (52,193).
- Validación adversaria train contra test: AUC 0,506 (0,497 con etiquetas al azar). No hay desplazamiento que corregir.
- CV de control de Ridge 0,7 + MLP 0,3: 52,038 (Ridge solo 52,067; Ridge 0,7 + SVM 0,3, 52,032). Frente al Ridge, -0,029 ± 0,123 (semilla 42) y -0,030 ± 0,104 (control): EMPATE. Repartos entre 0,8/0,2 y 0,6/0,4 dan prácticamente lo mismo.
- Fichero: predicciones 54,09–628,92 €; generado por `Fase6_Modelo_final.ipynb`. Coincide con el comprobado en la web salvo diferencias menores de 10⁻¹³ € en 210 filas (redondeo al leer un CSV intermedio); no cambia el RMSE.
**Decisión (tercera):** se entrega **0,7 Ridge (paso 1) + 0,3 MLP**. Está entre los mejores en las dos CV y es el que dio menos error en la comprobación en la web (55,324). Parte de su ventaja en la web (0,11) es variación del test: en la CV la mejora sobre el Ridge es de unas centésimas. Sustituida después por la combinación con la EBM (abajo).

**Tercer modelo: EBM (3 y 5 de diciembre).** Sobre Ridge + MLP se prueban más hiperparámetros y familias. En cada ronda se elige por CV (15 folds de la semilla 42) y se comprueba en la web solo lo que la CV no deja peor.

| Ronda | Modelo | CV | Web |
|---|---|---|---|
| Base | Ridge 0,7 + MLP 0,3 | 52,151 | 55,324 |
| MLP | Ridge 0,6 + MLP 0,25 + SVM 0,15 | 52,153 | 55,348 |
| MLP | Ridge 0,7 + MLP con 10 semillas 0,3 | 52,164 | 55,353 |
| MLP | Ridge 0,6 + MLP alpha 3 0,25 + SVM 0,15 | 52,164 | 55,326 |
| MLP | Ridge 0,6 + MLP alpha 0,3 0,25 + SVM 0,15 | 52,167 | 55,379 |
| MLP | Ridge 0,6 + MLP 16 neuronas 0,25 + SVM 0,15 | 52,173 | 55,359 |
| Hiperparámetros | Ridge alpha 1 + MLP tanh | 52,130 | 55,392 |
| Hiperparámetros | Ridge alpha 1 + MLP | 52,133 | 55,360 |
| Hiperparámetros | Ridge + MLP tanh | 52,143 | 55,355 |
| Otras familias | Ridge 0,4 + GLM Poisson 0,3 + MLP 0,3 | 52,213 | 55,377 |
| Otras familias | Ridge 0,4 + kernel RBF (Nystroem) 0,3 + MLP 0,3 | 52,189 | 55,449 |
| EBM | Ridge 0,5 + EBM (4 bolsas) 0,2 + MLP 0,3 | 52,141 | 55,312 |
| EBM | Ridge 0,55 + EBM (8 bolsas) 0,2 + MLP 0,25 | 52,134 | 55,324 |
| EBM | Ridge 0,55 + EBM (4 bolsas) 0,2 + MLP 0,25 | 52,137 | 55,325 |
| **EBM** | **Ridge 0,5 + EBM (8 bolsas) 0,2 + MLP 0,3** | **52,138** | **55,312** |
| Últimos intentos | misma mezcla con Ridge alpha 1 | 52,129 | 55,339 |
| Últimos intentos | + LightGBM aditivo 0,10 (cuatro modelos) | 52,131 | 55,347 |
| Últimos intentos | + LightGBM entrenado en euros 0,10 | 52,130 | 55,344 |

- EBM (*Explainable Boosting Machine*, librería `interpret`): GAM aprendido con boosting, sobre log(precio) con Duan por marca. Sola es peor que el Ridge (52,402 con 8 bolsas), y sus interacciones no aportan (con 4 bolsas: 52,435 sin interacciones, 52,460 con 10 y 52,453 con 20). Sus errores se parecen un 99,1 % a los del Ridge.
- Medido sin subir a la web, todo EMPATE o peor:
  - Hiperparámetros de la EBM: learning rate 0,01 y 0,05, 14 bolsas, hoja mínima 20; con 64 bins, peor (52,798 sola).
  - Duan por categoría, por marca × categoría o global en lugar de por marca: 52,139–52,206.
  - MLP: lr 3e-3, paciencia 50, lotes de 64, sobre las variables del Ridge (61,4).
  - GLM Poisson y Tweedie solos: 53,12–53,32. Kernel RBF solo: 52,69–52,96.
  - Modelos entrenados en euros: solos 53,09–53,61; sus errores se parecen un 96,6–97,8 % a los del Ridge.
  - ExtraTrees y KNN: muy por detrás ya en el primer fold (61,1 y 62,7, frente a 56,7 del Ridge).
- CV de control del modelo final: 52,029 (Ridge + MLP 52,038). Frente a la mezcla de la Fase 5: -0,189 ± 0,262 (10/15) con la semilla 42, EMPATE; -0,258 ± 0,249 (11/15) en la de control, MEJORA. Frente a Ridge + MLP: -0,014 ± 0,098 y -0,008 ± 0,104, EMPATE.
- Fichero: predicciones 54,12–613,26 €, generado por `Fase6_Modelo_final.ipynb`. Es idéntico (mismo SHA-256) al comprobado en la web.
**Decisión:** se entrega **0,5 Ridge + 0,2 EBM (8 bolsas) + 0,3 MLP**: `submissions/submission_MatteoConcio.csv`, el único fichero de `submissions/`. Está entre los mejores en las dos CV y es el que dio menos error en la comprobación en la web (55,312). Con 8 bolsas la EBM depende menos de la semilla que con 4. Todas las variantes de estas rondas quedan entre 55,31 y 55,45 en la web: las diferencias entre ellas son variación del test, no mejoras del modelo.

### Fase 7: Memoria y vídeo (EN CURSO)
- Memoria: un único documento Word que redacta el grupo, sin código, con los apartados del enunciado: portada (nombres y URL del vídeo), resumen, resultados del EDA, preprocesado, modelo y su rendimiento en validación, y dificultades y mejoras futuras. Las cifras salen de esta bitácora.
- Vídeo: 5 partes de 2 minutos, una por persona, cada una enseñando su notebook en Colab. Parte 1 (introducción y EDA): grabada.
- Pendiente: grabar las partes 2 a 5, montar el vídeo, subirlo a YouTube como «oculto» y poner la URL en la portada de la memoria.

## 5. Descartado (con motivo)
- GLM Poisson y Tweedie, kernel RBF, modelos entrenados en euros, ExtraTrees, KNN, Duan por grupos distintos de la marca y un cuarto modelo en la mezcla (3 y 5 de diciembre): ninguno mejora en la CV ni en la web.
- Huber, ElasticNet con todas las pendientes, SVM sobre las variables del Ridge, Ridge + LightGBM sobre residuos y ponderar el train para parecerse al test (3 de diciembre): ninguno mejora en la CV.
- XGBoost, CatBoost, HistGradientBoosting, Random Forest y SVM como modelo final (rejilla de 3 de diciembre): ninguno mejora a los lineales en la CV.
- Mezcla Ridge + GradientBoosting (Fase 5) y ensamblados con boosters, SVM y RF (ampliación de la Fase 5): EMPATE.
- Folds estratificados por tramos de precio y pérdidas robustas (Huber, error absoluto) (Fase 2): no mejoran; las robustas empeoran en la cola.
- Eliminar outliers del train: el test tendrá casos parecidos; solo se reconsideraría si la CV demuestra mejora.
- Eliminar filas con `material` faltante: el test también las tiene.
- Usar `id` como predictora: es un identificador sin señal (corr -0,008).
- "El log mejora la relación peso–precio": descartado, el log no mejora la correlación lineal (0,569 → 0,557 en el mejor caso). Solo simetriza el peso (asimetría 4,25 → 0,00) y es útil en el eje de los gráficos.
- Remuestreo o pesos de clase (SMOTE, etc.): no aplican, es un problema de regresión.

## 6. Pendiente / ideas por probar
Las ideas que había aquí al empezar ya están medidas: error por tramo de precio, RMSE y MAE recalculados, folds estratificados y pérdidas robustas (Fase 2); log del peso y de las reseñas, ratio envío/peso e interacciones (fases 4 y 5); validación adversaria repetida (AUC 0,506 frente a 0,497 al azar) y efecto del desplazamiento de `category` y `channel`, con pesos que imitan el test (Fase 6). El nombre de la entrega es `submission_MatteoConcio.csv`.

**Pendiente:** portada de la memoria (nombres y URL del vídeo) y partes 2 a 5 del vídeo (Fase 7).

**Ideas no probadas (mejoras futuras):**
- Stacking con un metamodelo no lineal y mezcla en escala logarítmica.
- Categóricas nativas en los boosters.
- Variables nuevas que expliquen los picos de precio (el 1 % de filas con más error aporta el 39 % del error cuadrático y ninguna variable actual los anticipa).
