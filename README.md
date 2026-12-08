# ML_e-commerce

Práctica 1 de Ingeniería del Conocimiento (UCAM, curso 2026-27), convocatoria de recuperación: modelo de regresión para predecir el precio (`price`, en euros) de productos de un e-commerce.

**Resultado final:** RMSE en la web de puntuación **55,1763** (umbral del 5: 57). Validación cruzada del modelo final: RMSE **52,286** (media de 5 semillas × 5 folds).

## Contenido

| Ruta | Qué es |
|---|---|
| `data/train-1.csv` | 8.000 filas con `price` (entrenamiento) |
| `data/test-1.csv` | 2.000 filas sin `price` (conjunto a predecir) |
| `notebooks/Fase1_EDA.ipynb` | Fase 1: análisis exploratorio y validación adversaria train/test |
| `notebooks/Fase2_Preprocesado.ipynb` | Fase 2: receta de preprocesado (variables, imputación, codificación, escalado) |
| `notebooks/Fase3_Modelos.ipynb` | Fase 3: línea base y comparación de modelos (lineales, GLM, árboles, boosters, MLP, blends) |
| `notebooks/Fase4_Variables.ipynb` | Fase 4: ingeniería de variables sobre la rama lineal y CatBoost |
| `notebooks/Fase5_Ajuste.ipynb` | Fase 5: ajuste de hiperparámetros, mejoras de modelado y conjunto final |
| `notebooks/Fase6_Submission.ipynb` | Fase 6: reentrena el modelo final con todo train, valida y genera el CSV |
| `submissions/submission_Manuel_Tijeras_Piñero.csv` | Entrega final (2.000 filas, columnas `id` y `prediction`) |
| `Memoria_Manuel_Tijeras_Piñero.pdf` | Memoria de la práctica (portada con la URL del vídeo) |
| `decisiones.md` | Bitácora: lo decidido, lo descartado y lo medido en cada fase |
| `contexto.md` | Instrucciones y reglas metodológicas que se le dan al asistente de IA (Claude) al empezar cada chat |
| `docs/enunciado_practica1.pdf` | Enunciado de la práctica |

## Evaluación

- 80 % rendimiento: RMSE en euros sobre el test oculto. Un RMSE de 57 o inferior equivale a un 5; la nota máxima depende de los resultados de todos los grupos.
- 20 % vídeo explicativo (máximo 10 minutos, YouTube «oculto»).

## Estado

| Fase | Estado |
|---|---|
| 1. EDA | Cerrada |
| 2. Preprocesado | Cerrada |
| 3. Línea base y comparación de modelos | Cerrada |
| 4. Ingeniería de variables | Cerrada |
| 5. Ajuste de hiperparámetros y conjunto final | Cerrada |
| 6. Submission y validación | Cerrada (RMSE web 55,1763) |
| 7. Memoria en PDF y guion del vídeo | En curso |

## Modelo final

Conjunto `NNLS[ENET + CatBoost + GLM]`, entrenado con todo train. Todos los miembros usan como objetivo `log(price)` y corrigen el sesgo al volver a euros con el *smearing* de Duan; los pesos del conjunto se aprenden con mínimos cuadrados no negativos (NNLS) sobre predicciones fuera de muestra, solo con datos de entrenamiento.

| Miembro | Descripción | Peso |
|---|---|---|
| Elastic Net | alpha 5e-6, l1_ratio 0,01; log + smearing por grupo (marca × tramo de peso); interacciones marca × peso y marca × margen | 0,516 |
| CatBoost | depth 6, learning_rate 0,03, l2 20, random_strength 4, parada temprana; log + smearing por grupo con residuos fuera de muestra; categóricas nativas | 0,289 |
| GLM Tweedie | power 2,0, alpha 0,02, enlace log; mismas variables que el Elastic Net | 0,199 |

Variables de la rama lineal: `log1p(weight_kg)`, `log1p(reviews)`, spline de `shipping_cost` y raíz de `margin`. Conjunto de 12 variables (sin `brand_tier` ni `is_promo`); `id` no se usa.

## Resultados

Validación cruzada: KFold de 5 particiones con mezcla. Búsqueda con las semillas 42, 123 y 2024; confirmación con las semillas nuevas 7 y 2025. Métrica de decisión: RMSE medio de folds, en euros y en la escala original.

| Modelo | RMSE CV | RMSE web |
|---|---|---|
| Regresión lineal + one-hot (referencia) | 54,25 (OOF, semilla 42) | 56,535 |
| GLM Tweedie (p = 1,5, enlace log) + `log1p(weight_kg)` | 52,638 (semilla 42) | 55,484 |
| GLM con variables nuevas (spline de `shipping_cost` + raíz de `margin`) | 52,305 (semilla 42) | no subido |
| CatBoost (log + corrección de Duan, categóricas nativas) | 52,847 (semilla 42) | no subido |
| Blend de la Fase 4: GLM con variables nuevas + CatBoost base | 52,386 (5 semillas) | no subido |
| **Final: NNLS[ENET + CatBoost + GLM] (Fase 5)** | **52,286** (5 semillas; OOF 52,453; MAE 33,448; R² 0,5569) | **55,1763** |

Lecturas principales:
- El log solo funciona si el modelo ve `log1p(weight_kg)`; al revertirlo hay que corregir el sesgo (smearing de Duan), y en la Fase 5 se afinó con un factor por grupo (marca × tramo de peso).
- El preprocesado aporta poco (0,2–0,6 €); la ganancia viene del objetivo en escala log y, algo menos, de las variables nuevas, el ajuste y el conjunto.
- La cola de precios (los 43 precios > 500 €) concentra ≈ 26 % del error cuadrático. Los modelos están calibrados: el sesgo negativo «por precio real» es en gran parte un efecto de selección.
- Un HistGradientBoosting no logra predecir el residuo del mejor conjunto mejor que un control aleatorio: con estas variables no queda señal aprovechable.
- La validación adversaria train/test da AUC 0,52, así que la CV es un buen reflejo del test (en la web sale ≈ 2,8 € peor que la CV, con desviación 0,11).
- Submission validado: columnas exactas `id` y `prediction`, 2.000 filas, mismos ids que el test, sin duplicados ni NaN, predicciones entre 53,00 y 650,73.

## Cómo reproducirlo

1. Leer `decisiones.md` antes de empezar: no se repite nada que ya esté decidido o descartado ahí.
2. Los notebooks están pensados para Google Colab: abrirlos y ejecutar de arriba abajo (descargan los CSV solos si no los encuentran en la carpeta). Para obtener el CSV final basta con `Fase6_Submission.ipynb`.
3. Todas las pruebas usan las mismas particiones (KFold 5 con semillas fijas). Una mejora solo cuenta si supera el ruido entre folds, con comparaciones pareadas.
4. Todo el preprocesado y la creación de variables van dentro de un `Pipeline` de scikit-learn y se ajustan dentro de cada fold (sin fuga de datos). `id` no es variable predictora.
5. Dependencias principales (Colab): python 3.13, numpy 2.4, pandas 2.2, scikit-learn 1.6, catboost 1.2, lightgbm 4.6, xgboost 3.4.
6. La Fase 5 guarda sus resultados en Drive (`UCAM_Fase5/`) y se puede reanudar si Colab se desconecta.

## Uso de la web de puntuación (aviso)

La web (https://ic2526p1.streamlit.app/) se usó para ajustar el modelo, con nombre Manuel Tijeras y modalidad Presencial. Hasta la Fase 4 se subía con moderación; en la Fase 5 los envíos fueron automáticos desde Colab (362 configuraciones, registradas en `registry.jsonl`).

Elegir entre 362 candidatos con la web equivale a seleccionar sobre el test: las diferencias de 0,05 € o menos entre candidatos son ruido (2.000 filas) y parte de la mejora puede estar ajustada a esas filas. La estimación fiable del rendimiento es la validación cruzada con semillas que no intervinieron en la elección.
