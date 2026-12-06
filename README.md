# ML_e-commerce 

Práctica 1 de Ingeniería del Conocimiento (UCAM, curso 2026-27), convocatoria de recuperación: modelo de regresión para predecir el precio (`price`, en euros) de productos de un e-commerce.

## Contenido

| Ruta | Qué es |
|---|---|
| `data/train-1.csv` | 8.000 filas con `price` (entrenamiento) |
| `data/test-1.csv` | 2.000 filas sin `price` (conjunto a predecir) |
| `notebooks/Fase1_EDA.ipynb` | Fase 1: análisis exploratorio y validación adversaria train/test |
| `notebooks/Fase2_Preprocesado.ipynb` | Fase 2: receta de preprocesado (variables, imputación, codificación, escalado) |
| `notebooks/Fase3_Modelos.ipynb` | Fase 3: línea base y comparación de modelos (lineales, GLM, árboles, boosters, MLP, blends) |
| `notebooks/Fase4_Variables.ipynb` | Fase 4: ingeniería de variables sobre la rama lineal y CatBoost |
| `notebooks/Fase5_Ajuste.ipynb` | Fase 5: ajuste de hiperparámetros y conjunto final (en curso) |
| `submissions/submission_Manuel_Tijeras.csv` | Entrega final (pendiente; se genera en la Fase 6) |
| `decisiones.md` | Bitácora: lo decidido, lo descartado y lo medido en cada fase |
| `contexto.md` | Instrucciones y reglas metodológicas que se le dan al asistente de IA (Claude) al empezar cada chat |
| `docs/enunciado_practica1.pdf` | Enunciado de la práctica |

## Evaluación

- 80 % rendimiento: RMSE en euros sobre el test oculto. Un RMSE de 57 o inferior equivale a un 5; la nota máxima depende de los resultados de todos los grupos.
- 20 % vídeo explicativo (máximo 10 minutos).

## Estado

| Fase | Estado |
|---|---|
| 1. EDA | Cerrada |
| 2. Preprocesado | Cerrada |
| 3. Línea base y comparación de modelos | Cerrada |
| 4. Ingeniería de variables | Cerrada |
| 5. Ajuste de hiperparámetros y conjunto final | En curso (cuaderno listo, pendiente de ejecutar en Colab) |
| 6. Submission y validación | Pendiente |
| 7. Notebook final, memoria y guion del vídeo | Pendiente |

## Resultados hasta ahora

Validación cruzada: KFold de 5 particiones con mezcla, semilla 42; los finalistas se confirman con las semillas 123 y 2024 (15 pares por fold). Métrica de decisión: RMSE medio de folds, en euros y en la escala original.

| Modelo | RMSE CV (semilla 42) | RMSE web |
|---|---|---|
| Regresión lineal + one-hot (referencia) | 54,25 (OOF) | 56,535 |
| GLM Tweedie (p = 1,5, enlace log) + `log1p(weight_kg)` | 52,638 | 55,484 |
| GLM con variables nuevas (spline de `shipping_cost` + raíz de `margin`) | 52,305 | no subido |
| CatBoost (log + corrección de Duan, categóricas nativas) | 52,847 | no subido |
| Blend: GLM con variables nuevas + CatBoost (media simple) | 52,301 (media de 3 semillas: 52,345) | no subido |

Lecturas principales:
- El log solo funciona si el modelo ve `log1p(weight_kg)`; al revertirlo hay que corregir el sesgo (smearing de Duan).
- El preprocesado aporta poco (0,2–0,6 €); la ganancia viene del objetivo en escala log y, algo menos, de las variables nuevas.
- La cola de precios (los 43 precios > 500 €) concentra ≈ 25 % del error cuadrático; las variables no corrigen ese sesgo.
- La validación adversaria train/test da AUC 0,52, así que la CV es un buen reflejo del test (en la web sale ≈ 2,7 € peor que la CV).

Modelo final: [COMPLETAR tras la Fase 5]. RMSE final en la web: [COMPLETAR].

## Cómo reproducirlo

1. Leer `decisiones.md` antes de empezar: no se repite nada que ya esté decidido o descartado ahí.
2. Los notebooks están pensados para Google Colab: abrirlos y ejecutar de arriba abajo (descargan los CSV solos si no los encuentran en la carpeta).
3. Todas las pruebas usan las mismas particiones (KFold 5, `random_state=42`). Una mejora solo cuenta si supera el ruido entre folds, con comparaciones pareadas.
4. Todo el preprocesado y la creación de variables van dentro de un `Pipeline` de scikit-learn y se ajustan dentro de cada fold (sin fuga de datos). `id` no es variable predictora.
5. Dependencias principales (Colab): python 3.13, numpy 2.4, pandas 2.2, scikit-learn 1.6, catboost 1.2, lightgbm 4.6, xgboost 3.4.
6. La Fase 5 guarda sus resultados en Drive (`UCAM_Fase5/`) y se puede reanudar si Colab se desconecta.

## Uso de la web de puntuación

La web (https://ic2526p1.streamlit.app/) se usa para ajustar el modelo, con nombre Manuel Tijeras y modalidad Presencial. En la Fase 5 los envíos son automáticos desde Colab y quedan registrados en `registry.jsonl`; el detalle irá en la memoria y en el vídeo.