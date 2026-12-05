# ML_e-commerce

Práctica 1 de Ingeniería del Conocimiento (UCAM, curso 2026-27): modelo de regresión para predecir el precio (`price`, en euros) de productos de un e-commerce.

## Contenido

| Ruta | Qué es |
|---|---|
| `data/train-1.csv` | 8.000 filas con `price` (entrenamiento) |
| `data/test-1.csv` | 2.000 filas sin `price` (conjunto a predecir) |
| `notebooks/Fase1_EDA_Colab.ipynb` | Fase 1: análisis exploratorio |
| `notebooks/Practica1_Parte2_Preprocesado.ipynb` | Fase 2: esquema de validación y preprocesado |
| `notebooks/Fase3_Modelado.ipynb` | Fases 3 y 4: ingeniería de variables y comparación de modelos |
| `notebooks/Fase4_Tuning_y_Prediccion.ipynb` | Fase 5: ajuste de hiperparámetros, mezcla y CV de control; genera la primera entrega (solo Ridge) |
| `notebooks/Fase5_Ensamblados_y_boosters.ipynb` | Ampliación de la fase 5: boosters (LightGBM, XGBoost, CatBoost), SVM y modelos ensamblados |
| `notebooks/Fase5_Mezcla_Gamma_LightGBM.ipynb` | Ampliación de la fase 5: mezcla Ridge + GLM Gamma + LightGBM aditivo (Optuna) |
| `notebooks/Fase6_Modelo_final.ipynb` | Fase 6: modelo final (0,5 Ridge + 0,2 EBM + 0,3 red neuronal MLP), comparación por CV y fichero de entrega |
| `submissions/submission_MatteoConcio.csv` | **Entrega final** (modelo final de la Fase 6) |
| `submissions/submission_MatteoConcio_ridge.csv` | Primera entrega: solo Ridge (`Fase4_Tuning_y_Prediccion.ipynb`) |
| `submissions/submission_MatteoConcio_mezcla.csv` | Mezcla de la Fase 5: 0,30 Ridge + 0,45 Gamma + 0,25 LightGBM (`Fase5_Mezcla_Gamma_LightGBM.ipynb`) |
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
| 5. Ajuste de hiperparámetros y conjunto final | Cerrada |
| 6. Submission y validación | Cerrada: Ridge + EBM + MLP con CV 52,14 (control 52,03) |
| 7. Memoria y vídeo | En curso: la memoria es un documento Word aparte (sin código); del vídeo, la parte 1 está grabada |

Modelo final: 0,5 Ridge + 0,2 EBM + 0,3 red neuronal MLP, los tres sobre log(precio) con Duan por marca.
- **Ridge:** splines de 7 nodos (10 para el peso), alpha 3, todas las variables categóricas y la pendiente del peso por estación y por categoría.
- **EBM** (*Explainable Boosting Machine*, librería `interpret`): un modelo aditivo aprendido con boosting, sin interacciones, con 8 bolsas.
- **MLP:** una capa de 32 neuronas, media de 3 semillas.

Validación cruzada (5 folds x 3 repeticiones, semilla 42): RMSE 52,14. Como referencia: CV de control 52,03, mezcla de la Fase 5 52,33, Ridge de la Fase 5 52,37 y referencia de la Fase 2 54,05. En el test oculto: 55,312 (la mezcla de la Fase 5 dio 55,681).

Todos los notebooks leen `train-1.csv` y `test-1.csv` de su misma carpeta y, si no están, los descargan de `data/`: en un Colab nuevo basta con «Ejecutar todas». Todos están guardados con sus salidas, así que también se pueden leer sin ejecutarlos. `Fase6` instala `interpret-core` (la EBM) si falta y tarda unos 10 minutos. El de ensamblados necesita además `pip install catboost`, y el de la mezcla Gamma + LightGBM, `pip install optuna`.

## Cómo trabajar

1. Antes de empezar, leer `decisiones.md`: no se repite nada que ya esté decidido o descartado ahí.
2. Si se trabaja con un asistente de IA, pegarle `contexto.md` como instrucciones y adjuntarle `decisiones.md`, para que todos partamos de las mismas reglas.
3. Los notebooks están pensados para Google Colab: abrirlos y ejecutar de arriba abajo (descargan los CSV solos).
4. Todas las pruebas usan las mismas particiones (KFold 5x3, `random_state=42`). Una mejora solo cuenta si supera la desviación entre folds.
5. Al cerrar una fase, actualizar `decisiones.md` en el mismo commit que el notebook.
6. Cada cambio en una rama propia y con pull request, para no pisar el trabajo de otro.
