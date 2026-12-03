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
| `notebooks/Fase4_Tuning_y_Prediccion.ipynb` | Fases 5 y 6: ajuste de hiperparámetros, mezcla, CV de control y fichero de entrega |
| `notebooks/Fase5_Ensamblados_y_boosters.ipynb` | Ampliación de la fase 5: boosters (LightGBM, XGBoost, CatBoost), SVM y modelos ensamblados |
| `notebooks/Fase5_Mezcla_Gamma_LightGBM.ipynb` | Ampliación de la fase 5: mezcla Ridge + GLM Gamma + LightGBM aditivo (Optuna) |
| `notebooks/Fase6_Modelo_final.ipynb` | Fase 6: modelo final (0,7 Ridge + 0,3 red neuronal MLP), comparación por CV y fichero de entrega |
| `submissions/submission_MatteoConcio.csv` | **Entrega final** (modelo final de la Fase 6) |
| `submissions/submission_MatteoConcio_ridge.csv` | Primera entrega: solo Ridge |
| `submissions/submission_MatteoConcio_mezcla.csv` | Candidato: predicciones de la mezcla 0,30 Ridge + 0,45 Gamma + 0,25 LightGBM |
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
| 6. Submission y validación | Cerrada: Ridge + MLP con CV 52,15 (control 52,04) |
| 7. Notebook final y guion del vídeo | Pendiente |

Modelo final (validación cruzada 5 folds x 3 repeticiones, semilla 42): 0,7 Ridge + 0,3 red neuronal MLP, los dos sobre log(precio) con Duan por marca. El Ridge usa splines de 7 nodos (10 para el peso), alpha 3, todas las variables categóricas y la pendiente del peso por estación y por categoría; la MLP, una capa de 32 neuronas (media de 3 semillas). RMSE 52,15 (CV de control 52,04; mezcla de la Fase 5 52,33; Ridge de la Fase 5 52,37; referencia de la Fase 2 54,05). En el test oculto: 55,324 (la mezcla de la Fase 5 dio 55,681).

Los notebooks `Fase3`, `Fase4`, `Fase5` y `Fase6` leen `train-1.csv` y `test-1.csv` de su misma carpeta (`RUTA_DATOS = ''`); en Colab basta con subir los dos CSV. El de ensamblados necesita además `pip install catboost`.

## Cómo trabajar

1. Antes de empezar, leer `decisiones.md`: no se repite nada que ya esté decidido o descartado ahí.
2. Si se trabaja con un asistente de IA, pegarle `contexto.md` como instrucciones y adjuntarle `decisiones.md`, para que todos partamos de las mismas reglas.
3. Los notebooks están pensados para Google Colab: abrirlos, subir los dos CSV de `data/` cuando lo pidan y ejecutar de arriba abajo.
4. Todas las pruebas usan las mismas particiones (KFold 5x3, `random_state=42`). Una mejora solo cuenta si supera la desviación entre folds.
5. Al cerrar una fase, actualizar `decisiones.md` en el mismo commit que el notebook.
6. Cada cambio en una rama propia y con pull request, para no pisar el trabajo de otro.
