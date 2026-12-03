# Clasificador de géneros de hongos en tiempo real

Proyecto final · Deep Learning · Visión por computadora

Clasificación de **9 géneros de hongos** a partir de imágenes, con una aplicación que procesa la **cámara web en tiempo real, cuadro por cuadro**. Se comparan tres arquitecturas entrenadas por el equipo: una CNN propia (línea base), ResNet50 con fine-tuning y YOLOv8n-cls con fine-tuning.

> ⚠️ **Aviso de seguridad:** esta aplicación es un proyecto académico. **Nunca consumas un hongo identificado con ella.** Muchas especies tóxicas son casi idénticas a especies comestibles. Consulta siempre a un micólogo experto.

## Integrantes

| Nombre completo | Código |
|---|---|
| Jael Sadai Cabrera Gómez | 22416448 |
| Hanna Paola Ramírez Casillas | 22416444 |

## Tarea

- **Tipo:** clasificación de imágenes (9 clases).
- **Clases:** Agaricus, Amanita, Boletus, Cortinarius, Entoloma, Hygrocybe, Lactarius, Russula, Suillus.
- **Entrenamiento propio:** los tres modelos se entrenaron (CNN desde cero) o se ajustaron con fine-tuning (ResNet50 y YOLOv8n-cls) con nuestro conjunto de datos.

## Demo rápida (tiempo real)

Requiere Python 3.10+ y una cámara web. No requiere GPU.

```bash
git clone https://github.com/jaelcabrerart/clasificador-hongos.git
cd clasificador-hongos
pip install ultralytics onnxruntime opencv-python
python app/tiempo_real.py        # presiona Q para salir
```

La ventana muestra el video de la cámara con el **género predicho, la confianza y los FPS** escritos sobre cada cuadro. Si la confianza es menor a 50 %, se marca como "Inseguro".

**Interfaz web (opcional):** `pip install gradio` y luego `python app/app.py`. Abre una página con cámara o carga de foto, las probabilidades por género, la ficha descriptiva del hongo y la comparación de modelos.

## Datos

- **Fuente:** dataset público de Kaggle *Mushrooms classification – Common genus's images* (9 géneros). Los datos no se suben al repositorio; ver [`data/README.md`](data/README.md).
- **Limpieza:** se eliminó 1 imagen dañada y 77 duplicadas detectadas con hash perceptual (pHash) → **6,636 imágenes**.
- **Partición:** estratificada 70/15/15 con semilla 42 → **4,645 entrenamiento / 995 validación / 996 prueba**. Las tres arquitecturas usan exactamente las mismas particiones.
- **Desbalance:** la clase más grande (Lactarius) tiene 4.8 veces más imágenes que la más pequeña (Suillus). Se compensó con pesos por clase en la función de pérdida y se reporta **F1 macro** como métrica principal.

## Modelos

### 1. CNN propia (línea base)
- 4 bloques convolucionales (Conv 3×3 → BatchNorm → ReLU ×2 → MaxPool), filtros 32→64→128→256, Global Average Pooling, Dropout 0.5 y capa lineal a 9 clases. **1.18 M parámetros.**
- Entrada 128×128, aumentos (recorte aleatorio, volteo, rotación, color), CrossEntropy con pesos por clase, AdamW + tasa coseno.
- Se probaron 40 y 80 épocas; con 80 épocas el F1 macro en prueba subió de 0.558 a 0.681.

### 2. ResNet50 con fine-tuning
- ResNet50 preentrenada en ImageNet, con una nueva cabeza de clasificación para 9 géneros (Dropout 0.3 + Linear).
- **Aumentos:** RandomResizedCrop, flip horizontal, rotación de ±15° y ColorJitter.
- **Desbalance:** CrossEntropy con pesos inversos a la frecuencia de las clases y label smoothing de 0.1.
- **Entrenamiento en dos fases:** primero con el cuerpo de la red congelado (solo la cabeza), después descongelando `layer3` y `layer4`, con early stopping según el F1 macro de validación.

### 3. YOLOv8n-cls con fine-tuning (modelo elegido para la demo)
- YOLOv8n-cls de Ultralytics preentrenado, ajustado con nuestras particiones (entrada 224×224, early stopping). **1.45 M parámetros.**
- Exportado a **ONNX** (`app/hongos_yolov8n.onnx`, 5.5 MB) para ejecutarse en CPU sin PyTorch.

## Resultados (conjunto de prueba, 996 imágenes)

| Modelo | Parámetros | Exactitud | F1 macro | Peor clase (F1) |
|---|---:|---:|---:|---|
| CNN propia (40 épocas) | 1.18 M | 0.580 | 0.558 | — |
| CNN propia (80 épocas) | 1.18 M | 0.703 | 0.681 | Suillus (0.559) |
| **YOLOv8n-cls** | **1.45 M** | 0.889 | 0.876 | Suillus (0.787) |
| ResNet50 | 23.5 M | **0.909** | **0.895** | Entoloma (0.812) |

**Latencia medida en la misma laptop, CPU, lote 1:** YOLOv8n-cls ≈ 13 ms/imagen frente a ResNet50 ≈ 161 ms/imagen. ResNet50 en GPU T4: ≈ 6–7 ms/imagen.

Tabla completa: [`eval/comparacion_modelos.csv`](eval/comparacion_modelos.csv).

## Justificación de la arquitectura

ResNet50 obtuvo el mejor resultado (F1 macro 0.895 frente a 0.876 de YOLOv8n-cls; exactitud 0.909 frente a 0.889) y mejoró la clase más difícil para YOLO, Suillus (F1 0.884 frente a 0.787). Sin embargo, la demo debe correr **en tiempo real en una laptop sin GPU**. En ese escenario:

- YOLOv8n-cls es **16 veces más pequeño** (1.45 M frente a 23.5 M parámetros).
- En CPU es **unas 12 veces más rápido** (≈13 ms frente a ≈161 ms por imagen), lo que permite video fluido; ResNet50 en CPU no alcanzaría ni 7 cuadros por segundo.
- La diferencia en F1 macro es de 0.019.

Por eso elegimos **YOLOv8n-cls para la aplicación en tiempo real**, y reportamos ResNet50 como la opción más precisa cuando se dispone de GPU. La CNN propia, con un tamaño similar al de YOLOv8n (1.18 M frente a 1.45 M) pero sin preentrenamiento, queda casi 0.2 puntos de F1 por debajo; esto muestra que la ventaja proviene del **aprendizaje por transferencia** y no del tamaño del modelo.

## Estructura del repositorio

```
├── README.md
├── MODEL_CARD.md
├── requirements.txt
├── LICENSE
├── data/          # instrucciones de descarga (los datos no se suben)
├── src/           # utilidades de datos
├── app/           # tiempo_real.py (OpenCV), app.py (Gradio), modelo ONNX y fichas
├── eval/          # métricas y comparación de modelos
├── notebooks/     # 01 datos + YOLO · 02 ResNet50 · 03 CNN base · 04 demo
└── docs/          # documentos del proyecto y figuras
```

## Cuadernos

| Cuaderno | Contenido |
|---|---|
| `notebooks/01_datos.ipynb` | Limpieza, partición, análisis exploratorio y entrenamiento de YOLOv8n-cls |
| `notebooks/02_resnet50.ipynb` | Fine-tuning y evaluación de ResNet50 |
| `notebooks/03_cnn_base.ipynb` | CNN propia (línea base) |
| `notebooks/04_demo.ipynb` | Exportación a ONNX, fichas, demo con cámara y comparación de velocidad |

## Limitaciones

- Las imágenes del dataset son mayormente fotos claras de un solo hongo; el desempeño baja con fondos complejos, poca luz o varios hongos en el cuadro.
- Géneros parecidos se confunden (por ejemplo Russula y Lactarius, o Boletus y Suillus).
- El modelo solo conoce 9 géneros: cualquier otro hongo (u objeto) se asignará a uno de ellos. El umbral de confianza del 50 % solo mitiga este problema.
- La detección de duplicados con pHash elimina copias exactas, pero no fotos casi iguales.

## Licencia

Ver [`LICENSE`](LICENSE).
