# Model Card · Clasificador de géneros de hongos (YOLOv8n-cls)

## Detalles del modelo

- **Desarrollado por:** Jael Sadai Cabrera Gómez (22416448) y Hanna Paola Ramírez Casillas (22416444), proyecto final de Deep Learning.
- **Fecha:** diciembre de 2026.
- **Tipo:** clasificación de imágenes, 9 clases.
- **Arquitectura:** YOLOv8n-cls (Ultralytics), preentrenado y ajustado con fine-tuning en nuestro conjunto de datos. 1.45 M parámetros.
- **Formato de despliegue:** ONNX (`app/hongos_yolov8n.onnx`, 5.5 MB), entrada RGB 224×224, ejecutable en CPU.
- **Modelos comparados:** ResNet50 con fine-tuning (23.5 M parámetros) y una CNN propia entrenada desde cero (1.18 M parámetros).

## Uso previsto

- **Uso previsto:** demostración académica y educativa de clasificación de hongos en tiempo real con cámara web; apoyo para aprender a reconocer géneros comunes.
- **Usuarios previstos:** estudiantes, docentes y público interesado en micología como pasatiempo.
- **Usos fuera de alcance:**
  - ❌ **Decidir si un hongo es comestible o seguro.** Un error puede causar intoxicaciones graves o la muerte (por ejemplo, Amanita incluye especies mortales).
  - ❌ Diagnóstico médico o atención de intoxicaciones.
  - ❌ Identificación a nivel de especie, o de géneros fuera de los 9 entrenados.

## Datos de entrenamiento

- Dataset público de Kaggle con imágenes de 9 géneros: Agaricus, Amanita, Boletus, Cortinarius, Entoloma, Hygrocybe, Lactarius, Russula y Suillus.
- Limpieza: 1 imagen dañada y 77 duplicados (pHash) eliminados → 6,636 imágenes.
- Partición estratificada 70/15/15, semilla 42: 4,645 / 995 / 996.
- Desbalance de 4.8× entre la clase mayor (Lactarius) y la menor (Suillus).
- Más detalle en `docs/datasheet.md` y `data/README.md`.

## Métricas

Métrica principal: **F1 macro** (pesa igual a todas las clases, adecuada por el desbalance). También se reporta exactitud.

| Modelo | Exactitud | F1 macro | Parámetros | Latencia CPU |
|---|---:|---:|---:|---:|
| **YOLOv8n-cls (desplegado)** | 0.889 | 0.876 | 1.45 M | ≈13 ms |
| ResNet50 | 0.909 | 0.895 | 23.5 M | ≈161 ms |
| CNN propia (80 épocas) | 0.703 | 0.681 | 1.18 M | — |

Evaluado en el conjunto de prueba (996 imágenes, nunca usado para entrenar ni ajustar). Latencias medidas en la misma laptop, lote 1.

**Desempeño por clase (YOLOv8n-cls):** la clase más difícil es Suillus (F1 0.787), que tiene menos imágenes y se parece a Boletus.

## Por qué se desplegó YOLOv8n-cls y no ResNet50

ResNet50 es 0.019 más preciso en F1 macro, pero es 16 veces más grande y unas 12 veces más lento en CPU. Para procesar video cuadro por cuadro en una laptop sin GPU, YOLOv8n-cls ofrece casi la misma calidad con una latencia que permite video fluido.

## Limitaciones y sesgos

- **Dominio de las imágenes:** fotos mayormente claras, centradas y de un solo ejemplar, tomadas en su mayoría en bosques templados de Europa y Norteamérica. El desempeño puede bajar con fondos complejos, poca luz, hongos parcialmente tapados o especies de otras regiones (por ejemplo, México).
- **Mundo cerrado:** el modelo siempre responde con uno de los 9 géneros, aunque la imagen no sea un hongo de esos géneros. Se muestra "Inseguro" cuando la confianza es menor a 50 %, pero una confianza alta no garantiza un acierto.
- **Clases parecidas:** confusiones frecuentes entre Russula y Lactarius, y entre Boletus y Suillus.
- **Desbalance:** las clases con menos datos (Suillus, Hygrocybe, Agaricus, Entoloma) tienen menor desempeño.

## Consideraciones éticas

- El riesgo principal es que una persona **confíe en el modelo para consumir un hongo**. Por eso, la aplicación muestra siempre el aviso "No consumir hongos identificados con esta app", y las fichas incluyen información de toxicidad.
- No se recolectan datos personales; las imágenes de la cámara se procesan localmente y no se guardan.

## Cómo usarlo

```bash
pip install ultralytics onnxruntime opencv-python
python app/tiempo_real.py
```

```python
from ultralytics import YOLO
modelo = YOLO('app/hongos_yolov8n.onnx', task='classify')
r = modelo.predict('foto.jpg', imgsz=224, device='cpu')[0]
print(r.names[r.probs.top1], float(r.probs.top1conf))
```
