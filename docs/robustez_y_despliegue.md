# Robustez y despliegue

Proyecto final · Deep Learning · Visión por computadora
Integrantes: Jael Sadai Cabrera Gómez (22416448) y Hanna Paola Ramírez Casillas (22416444)

## 1. Modelo desplegado

- **Modelo:** YOLOv8n-cls con fine-tuning, exportado a **ONNX** (`app/hongos_yolov8n.onnx`, 5.5 MB, entrada RGB 224×224).
- **Motivo:** en la CPU de una laptop tarda ≈13 ms por imagen frente a ≈161 ms de ResNet50, con F1 macro de 0.876 frente a 0.895. Ver `docs/costos.md` y el README.
- **Hardware objetivo:** laptop con CPU y cámara web; no requiere GPU ni Internet una vez instaladas las dependencias.

## 2. Cómo ejecutar

Requisitos: Python 3.10 o superior y una cámara web.

```bash
git clone https://github.com/jaelcabrerart/clasificador-hongos.git
cd clasificador-hongos
pip install ultralytics onnxruntime opencv-python
python app/tiempo_real.py        # presiona Q para salir
```

Interfaz web opcional: `pip install gradio` y después `python app/app.py`.

## 3. Funcionamiento de la aplicación en tiempo real

- **Captura cuadro por cuadro** con OpenCV; cada cuadro se reescala a 224×224 y se clasifica.
- **Autodetección de cámara:** el programa prueba los índices de cámara disponibles y usa el primero que entrega imágenes válidas. Así funciona en laptops con varias cámaras o con cámaras virtuales.
- **Información en pantalla:** género predicho, confianza y FPS. En una laptop sin GPU se observaron **≈29 FPS**.
- **Umbral de confianza:** si la confianza es menor a 0.5 se muestra "Inseguro".
- **Aviso permanente:** "No consumir hongos identificados con esta app".
- **Privacidad:** los cuadros se procesan en memoria y **no se guardan ni se envían** a ningún servidor.

## 4. Condiciones de falla conocidas

Descritas de forma **cualitativa**, a partir del tipo de imágenes del dataset y del uso de la demo; todavía no tienen medición cuantitativa (ver sección 5):

| Condición | Efecto esperado | Motivo |
|---|---|---|
| Poca luz o contraluz | baja la confianza; aumentan los "Inseguro" | el dataset tiene fotos bien iluminadas |
| Fondos complejos o con mucho color | predicciones inestables entre cuadros | el modelo puede usar el fondo como pista |
| Varios hongos en el cuadro | se predice un solo género (el más dominante) | es un clasificador, no un detector |
| Hongo pequeño o lejano | baja exactitud | el hongo ocupa pocos píxeles tras reescalar a 224×224 |
| Objetos que no son hongos | igual se asigna uno de los 9 géneros, a veces con confianza alta | mundo cerrado: no existe la clase "otro" |
| Fotos en pantalla o impresas | funciona razonablemente, pero con reflejos baja la confianza | reflejos y moiré no están en el entrenamiento |
| Especies de México fuera del dataset | puede fallar sin aviso | sesgo geográfico del dataset |
| Movimiento rápido de la cámara | desenfoque y cambios bruscos de predicción | cada cuadro se clasifica de forma independiente |

## 5. Plan de evaluación de robustez (`eval/robustez.ipynb`)

El cuaderno `eval/robustez.ipynb` evaluará el modelo desplegado sobre el **conjunto de prueba** aplicando perturbaciones controladas y reportando la caída de exactitud y F1 macro respecto al conjunto limpio:

1. **Brillo y contraste:** oscurecer y aclarar en varios niveles.
2. **Desenfoque:** desenfoque gaussiano y de movimiento.
3. **Ruido:** ruido gaussiano (simula cámaras de baja calidad o poca luz).
4. **Compresión JPEG** de baja calidad.
5. **Recorte y escala:** el hongo más pequeño dentro del cuadro.
6. **Rotación** fuera del rango usado en el aumento de datos.

El cuaderno `eval/auditoria_subgrupos.ipynb` complementará este análisis con el desempeño por clase y por subgrupos de imagen (por ejemplo, tamaño o resolución original, usando las columnas `ancho` y `alto` de `particiones.csv`).

## 6. Mejoras propuestas

- Agregar una clase "no hongo / otro" o un detector de fuera de distribución.
- Suavizar la predicción entre cuadros (promedio de las últimas *n* probabilidades) para reducir el parpadeo.
- Usar un detector (por ejemplo, YOLOv8n de detección) para recortar el hongo antes de clasificarlo cuando hay varios en la escena.
- Recolectar fotos de especies mexicanas para ajustar el modelo al contexto local.
