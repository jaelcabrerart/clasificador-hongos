# Costos de cómputo y de despliegue

Proyecto final · Deep Learning · Visión por computadora
Integrantes: Jael Sadai Cabrera Gómez (22416448) y Hanna Paola Ramírez Casillas (22416444)

## 1. Resumen

Todo el entrenamiento se hizo en **Google Colab gratuito con GPU NVIDIA T4**, y la aplicación se ejecuta en **la CPU de una laptop**, sin nube y sin GPU. El costo monetario real del proyecto fue **cero**. Abajo se estima cuánto costaría el mismo trabajo en una nube de pago, para dimensionar el proyecto.

## 2. Costo de entrenamiento

| Modelo | Configuración | Épocas | Tiempo en GPU T4 |
|---|---|---|---|
| CNN propia | desde cero, 128×128 | 40 y 80 | ≈21 s/época → ≈14 min (40) + ≈28 min (80) |
| ResNet50 | fine-tuning en 2 fases, 224×224 | 5 + hasta 25 (paró en 17) | no se registró con precisión; del orden de 30–60 min (estimación) |
| YOLOv8n-cls | fine-tuning, 224×224 | mejor época 26, paró en 36 | no se registró con precisión; del orden de 20–40 min (estimación) |

Incluyendo pruebas, reentrenamientos y evaluación, estimamos **menos de 4 horas de GPU T4** en total para el equipo. Las filas marcadas como estimación no se midieron con cronómetro; se basan en el número de épocas y en la duración de las sesiones de Colab.

**Early stopping** redujo el costo: ResNet50 se detuvo en la época 17 de 25 posibles y YOLOv8n-cls en la 36.

## 3. Costo de inferencia

| Modelo | Parámetros | Tamaño en disco | Latencia CPU (laptop, lote 1) | Latencia GPU T4 |
|---|---:|---:|---:|---:|
| **YOLOv8n-cls (ONNX)** | 1.45 M | **5.5 MB** | **≈13 ms** | — |
| ResNet50 | 23.5 M | ≈90 MB (pesos float32, estimado) | ≈161 ms | ≈6–7 ms |
| CNN propia | 1.18 M | ≈4.5 MB (estimado) | no medida | — |

- La aplicación en tiempo real con YOLOv8n-cls corre a **≈29 FPS en CPU** (incluye captura, preprocesamiento y dibujo en pantalla).
- ResNet50 en CPU no llegaría a 7 FPS (1000 / 161 ≈ 6.2), insuficiente para video fluido.
- **No se requiere GPU ni conexión a Internet** para usar la aplicación; el costo marginal por predicción es prácticamente nulo (solo la energía de la laptop).

## 4. Estimación si se usara una nube de pago

*Estimación con precios públicos aproximados de 2025–2026; pueden variar por región y proveedor.*

| Concepto | Supuesto | Costo estimado |
|---|---|---|
| Entrenamiento en VM con GPU T4 | ≈4 h × ≈USD 0.35–0.60/h | ≈USD 1.5–2.5 |
| Colab de pago (unidades de cómputo) | ≈4 h de T4 | ≈USD 1 |
| Almacenamiento del dataset (1.9 GB) | almacenamiento en la nube, 1 mes | < USD 0.10 |
| Inferencia en servidor CPU (si se ofreciera como servicio web) | VM pequeña de 2 vCPU todo el mes | ≈USD 15–30 / mes |
| **Inferencia local (nuestra opción)** | laptop del usuario | **USD 0** |

## 5. Conclusiones

- El aprendizaje por transferencia hace que el entrenamiento sea **barato**: pocas horas de una GPU gratuita bastan para alcanzar F1 macro de 0.876–0.895.
- Elegir **YOLOv8n-cls** para desplegar reduce 16 veces el tamaño y unas 12 veces la latencia en CPU frente a ResNet50, a cambio de 0.019 de F1 macro. Esto elimina la necesidad de servidores con GPU.
- Procesar localmente también reduce costos de red y protege la privacidad (las imágenes nunca salen del equipo).
