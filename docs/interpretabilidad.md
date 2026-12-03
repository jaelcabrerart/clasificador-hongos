# Interpretabilidad y análisis de errores

Proyecto final · Deep Learning · Visión por computadora
Integrantes: Jael Sadai Cabrera Gómez (22416448) y Hanna Paola Ramírez Casillas (22416444)

## 1. Enfoque

En este proyecto la interpretabilidad se abordó con tres herramientas: **matrices de confusión** por modelo, **métricas por clase** (precisión, recall y F1) y el **umbral de confianza** de la aplicación. No se generaron mapas de activación (Grad-CAM); se proponen como siguiente paso en la sección 5. Las matrices de confusión están en `docs/figuras/`.

## 2. Resultados por modelo (conjunto de prueba, 996 imágenes)

| Modelo | Exactitud | F1 macro | Clase más difícil |
|---|---:|---:|---|
| CNN propia (80 épocas) | 0.703 | 0.681 | Suillus (F1 0.559) |
| YOLOv8n-cls | 0.889 | 0.876 | Suillus (F1 0.787) |
| ResNet50 | 0.909 | 0.895 | Entoloma (F1 0.812) |

## 3. Confusiones principales y posibles causas visuales

**Russula ↔ Lactarius.** Es la confusión más fuerte de la CNN propia: el **17 %** de las Russula de prueba se clasificaron como Lactarius. Ambos géneros pertenecen a la misma familia (Russulaceae), tienen sombrero liso o algo deprimido, láminas claras y pie robusto. El rasgo que los separa en campo, el látex que suelta Lactarius al cortarlo, **no es visible en una foto**. Además, Lactarius es la clase más grande del entrenamiento (22.6 %), lo que empuja al modelo hacia ella cuando duda.

**Boletus ↔ Suillus.** Ambos tienen poros en lugar de láminas y forma de "bolete". Suillus suele tener el sombrero viscoso y un anillo en el pie, detalles finos que se pierden al reducir la imagen. Suillus es además una de las clases con menos datos (218 imágenes de entrenamiento, 4.7 %). Por eso es la peor clase tanto para la CNN propia como para YOLOv8n-cls.

**Entoloma en ResNet50.** ResNet50 obtiene recall alto en Entoloma (0.945) pero precisión baja (0.712): casi no se le escapan las Entoloma, pero **asigna a Entoloma imágenes de otros géneros**. Entoloma tiene hongos pequeños y medianos de colores apagados con láminas que pueden parecerse a varios géneros de esporada clara o rosada; los pesos por clase en la pérdida (Entoloma tiene pocas imágenes) probablemente aumentaron la tendencia del modelo a predecirla.

**Transferencia frente a modelo desde cero.** La CNN propia tiene un tamaño parecido a YOLOv8n-cls (1.18 M frente a 1.45 M parámetros) pero queda casi 0.2 por debajo en F1 macro. Los modelos preentrenados ya traen detectores de textura, borde y forma aprendidos en ImageNet, lo que les permite distinguir detalles finos (poros, láminas, textura del sombrero) con pocos datos.

## 4. Confianza del modelo

- La aplicación muestra la **probabilidad de la clase ganadora** (salida softmax). Si es **menor a 0.5**, se muestra "Inseguro" en lugar del género.
- Este umbral reduce las respuestas erróneas en casos dudosos, pero **una confianza alta no garantiza un acierto**: las redes neuronales suelen estar sobreconfiadas, y ante un objeto que no es un hongo el modelo puede dar una probabilidad alta a algún género (problema de mundo cerrado).
- No se midió la calibración (por ejemplo, ECE o diagrama de confiabilidad). Queda como trabajo futuro junto con el análisis de `eval/auditoria_subgrupos.ipynb`.

## 5. Siguiente paso: Grad-CAM (no realizado)

Proponemos aplicar **Grad-CAM** a ResNet50 (última capa convolucional de `layer4`) y a YOLOv8n-cls para responder:

1. ¿El modelo mira el hongo o el fondo (hojarasca, pasto, musgo)? Si mira el fondo, podría estar aprendiendo el hábitat y no el hongo.
2. En los errores Russula → Lactarius y Suillus → Boletus, ¿en qué zona se concentra la activación: sombrero, láminas/poros o pie?
3. ¿Las Entoloma mal predichas comparten algún patrón visual?

Esto permitiría detectar atajos (*shortcut learning*) y orientar la recolección de más datos para las clases débiles.
