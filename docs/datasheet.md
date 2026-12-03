# Datasheet del conjunto de datos

Proyecto final · Deep Learning · Visión por computadora
Integrantes: Jael Sadai Cabrera Gómez (22416448) y Hanna Paola Ramírez Casillas (22416444)

Este documento sigue el formato *Datasheets for Datasets* (Gebru et al., 2021), adaptado al alcance del proyecto.

## 1. Motivación

- **¿Para qué se usa?** Para entrenar y evaluar modelos que clasifican fotografías de hongos en 9 géneros, con el fin de construir una demostración educativa de clasificación en tiempo real con cámara web.
- **¿Quién creó el conjunto original?** No fue creado por el equipo. Es el dataset público de Kaggle *Mushrooms classification – Common genus's images*. El equipo solo lo limpió y lo particionó.
- **¿Quién lo preparó para este proyecto?** Las integrantes del equipo, con el cuaderno `notebooks/01_datos.ipynb`.

## 2. Composición

- **Instancias:** fotografías RGB (JPG) de cuerpos fructíferos de hongos. Cada imagen tiene una sola etiqueta: el género.
- **Clases (9):** Agaricus, Amanita, Boletus, Cortinarius, Entoloma, Hygrocybe, Lactarius, Russula y Suillus.
- **Tamaño:** archivo comprimido de ≈1.9 GB. Tras la limpieza quedan **6,636 imágenes**.
- **Resolución:** variable (las columnas `ancho` y `alto` de `particiones.csv` guardan el tamaño original de cada imagen). Los modelos reescalan a 128×128 (CNN propia) o 224×224 (ResNet50 y YOLOv8n-cls).
- **Tipo de imagen:** en su mayoría fotos claras, centradas y de un solo ejemplar, tomadas en el bosque o sobre un fondo neutro. Hay variación de ángulo (sombrero, láminas, pie), iluminación y fondo.
- **Origen geográfico:** el dataset no documenta dónde se tomaron las fotos. Por las especies representadas, probablemente proviene de bosques templados del norte de Europa (se suele mencionar un origen escandinavo) y, en menor medida, de Norteamérica. **No hay representación explícita de especies mexicanas.**
- **Datos personales:** no contiene información personal. Algunas fotos podrían mostrar manos o partes del cuerpo de quien tomó la foto, pero no identifican a nadie.

### Distribución por clase

| Género | Entrenamiento | % entrenamiento | Prueba |
|---|---:|---:|---:|
| Agaricus | 246 | 5.3 % | 52 |
| Amanita | 523 | 11.3 % | 113 |
| Boletus | 750 | 16.1 % | 161 |
| Cortinarius | 584 | 12.6 % | 125 |
| Entoloma | 255 | 5.5 % | 55 |
| Hygrocybe | 220 | 4.7 % | 47 |
| Lactarius | 1,049 | 22.6 % | 225 |
| Russula | 800 | 17.2 % | 172 |
| Suillus | 218 | 4.7 % | 46 |
| **Total** | **4,645** | 100 % | **996** |

El conjunto de validación (995 imágenes) mantiene las mismas proporciones por estratificación. **Desbalance:** Lactarius tiene 4.8 veces más imágenes que Suillus.

## 3. Proceso de recolección

Las imágenes provienen del dataset de Kaggle; el equipo no tomó fotos nuevas. Para cumplir con los requisitos del curso, el archivo se re-hospedó en Google Drive y se descomprime en Colab (`/content/hongos`). Las instrucciones de descarga están en `data/README.md`.

## 4. Preprocesamiento y limpieza

1. **Imágenes dañadas:** se intentó abrir cada archivo con PIL; **1 imagen** no se pudo leer y se eliminó.
2. **Duplicados:** se calculó el hash perceptual (pHash) de cada imagen y se eliminaron **77 duplicados** con el mismo hash. Esto evita que una misma foto quede a la vez en entrenamiento y en prueba (fuga de datos).
3. **Partición:** estratificada por clase, 70/15/15, con semilla 42 → **4,645 / 995 / 996**.
4. **Registro:** todo se guarda en `particiones.csv` con las columnas `ruta`, `clase`, `ancho`, `alto`, `phash` y `split`. Los tres modelos usan exactamente este archivo, por lo que la comparación es justa.

**Limitación de la limpieza:** pHash detecta copias exactas o casi exactas, pero no fotos distintas del mismo ejemplar (por ejemplo, dos ángulos del mismo hongo). Puede quedar cierta correlación entre particiones.

## 5. Usos

- **Usos adecuados:** investigación y docencia en clasificación de imágenes, comparación de arquitecturas, demostraciones educativas.
- **Usos no adecuados:** decidir si un hongo es comestible; identificar especies; usarlo como referencia de la funga mexicana.
- **Riesgos:** el sesgo geográfico y el desbalance pueden hacer que un modelo entrenado con estos datos falle con especies locales o con géneros poco representados. Ver `docs/informe_etico.pdf`.

## 6. Distribución y mantenimiento

- Las imágenes **no se suben** al repositorio por su tamaño; solo se incluyen las instrucciones (`data/README.md`) y el código de preparación.
- La licencia de uso es la indicada por el autor en la página de Kaggle; quien lo descargue debe revisarla.
- El equipo no mantiene el dataset original. Si cambia en Kaggle, `particiones.csv` permite reconstruir exactamente las particiones usadas.
