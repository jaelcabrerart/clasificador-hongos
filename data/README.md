# Datos

Los datos **no se suben** al repositorio por su tamaño (≈1.9 GB).

## Descarga

1. Descarga el dataset de Kaggle *Mushrooms classification – Common genus's images* (9 géneros).
2. Descomprímelo de modo que las imágenes queden en `Mushrooms/<Género>/*.jpg`.
3. En Colab, el proyecto espera el archivo zip en `MyDrive/proyecto_hongos/` y lo descomprime en `/content/hongos`.

## Preparación

El cuaderno `notebooks/01_datos.ipynb`:
- elimina 1 imagen dañada y 77 duplicadas (hash perceptual, pHash) → 6,636 imágenes;
- genera la partición estratificada 70/15/15 con semilla 42 → 4,645 / 995 / 996;
- guarda `particiones.csv` con las columnas `ruta`, `clase`, `ancho`, `alto`, `phash` y `split`.

Todos los modelos usan ese mismo `particiones.csv`.
