import os, json
import gradio as gr
import pandas as pd
from ultralytics import YOLO

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
modelo = YOLO(os.path.join(AQUI, 'hongos_yolov8n.onnx'), task='classify')
fichas = json.load(open(os.path.join(AQUI, 'fichas.json'), encoding='utf-8'))

def ficha_html(genero, conf):
    f = fichas[genero]
    alerta = '' if conf >= 0.5 else "<p style='color:#e67e22'><b>Confianza baja: intenta con otra foto.</b></p>"
    return f"""<div style='padding:16px;border-radius:12px;background:rgba(120,120,120,.08)'>
      <h2 style='margin-top:0'>🍄 {f['nombre']} <small>({conf:.0%})</small></h2>{alerta}
      <p><b>Aspecto:</b> {f['color']}</p><p><b>Dónde crece:</b> {f['regiones']}</p>
      <p><b>Toxicidad:</b> {f['toxicidad']}</p><p><b>Curiosidad:</b> {f['curiosidad']}</p>
      <p style='color:#c0392b;font-weight:bold'>⚠️ {f['aviso']}</p></div>"""

def clasificar(img):
    if img is None:
        return {}, 'Sube o toma una foto.'
    r = modelo.predict(img, imgsz=224, verbose=False)[0]
    probs = {r.names[i]: float(p) for i, p in enumerate(r.probs.data.tolist())}
    return probs, ficha_html(r.names[r.probs.top1], float(r.probs.top1conf))

ruta_comp = os.path.join(RAIZ, 'eval', 'comparacion_modelos.csv')
comp = pd.read_csv(ruta_comp) if os.path.exists(ruta_comp) else pd.DataFrame()
ruta_cm = os.path.join(RAIZ, 'docs', 'figuras', 'cnn80_matriz_confusion.png')

with gr.Blocks(theme=gr.themes.Soft(primary_hue='green'), title='Clasificador de hongos') as demo:
    gr.Markdown('# 🍄 Clasificador de géneros de hongos\nYOLOv8n · 9 géneros · F1 macro 0.876 en prueba')
    with gr.Tab('Clasificar'):
        with gr.Row():
            entrada = gr.Image(sources=['webcam', 'upload'], type='filepath', label='Foto del hongo')
            with gr.Column():
                salida = gr.Label(num_top_classes=3, label='Género más probable')
                ficha = gr.HTML()
        gr.Button('Clasificar', variant='primary').click(clasificar, entrada, [salida, ficha])
    with gr.Tab('Comparación de modelos'):
        gr.Markdown('ResNet50 es un poco más preciso (F1 0.895 contra 0.876), pero YOLOv8n es 16 veces más ligero y unas 12 veces más rápido en CPU.')
        gr.Dataframe(comp)
        if os.path.exists(ruta_cm):
            gr.Image(ruta_cm, label='Matriz de confusión · CNN base')
    gr.Markdown('<small>Proyecto final · Deep Learning · Visión por computadora</small>')

if __name__ == '__main__':
    demo.launch(share=True)
