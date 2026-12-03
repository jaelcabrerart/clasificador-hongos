import os
os.environ['YOLO_AUTOINSTALL'] = 'False'
import cv2, json, time
from ultralytics import YOLO

AQUI = os.path.dirname(os.path.abspath(__file__))
modelo = YOLO(os.path.join(AQUI, 'hongos_yolov8n.onnx'), task='classify')
fichas = json.load(open(os.path.join(AQUI, 'fichas.json'), encoding='utf-8'))

def abrir_camara():
    for i in (0, 1, 2):
        c = cv2.VideoCapture(i)
        ok, f = c.read()
        if ok and f.mean() > 10:
            print('Usando cámara', i)
            return c
        c.release()
    return cv2.VideoCapture(0)
cam = abrir_camara()
if not cam.isOpened(): raise SystemExit('No se encontró cámara')
t_prev = time.time()
while True:
    ok, frame = cam.read()
    if not ok:
        break
    r = modelo.predict(frame, imgsz=224, device='cpu', verbose=False)[0]
    genero, conf = r.names[r.probs.top1], float(r.probs.top1conf)
    fps = 1 / (time.time() - t_prev); t_prev = time.time()

    color = (53, 74, 59) if conf >= 0.5 else (0, 140, 255)
    texto = f'{genero} {conf:.0%}' if conf >= 0.5 else f'Inseguro ({genero} {conf:.0%})'
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 70), (228, 239, 243), -1)
    cv2.putText(frame, texto, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    cv2.putText(frame, f'{fps:.0f} FPS', (frame.shape[1] - 130, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80, 80, 80), 2)
    cv2.putText(frame, 'No consumir hongos identificados con esta app', (15, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (38, 50, 169), 2)
    cv2.imshow('Clasificador de hongos - presiona Q para salir', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cam.release(); cv2.destroyAllWindows()
