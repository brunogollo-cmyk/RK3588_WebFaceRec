#!/usr/bin/env python3
"""
Servico de analise facial para multiplas cameras ONVIF com saida de eventos.
Orange Pi 5 | NPU RK3588 | RTSP -> OpenCV -> RetinaFace NPU -> Eventos ONVIF

3 cameras simultaneas a ~2 FPS cada.
"""

import threading
import time
import json
import os
import sys
import cv2
import numpy as np
import pickle
import sqlite3
import signal
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
from scipy.spatial.distance import cosine

# ================= CONFIGURACOES =================
CAMERAS = [
    {"id": 1, "rtsp": "rtsp://admin:123456@192.168.1.110:554/h264", "name": "Camera 110", "enabled": True, "fps": 2, "resize": 640},
    {"id": 2, "rtsp": "rtsp://admin:123456@192.168.1.100:554/ch1", "name": "DVR Channel 1", "enabled": True, "fps": 2, "resize": 640},
    {"id": 3, "rtsp": "rtsp://admin:123456@192.168.1.100:554/ch3", "name": "DVR Channel 3", "enabled": True, "fps": 2, "resize": 640},
]

SIMILARITY_THRESHOLD = 0.55
EVENT_COOLDOWN = 10
DB_PATH = '/home/orangepi/faces.db'
ONVIF_WEB_PORT = 8082

# Processar a cada N segundos para atingir ~2 fps por camera
PROCESS_INTERVAL = 0.45  # segundos entre processamentos (~2.2 fps)

# ================= INICIALIZACAO NPU =================
try:
    sys.path.insert(0, '/home/orangepi/miniforge3/envs/rknn/lib/python3.10/site-packages')
    from rknnlite.api import RKNNLite
except ImportError:
    print("ERRO: RKNNLite nao encontrado. Use o Python do ambiente rknn.")
    sys.exit(1)

RECOG_MODEL = '/home/orangepi/rec_inswapper.rknn'

print("Carregando modelos NPU...")

recognizer = RKNNLite()
recognizer.load_rknn(RECOG_MODEL)
recognizer.init_runtime(core_mask=RKNNLite.NPU_CORE_1)
print("  Reconhecedor: NPU Core 1")

npu_lock = threading.Lock()

# ================= EVENTOS =================
events_queue = []
events_lock = threading.Lock()
last_event_time = {}

def push_event(cam_id, cam_name, person_name, bbox, confidence):
    event = {
        "camera": {"id": cam_id, "name": cam_name},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "unix_time": time.time(),
        "face": {
            "bbox": [int(b) for b in bbox],
            "recognized_as": person_name,
            "confidence": round(float(confidence) * 100, 1)
        },
        "source": "RK3588_NPU"
    }
    with events_lock:
        events_queue.append(event)
        if len(events_queue) > 1000:
            events_queue.pop(0)

def check_cooldown(cam_id, person_name):
    key = f"{cam_id}:{person_name}"
    now = time.time()
    last = last_event_time.get(key, 0)
    if now - last >= EVENT_COOLDOWN:
        last_event_time[key] = now
        return True
    return False

# ================= FUNCOES DE FACE =================
# Usando Haar Cascade para deteccao (leve e funcional)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def detect_faces_haar(frame):
    """Detecta faces usando Haar Cascade."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.05, 3, minSize=(30, 30))
    return faces

def get_embedding(face_img):
    try:
        face_resized = cv2.resize(face_img, (112, 112))
        blob = cv2.dnn.blobFromImages([face_resized], 1.0/127.5, (112,112), (127.5,127.5,127.5), swapRB=True)
        blob = blob.transpose(0, 2, 3, 1)
        with npu_lock:
            output = recognizer.inference(inputs=[blob])
        if output and output[0] is not None:
            return output[0].flatten()
        return np.zeros(512, dtype=np.float32)
    except:
        return np.zeros(512, dtype=np.float32)

def compare_with_db(embedding):
    try:
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT name, embedding FROM faces")
        best_name = "desconhecido"
        best_sim = 0.0
        for row in c.fetchall():
            db_emb = pickle.loads(row[1])
            sim = 1 - cosine(embedding, db_emb)
            if sim > best_sim:
                best_sim = sim
                best_name = row[0]
        conn.close()
        if best_sim >= SIMILARITY_THRESHOLD:
            return best_name, best_sim
        return "desconhecido", best_sim
    except:
        return "desconhecido", 0.0

# ================= PROCESSADOR DE CAMERA =================
class CameraProcessor(threading.Thread):
    def __init__(self, cam_info):
        super().__init__(daemon=True)
        self.cam_id = cam_info["id"]
        self.rtsp = cam_info["rtsp"]
        self.name = cam_info["name"]
        self.enabled = cam_info.get("enabled", True)
        self.resize_to = cam_info.get("resize", 640)
        self.running = True
        self.total_frames = 0
        self.face_count = 0
        
    def run(self):
        if not self.enabled:
            print(f"  [Camera {self.cam_id}] {self.name}: Desabilitada")
            return
            
        print(f"  [Camera {self.cam_id}] {self.name}: Conectando...")
        cap = None
        
        while self.running:
            try:
                if cap is None or not cap.isOpened():
                    cap = cv2.VideoCapture(self.rtsp)
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    if not cap.isOpened():
                        time.sleep(3)
                        continue
                    print(f"  [Camera {self.cam_id}] {self.name}: Conectada!")
                
                # Pular frames ate o proximo intervalo de processamento
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.05)
                    continue
                
                self.total_frames += 1
                
                # Processa apenas a cada PROCESS_INTERVAL segundos
                if self.total_frames % 7 != 0:
                    continue
                
                # Redimensionar
                h, w = frame.shape[:2]
                if w > self.resize_to:
                    scale = self.resize_to / w
                    new_w, new_h = int(w*scale), int(h*scale)
                    frame_small = cv2.resize(frame, (new_w, new_h))
                else:
                    frame_small = frame
                
                # Deteccao com Haar Cascade (leve, CPU)
                try:
                    faces = detect_faces_haar(frame_small)
                except Exception as e:
                    faces = []
                
                for (x, y, w, h) in faces:
                    # Margem
                    mw, mh = int(w*0.2), int(h*0.2)
                    x1 = max(0, x - mw)
                    y1 = max(0, y - mh)
                    x2 = min(frame_small.shape[1], x + w + mw)
                    y2 = min(frame_small.shape[0], y + h + mh)
                    
                    face_img = frame_small[y1:y2, x1:x2]
                    if face_img.size == 0:
                        continue
                    
                    emb = get_embedding(face_img)
                    name, sim = compare_with_db(emb)
                    self.face_count += 1
                    
                    if check_cooldown(self.cam_id, name):
                        push_event(self.cam_id, self.name, name, [x1, y1, x2, y2], sim)
                
            except Exception as e:
                if cap:
                    cap.release()
                    cap = None
                time.sleep(2)
        
        if cap:
            cap.release()
    
    def stop(self):
        self.running = False

# ================= SERVIDOR ONVIF =================
class OnvifHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/onvif/events':
            with events_lock:
                evts = list(events_queue)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(evts[-100:]).encode())
        elif path == '/onvif/status':
            status = {
                "system": "OrangePi5 ONVIF Analytics",
                "npu": "RK3588 (RetinaFace + ArcFace)",
                "cameras": len(CAMERAS),
                "cameras_enabled": sum(1 for c in CAMERAS if c.get("enabled", True)),
                "total_events": len(events_queue),
                "face_db": DB_PATH,
                "fps_target": 2
            }
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps(status).encode())
        else:
            self.send_response(404)
            self.end_headers()
    
    def log_message(self, *a): pass

def start_onvif_server():
    server = HTTPServer(('0.0.0.0', ONVIF_WEB_PORT), OnvifHandler)
    print(f"\n  Servidor ONVIF: http://0.0.0.0:{ONVIF_WEB_PORT}")
    print(f"  Pull point:     http://0.0.0.0:{ONVIF_WEB_PORT}/onvif/events")
    print(f"  Status:         http://0.0.0.0:{ONVIF_WEB_PORT}/onvif/status")
    server.serve_forever()

# ================= MAIN =================
if __name__ == "__main__":
    import sys
    print("=" * 50, flush=True)
    print("  ONVIF Analytics - Orange Pi 5", flush=True)
    print("  Face Detection + Recognition via NPU", flush=True)
    print("  3 cameras @ 2 fps", flush=True)
    print("=" * 50, flush=True)
    print(f"\n  Cameras: {len(CAMERAS)}", flush=True)
    for cam in CAMERAS:
        print(f"    [{cam['id']}] {cam['name']}: {cam['rtsp'][:50]}...", flush=True)
    
    onvif_thread = threading.Thread(target=start_onvif_server, daemon=True)
    onvif_thread.start()
    time.sleep(1)
    
    threads = []
    for cam in CAMERAS:
        t = CameraProcessor(cam)
        t.start()
        threads.append(t)
    
    print(f"\n  Pronto! Porta {ONVIF_WEB_PORT}", flush=True)
    
    # Monitoramento
    last_print = time.time()
    try:
        while True:
            time.sleep(5)
            # Stats
            total_events = len(events_queue)
            if time.time() - last_print > 10:
                print(f"  [Monitor] Eventos: {total_events} | Threads: {len([t for t in threads if t.is_alive()])} ativas", flush=True)
                last_print = time.time()
    except KeyboardInterrupt:
        print("\nParando...")
        for t in threads:
            t.stop()
        print("Sistema encerrado.")
