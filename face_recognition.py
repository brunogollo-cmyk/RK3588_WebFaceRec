#!/usr/bin/env python3
"""
Sistema de Reconhecimento Facial - Orange Pi 5 (Headless)
Camera USB + NPU RK3588 | Interface Web + Terminal
"""

import cv2
import numpy as np
import sqlite3
import pickle
import time
import os
import sys
import threading
import json
import base64
import urllib.request
import sys
sys.path.insert(0, '/home/orangepi/config')
from config_manager import ConfigManager
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
from rknnlite.api import RKNNLite
from scipy.spatial.distance import cosine

# ==================== CONFIGURACOES ====================
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

DETECT_MODEL = '/home/orangepi/retinaface.rknn'
RECOG_MODEL = '/home/orangepi/rec_inswapper.rknn'
DB_PATH = '/home/orangepi/faces.db'
WEB_PORT = 5000

SIMILARITY_THRESHOLD = 0.70
MIN_FACE_SIZE = (30, 30)  # reduzido para detectar faces menores
FACE_MARGIN = 0.20
DETECTION_INTERVAL = 4  # processa deteccao a cada N frames (1/4 da frequencia)
MAX_LOG_ENTRIES = 100
DETECTION_COOLDOWN = 3  # segundos entre detecoes similares

# ==================== STREAM EXTERNO (WiFi) ====================
USE_EXTERNAL_STREAM = False  # True = usar stream MJPEG via WiFi
EXTERNAL_STREAM_URL = "http://192.168.0.38:8080/stream"
SKIP_LOCAL_DETECTION = False  # True = nao detecta localmente, apenas reconhece
FACE_DETECTION_MODE = "auto"  # auto, local, remote
_stream_state = {"conn": None, "buf": bytearray()}

# ==================== VARIAVEIS GLOBAIS ====================
latest_frame = None
latest_faces = []
recognition_log = []
detection_log = []
last_seen = {}
last_detected = {}  # evita log repetido de desconhecidos
LOG_COOLDOWN = 5
lock = threading.Lock()

# ==================== INICIALIZACAO NPU ====================
print("Carregando modelos NPU...")
# RK3588: 3 NPU cores. Detector usa 0+1, Recognizer usa 2 (paralelo)
detector = RKNNLite()
detector.load_rknn(DETECT_MODEL)
detector.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1)
print("OK: Detector carregado (NPU cores 0+1)!")

recognizer = RKNNLite()
recognizer.load_rknn(RECOG_MODEL)
recognizer.init_runtime(core_mask=RKNNLite.NPU_CORE_2)
print("OK: Reconhecedor carregado (NPU core 2)!")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ==================== FUNCOES ====================
def get_stream_frame(url):
    global _stream_state
    try:
        if _stream_state["conn"] is None:
            _stream_state["conn"] = urllib.request.urlopen(url, timeout=10)
            _stream_state["buf"] = bytearray()
            print(f"[i] Conectado ao stream externo: {url}")
        req = _stream_state["conn"]
        buf = _stream_state["buf"]
        timeout_end = time.time() + 3
        while time.time() < timeout_end:
            chunk = req.read(65536)
            if not chunk:
                _stream_state["conn"] = None
                _stream_state["buf"] = bytearray()
                return None
            buf.extend(chunk)
            s = buf.find(b"\xff\xd8")
            if s == -1:
                continue
            e = buf.find(b"\xff\xd9", s+2)
            if e == -1:
                if len(buf) - s > 500000:
                    del buf[:s]
                continue
            jpg = bytes(buf[s:e+2])
            del buf[:e+2]
            frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                return frame
    except Exception as e:
        _stream_state["conn"] = None
        _stream_state["buf"] = bytearray()
    return None

def get_embedding(face_img):
    face_resized = cv2.resize(face_img, (112, 112))
    # Mesmo preprocessamento do RKNN-Inswapper (swapRB=True, NCHW->NHWC)
    blob = cv2.dnn.blobFromImages([face_resized], 1.0/127.5, (112,112), (127.5,127.5,127.5), swapRB=True)
    blob = blob.transpose(0, 2, 3, 1)  # NCHW -> NHWC
    output = recognizer.inference(inputs=[blob])
    if output is None or output[0] is None:
        return np.zeros(512, dtype=np.float32)
    return output[0].flatten()

def compare_with_db(embedding):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT name, embedding FROM faces")
    best_name = "Desconhecido"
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
    return "Desconhecido", best_sim

def init_detections_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS detections
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  timestamp TEXT, embedding BLOB, thumbnail BLOB,
                  best_match TEXT, best_sim REAL)''')
    conn.commit()
    conn.close()

def register_new_face(name, embedding):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO faces (name, embedding) VALUES (?, ?)",
              (name, pickle.dumps(embedding)))
    conn.commit()
    
    # Revisitar deteccoes passadas: ver se alguma bate com o novo cadastro
    c.execute("SELECT id, embedding FROM detections")
    matched = 0
    for row in c.fetchall():
        old_emb = pickle.loads(row[1])
        sim = 1 - cosine(embedding, old_emb)
        if sim >= SIMILARITY_THRESHOLD:
            c.execute("UPDATE detections SET best_match=?, best_sim=? WHERE id=?",
                      (name, sim, row[0]))
            matched += 1
    conn.commit()
    conn.close()
    if matched > 0:
        print(f"  🔍 {matched} deteccoes passadas identificadas como {name}!")
    return True

def list_registered_faces():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, name, created_at FROM faces")
    faces = [{"id": r[0], "name": r[1], "created": r[2]} for r in c.fetchall()]
    conn.close()
    return faces

def delete_face(face_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM faces WHERE id = ?", (face_id,))
    conn.commit()
    conn.close()
    return True

# ==================== SERVIDOR WEB ====================
class FaceHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/':
            self.serve_index()
        elif path == '/video':
            self.serve_video()
        elif path == '/api/faces':
            self.serve_json(list_registered_faces())
        elif path == '/api/status':
            with lock:
                faces_count = len(latest_faces)
            self.serve_json({"faces_detected": faces_count, "status": "running"})
        elif path == '/api/log':
            with lock:
                log = list(recognition_log)
            self.serve_json(log)
        elif path == '/manage':
            self.serve_manage()
        elif path == '/api/faces/detail':
            self.serve_faces_detail()
        elif path == '/api/stream/config':
            self.serve_json({
                "use_external": USE_EXTERNAL_STREAM,
                "url": EXTERNAL_STREAM_URL,
                "skip_detection": SKIP_LOCAL_DETECTION,
                "mode": FACE_DETECTION_MODE
            })
        elif path == '/api/stream/sources':
            self.serve_json({"sources": [
                {"name": "Camera USB Local", "url": "", "type": "local"},
                {"name": "Pi Zero 2W (192.168.0.38)", "url": "http://192.168.0.38:8080/stream", "type": "mjpeg"},
                {"name": "Stream Personalizado", "url": "", "type": "custom"}
            ]})
        elif path == '/api/detections':
            with lock:
                dets = list(detection_log)
            self.serve_json(dets)
        elif path == '/config':
            self.serve_config_page()
        elif path == '/api/config':
            cfg = ConfigManager()
            cfg.load()
            self.serve_json(cfg.get_all())
        elif path == '/archive':
            try:
                with open('./templates/archive.html') as f:
                    html = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.end_headers()
                self.wfile.write(html.encode())
            except:
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.end_headers()
                self.wfile.write(b'<html><body><h1>Arquivo</h1></body></html>')
        elif path == '/api/detections/all':
            self.serve_detections_page()
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_POST(self):
        path = urlparse(self.path).path
        if path == '/api/register':
            content_len = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(content_len))
            name = data.get('name', '').strip()
            if name:
                with lock:
                    frame = latest_frame.copy() if latest_frame is not None else None
                if frame is not None:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.05, 3, minSize=MIN_FACE_SIZE)  # mais sensivel
                    if len(faces) > 0:
                        x, y, w, h = max(faces, key=lambda f: f[2]*f[3])
                        emb = get_embedding(frame[y:y+h, x:x+w])
                        register_new_face(name, emb)
                        self.serve_json({"success": True, "message": f"{name} cadastrado!"})
                    else:
                        self.serve_json({"success": False, "message": "Nenhum rosto detectado"})
                else:
                    self.serve_json({"success": False, "message": "Camera nao disponivel"})
            else:
                self.serve_json({"success": False, "message": "Nome invalido"})
        elif path == '/api/stream/config':
            content_len = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(content_len))
            global USE_EXTERNAL_STREAM, EXTERNAL_STREAM_URL, SKIP_LOCAL_DETECTION
            global _stream_state
            url_externo = data.get("url", "").strip()
            use_external = data.get("use_external", False)
            skip_detect = data.get("skip_detection", None)
            if url_externo:
                EXTERNAL_STREAM_URL = url_externo
            USE_EXTERNAL_STREAM = use_external
            if skip_detect is not None:
                SKIP_LOCAL_DETECTION = skip_detect
            _stream_state["conn"] = None
            _stream_state["buf"] = bytearray()
            self.serve_json({
                "status": "ok",
                "use_external": USE_EXTERNAL_STREAM,
                "url": EXTERNAL_STREAM_URL,
                "skip_detection": SKIP_LOCAL_DETECTION
            })
        elif path == '/api/config/save':
            content_len = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(content_len))
            cfg = ConfigManager()
            cfg.load()
            # Atualizar config com dados recebidos
            for key, value in data.items():
                if isinstance(value, dict):
                    for subkey, subval in value.items():
                        cfg.set(key, subkey, subval)
                else:
                    cfg.set(key, value)
            # Se mudou stream, aplicar imediatamente
            if 'stream' in data:
                s = data['stream']
                if 'mode' in s:
                    USE_EXTERNAL_STREAM = s['mode'] == 'external'
                if 'external_url' in s:
                    EXTERNAL_STREAM_URL = s['external_url']
                if 'skip_detection' in s:
                    SKIP_LOCAL_DETECTION = s['skip_detection']

                _stream_state["conn"] = None
                _stream_state["buf"] = bytearray()
            self.serve_json({"status": "ok", "message": "Configuração salva!"})
        elif path == '/api/delete':
            content_len = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(content_len))
            fid = data.get('id')
            if fid:
                delete_face(int(fid))
                self.serve_json({"success": True, "message": f"ID {fid} removido"})
            else:
                self.serve_json({"success": False, "message": "ID invalido"})
        elif path == '/api/recognize':
            content_len = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(content_len))
            det_id = data.get('id')
            name = data.get('name', '').strip()
            if not name:
                self.serve_json({"success": False, "message": "Nome invalido"})
                return
            # Buscar embedding da deteccao pelo ID
            conn = sqlite3.connect(DB_PATH)
            c = conn.cursor()
            c.execute("SELECT embedding FROM detections WHERE id=?", (int(det_id),))
            row = c.fetchone()
            conn.close()
            if row:
                emb = pickle.loads(row[0])
                register_new_face(name, emb)
                # Atualizar deteccao no banco e no log
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute("UPDATE detections SET best_match=? WHERE id=?", (name, int(det_id)))
                conn.commit()
                conn.close()
                with lock:
                    for entry in detection_log:
                        if entry['id'] == int(det_id):
                            entry['best_match'] = name
                            entry['sim'] = 100
                self.serve_json({"success": True, "message": f"{name} reconhecido!"})
            else:
                self.serve_json({"success": False, "message": "Deteccao nao encontrada"})
        elif path == '/api/detections/delete':
            content_len = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(content_len))
            det_id = data.get('id')
            if det_id:
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute("DELETE FROM detections WHERE id=?", (int(det_id),))
                conn.commit()
                conn.close()
                with lock:
                    for i, e in enumerate(detection_log):
                        if e['id'] == int(det_id):
                            detection_log.pop(i)
                            break
                self.serve_json({"success": True, "message": "Deteccao removida"})
            else:
                self.serve_json({"success": False, "message": "ID invalido"})
        elif path == '/archive':
            self.serve_archive()
        elif path == '/api/detections/all':
            self.serve_detections_page()
        elif path == '/api/detections/undo':
            content_len = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(content_len))
            det_id = data.get('id')
            if det_id:
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute("UPDATE detections SET best_match='Desconhecido', best_sim=0 WHERE id=?", (int(det_id),))
                conn.commit()
                conn.close()
                with lock:
                    for e in detection_log:
                        if e['id'] == int(det_id):
                            e['best_match'] = 'Desconhecido'
                            e['sim'] = 0
                self.serve_json({"success": True, "message": "Reconhecimento desfeito"})
            else:
                self.serve_json({"success": False, "message": "ID invalido"})
        elif path == '/api/faces/rename':
            content_len = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(content_len))
            fid = data.get('id')
            new_name = data.get('name', '').strip()
            if fid and new_name:
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute("UPDATE faces SET name=? WHERE id=?", (new_name, int(fid)))
                # Atualizar deteccoes relacionadas
                old_name = c.execute("SELECT name FROM faces WHERE id=?", (int(fid),)).fetchone()
                conn.commit()
                conn.close()
                self.serve_json({"success": True, "message": f"Renomeado para {new_name}"})
            else:
                self.serve_json({"success": False, "message": "Dados invalidos"})
        elif path == '/api/faces/swap':
            content_len = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(content_len))
            id1 = data.get('id1')
            id2 = data.get('id2')
            if id1 and id2:
                conn = sqlite3.connect(DB_PATH)
                c = conn.cursor()
                c.execute("SELECT name FROM faces WHERE id=?", (int(id1),))
                name1 = c.fetchone()
                c.execute("SELECT name FROM faces WHERE id=?", (int(id2),))
                name2 = c.fetchone()
                if name1 and name2:
                    # Trocar nomes (mantendo embeddings)
                    c.execute("UPDATE faces SET name=? WHERE id=?", (name2[0], int(id1)))
                    c.execute("UPDATE faces SET name=? WHERE id=?", (name1[0], int(id2)))
                    conn.commit()
                    conn.close()
                    self.serve_json({"success": True, "message": f"Nomes trocados: {name1[0]} <-> {name2[0]}"})
                else:
                    conn.close()
                    self.serve_json({"success": False, "message": "IDs nao encontrados"})
            else:
                self.serve_json({"success": False, "message": "Selecione duas faces"})
        elif path == '/api/service/toggle':
            content_len = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(content_len))
            service_name = data.get('name', '')
            action = data.get('action', 'toggle')
            try:
                import subprocess
                if action == 'toggle':
                    r = subprocess.run(['systemctl', 'is-active', service_name], capture_output=True, text=True, timeout=5)
                    is_active = r.stdout.strip() == 'active'
                    cmd = 'stop' if is_active else 'start'
                    subprocess.run(['systemctl', cmd, service_name], timeout=10)
                    self.serve_json({"status": "ok", "message": f"{service_name} {'parado' if is_active else 'iniciado'}"})
                else:
                    subprocess.run(['systemctl', action, service_name], timeout=10)
                    self.serve_json({"status": "ok", "message": f"{action} {service_name}"})
            except Exception as e:
                self.serve_json({"status": "error", "message": str(e)})
        elif path == '/api/rerun-recognition':
            result = rerun_recognition()
            self.serve_json(result)
        else:
            self.send_response(404)
            self.end_headers()
    
    def serve_json(self, data):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data, default=str).encode())
    
    def serve_config_page(self):
        try:
            with open('/home/orangepi/config/config_panel.html', 'r') as f:
                html = f.read()
        except:
            html = '<html><body><h1>Painel de Configuração</h1><p>Arquivo nao encontrado.</p></body></html>'
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode())

    def serve_video(self):
        with lock:
            frame = latest_frame.copy() if latest_frame is not None else None
        if frame is None:
            self.send_response(503)
            self.end_headers()
            return
        _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        self.send_response(200)
        self.send_header('Content-Type', 'image/jpeg')
        self.send_header('Cache-Control', 'no-cache')
        self.end_headers()
        self.wfile.write(jpeg.tobytes())
    
    def serve_index(self):
        html = open('/home/orangepi/templates/index.html', 'r').read()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode())
        html = open('/home/orangepi/templates/index.html', 'r').read()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode())

    def serve_detections_page(self):
        query = urlparse(self.path).query
        params = {}
        for p in query.split('&'):
            if '=' in p:
                k, v = p.split('=', 1)
                params[k] = v
        page = int(params.get('page', 1))
        per_page = 50
        offset_val = (page - 1) * per_page
        filter_type = params.get('type', 'all')
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        
        if filter_type == 'known':
            c.execute("SELECT COUNT(*) FROM detections WHERE best_match != 'Desconhecido'")
        elif filter_type == 'unknown':
            c.execute("SELECT COUNT(*) FROM detections WHERE best_match = 'Desconhecido'")
        else:
            c.execute("SELECT COUNT(*) FROM detections")
        total = c.fetchone()[0]
        
        if filter_type == 'known':
            c.execute("SELECT id, timestamp, best_match, best_sim, thumbnail FROM detections WHERE best_match != 'Desconhecido' ORDER BY id DESC LIMIT ? OFFSET ?", (per_page, offset_val))
        elif filter_type == 'unknown':
            c.execute("SELECT id, timestamp, best_match, best_sim, thumbnail FROM detections WHERE best_match = 'Desconhecido' ORDER BY id DESC LIMIT ? OFFSET ?", (per_page, offset_val))
        else:
            c.execute("SELECT id, timestamp, best_match, best_sim, thumbnail FROM detections ORDER BY id DESC LIMIT ? OFFSET ?", (per_page, offset_val))
        
        results = []
        for row in c.fetchall():
            thumb_b64 = base64.b64encode(row[4]).decode() if row[4] else ''
            results.append({
                "id": row[0],
                "time": row[1],
                "name": row[2],
                "sim": round(row[3] * 100) if row[3] else 0,
                "thumb": thumb_b64
            })
        conn.close()
        self.serve_json({"detections": results, "total": total, "page": page, "pages": max(1, (total + per_page - 1) // per_page)})
    
    def serve_faces_detail(self):
        """Retorna faces cadastradas com thumbnail da deteccao"""
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT id, name, created_at, embedding FROM faces ORDER BY id")
        faces = []
        for row in c.fetchall():
            # Buscar thumbnail de deteccao com mesmo nome
            c2 = conn.cursor()
            c2.execute("SELECT thumbnail FROM detections WHERE best_match=? AND thumbnail IS NOT NULL ORDER BY id DESC LIMIT 1", (row[1],))
            thumb_row = c2.fetchone()
            thumb_b64 = base64.b64encode(thumb_row[0]).decode() if thumb_row and thumb_row[0] else ''
            faces.append({
                "id": row[0],
                "name": row[1],
                "created": row[2],
                "thumb": thumb_b64
            })
        conn.close()
        self.serve_json(faces)
    
    def serve_manage(self):
        html = '''<!DOCTYPE html>
<html lang="pt">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Gerenciar Rostos - Face Recognition</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:Arial;background:#1a1a2e;color:#eee;padding:10px}
h1{color:#e94560;text-align:center;margin:10px 0}
a{color:#e94560;text-decoration:none}
.toolbar{text-align:center;margin:10px}
.toolbar button{padding:10px 20px;margin:5px;border:none;border-radius:6px;cursor:pointer;font-size:14px;font-weight:bold}
.btn-swap{background:#2196F3;color:#fff}
.btn-back{background:#555;color:#fff}
.faces-grid{display:flex;flex-wrap:wrap;gap:15px;justify-content:center;max-width:900px;margin:0 auto}
.face-card{background:#16213e;border-radius:10px;padding:12px;width:180px;text-align:center;cursor:pointer;transition:0.2s;position:relative}
.face-card:hover{background:#1e2d4a}
.face-card.selected{border:3px solid #2196F3;background:#1a2d50}
.face-card img{width:100px;height:100px;border-radius:8px;object-fit:cover;background:#0a0a1a}
.face-card .name{font-weight:bold;margin:6px 0 2px;font-size:15px}
.face-card .id{font-size:11px;color:#aaa}
.face-card .actions{margin-top:6px;display:flex;gap:4px;justify-content:center}
.face-card .actions button{padding:4px 10px;border:none;border-radius:4px;cursor:pointer;font-size:11px}
.btn-edit{background:#ff9800;color:#fff}
.btn-del{background:#c0392b;color:#fff}
.modal-overlay{display:none;position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,0.85);z-index:1000;justify-content:center;align-items:center}
.modal-overlay.active{display:flex}
.modal-box{background:#16213e;padding:20px;border-radius:12px;text-align:center;max-width:350px}
.modal-box input{padding:10px;font-size:16px;border-radius:5px;border:none;width:220px;margin:8px}
.modal-box button{padding:10px 20px;margin:5px;border:none;border-radius:5px;cursor:pointer;font-size:14px;font-weight:bold}
</style>
</head>
<body>
<a href="/" class="btn-back" style="padding:8px 16px;border-radius:5px;display:inline-block;margin:5px">← Câmera</a>
<a href="/archive" class="btn-back" style="padding:8px 16px;border-radius:5px;display:inline-block;margin:5px">📁 Arquivo</a>
<h1>📷 Gerenciar Rostos Cadastrados</h1>
<div class="toolbar">
    <button class="btn-swap" onclick="doSwap()">🔄 Trocar Nomes (selecione 2)</button>
    <span id="swapInfo" style="color:#aaa;font-size:13px;margin-left:10px"></span>
</div>
<div class="faces-grid" id="facesGrid"></div>

<div class="modal-overlay" id="editModal">
<div class="modal-box">
<h3>✏️ Renomear</h3>
<input id="editName" type="text" placeholder="Novo nome...">
<div>
<button onclick="confirmRename()" style="background:#4CAF50;color:#fff">✔ Salvar</button>
<button onclick="closeModal()" style="background:#c0392b;color:#fff">✕ Cancelar</button>
</div>
</div>
</div>

<script>
var selectedFaces = [];
var currentEditId = null;

function loadFaces(){
    fetch('/api/faces/detail')
        .then(r => r.json())
        .then(faces => {
            var html = '';
            faces.forEach(f => {
                var sel = selectedFaces.includes(f.id) ? ' selected' : '';
                var thumb = f.thumb ? '<img src="data:image/jpeg;base64,'+f.thumb+'" alt="'+f.name+'">' : '<div style="width:100px;height:100px;background:#0a0a1a;border-radius:8px;display:flex;align-items:center;justify-content:center;margin:0 auto;font-size:40px">👤</div>';
                html += '<div class="face-card'+sel+'" id="card-'+f.id+'" onclick="toggleSelect('+f.id+')">'+
                    thumb+
                    '<div class="name">'+f.name+'</div>'+
                    '<div class="id">ID: '+f.id+' | '+f.created+'</div>'+
                    '<div class="actions">'+
                    '<button class="btn-edit" onclick="event.stopPropagation();editFace('+f.id+', \\''+f.name.replace(/'/g, "\\'")+'\\')">✏️ Editar</button>'+
                    '<button class="btn-del" onclick="event.stopPropagation();delFace('+f.id+')">🗑</button>'+
                    '</div></div>';
            });
            if(faces.length===0) html = '<p style="color:#aaa;text-align:center;margin:40px">Nenhum rosto cadastrado ainda.</p>';
            document.getElementById('facesGrid').innerHTML = html;
            updateSwapInfo();
        });
}

function toggleSelect(id){
    var idx = selectedFaces.indexOf(id);
    if(idx >= 0) selectedFaces.splice(idx,1);
    else {
        if(selectedFaces.length >= 2) selectedFaces.shift();
        selectedFaces.push(id);
    }
    loadFaces();
}

function updateSwapInfo(){
    var info = document.getElementById('swapInfo');
    if(selectedFaces.length === 0) info.textContent = '';
    else if(selectedFaces.length === 1) info.textContent = 'Selecione mais 1 face para trocar';
    else info.textContent = '2 faces selecionadas. Clique em Trocar Nomes!';
}

function doSwap(){
    if(selectedFaces.length < 2) return alert('Selecione 2 faces primeiro!');
    if(!confirm('Trocar os nomes entre estas 2 faces?')) return;
    fetch('/api/faces/swap', {method:'POST', body:JSON.stringify({id1:selectedFaces[0], id2:selectedFaces[1]})})
        .then(r => r.json())
        .then(d => { alert(d.message); selectedFaces=[]; loadFaces(); });
}

function editFace(id, oldName){
    currentEditId = id;
    document.getElementById('editName').value = oldName;
    document.getElementById('editModal').classList.add('active');
}

function confirmRename(){
    var name = document.getElementById('editName').value.trim();
    if(!name) return alert('Digite um nome!');
    fetch('/api/faces/rename', {method:'POST', body:JSON.stringify({id:currentEditId, name:name})})
        .then(r => r.json())
        .then(d => { alert(d.message); closeModal(); loadFaces(); });
}

function closeModal(){
    document.getElementById('editModal').classList.remove('active');
    currentEditId = null;
}

function delFace(id){
    if(!confirm('Remover este rosto?')) return;
    fetch('/api/delete', {method:'POST', body:JSON.stringify({id:id})})
        .then(r => r.json())
        .then(d => { alert(d.message); loadFaces(); });
}

loadFaces();
</script>
</body></html>'''
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode())
    
    def serve_archive(self):
        html = '''<!DOCTYPE html>
<html lang="pt">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Arquivo - Reconhecimento Facial</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:Arial;background:#1a1a2e;color:#eee;padding:10px}
h1{color:#e94560;text-align:center;margin:10px 0}
a{color:#e94560;text-decoration:none}
.tabs{display:flex;justify-content:center;gap:5px;margin:10px 0}
.tab{padding:8px 16px;background:#16213e;border:none;color:#eee;cursor:pointer;border-radius:5px}
.tab.active{background:#e94560;color:#fff}
.detection{background:#16213e;padding:12px;margin:8px 0;border-radius:8px;display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.detection img{width:64px;height:64px;border-radius:6px;object-fit:cover}
.detection .info{flex:1;min-width:150px}
.detection .name{font-weight:bold;font-size:18px}
.detection .name.unknown{color:#ffaa00}
.detection .meta{font-size:12px;color:#aaa}
.detection .actions{display:flex;gap:5px}
.detection button{padding:6px 12px;border:none;border-radius:4px;cursor:pointer;font-size:12px}
.btn-rec{background:#4CAF50;color:#fff}
.btn-undo{background:#ff9800;color:#fff}
.btn-del{background:#c0392b;color:#fff}
.pagination{text-align:center;margin:15px 0}
.pagination button{padding:8px 14px;margin:0 3px;background:#16213e;color:#eee;border:none;border-radius:4px;cursor:pointer}
.pagination button.active{background:#e94560}
.modal{display:none;position:fixed;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,0.85);z-index:1000;justify-content:center;align-items:center}
.modal.active{display:flex}
.modal-content{background:#16213e;padding:20px;border-radius:12px;text-align:center;max-width:90%}
.modal img{max-width:300px;max-height:300px;border-radius:8px;margin:10px}
.modal input{padding:10px;font-size:16px;border-radius:5px;border:none;width:200px;margin:5px}
.modal button{padding:10px 20px;margin:5px;border:none;border-radius:5px;cursor:pointer;font-size:14px}
.btn-confirm{background:#4CAF50;color:#fff}
.btn-cancel{background:#c0392b;color:#fff}
.back-link{display:block;text-align:center;margin:10px;color:#e94560}
</style>
</head>
<body>
<a href="/" class="back-link">← Voltar para Câmera</a>
<h1>📁 Arquivo de Detecções</h1>
<div class="tabs">
<button class="tab active" onclick="loadPage('all')">Todas</button>
<button class="tab" onclick="loadPage('known')">Reconhecidas</button>
<button class="tab" onclick="loadPage('unknown')">Desconhecidas</button>
</div>
<div id="detectionList"></div>
<div id="pagination" class="pagination"></div>

<!-- Modal Zoom -->
<div class="modal" id="zoomModal">
<div class="modal-content">
<h3 id="modalTitle">Reconhecer Pessoa</h3>
<img id="modalImg" src="" alt="Face">
<p style="color:#aaa;font-size:13px">Confirme que esta é a pessoa correta</p>
<input id="modalName" type="text" placeholder="Nome da pessoa...">
<div>
<button class="btn-confirm" onclick="confirmRecognition()">✔ Confirmar</button>
<button class="btn-cancel" onclick="closeModal()">✕ Cancelar</button>
</div>
</div>
</div>

<script>
var currentType = 'all';
var currentPage = 1;
var currentDetId = null;

function loadPage(type, page){
    if(type) currentType = type;
    if(page) currentPage = page;
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelector('.tab:nth-child(' + ({all:1,known:2,unknown:3}[currentType]) + ')').classList.add('active');
    fetch('/api/detections/all?type='+currentType+'&page='+currentPage)
        .then(r => r.json())
        .then(d => {
            var html = '';
            d.detections.forEach(e => {
                var cls = e.name != 'Desconhecido' ? 'name' : 'name unknown';
                var label = e.name != 'Desconhecido' ? '🟢 '+e.name : '❓ Desconhecido';
                var actions = '';
                if(e.name == 'Desconhecido'){
                    actions += '<button class="btn-rec" onclick="openRecognize('+e.id+', \\''+e.thumb+'\\')">✔ Reconhecer</button>';
                } else {
                    actions += '<button class="btn-undo" onclick="undoRecognition('+e.id+')">↩ Desfazer</button>';
                }
                actions += '<button class="btn-del" onclick="removeDet('+e.id+')">✕</button>';
                html += '<div class="detection"><img src="data:image/jpeg;base64,'+e.thumb+'">'+
                    '<div class="info"><div class="'+cls+'">'+label+'</div>'+
                    '<div class="meta">'+e.time+' | Sim: '+e.sim+'%</div></div>'+
                    '<div class="actions">'+actions+'</div></div>';
            });
            if(d.detections.length==0) html = '<p style="text-align:center;color:#aaa">Nenhuma deteccao.</p>';
            document.getElementById('detectionList').innerHTML = html;
            
            var pag = '';
            if(d.pages > 1){
                for(var i=1; i<=d.pages; i++){
                    pag += '<button class="'+(i==d.page?'active':'')+'" onclick="loadPage(null,'+i+')">'+i+'</button>';
                }
            }
            document.getElementById('pagination').innerHTML = pag;
        });
}

function openRecognize(id, thumb){
    currentDetId = id;
    document.getElementById('modalImg').src = 'data:image/jpeg;base64,'+thumb;
    document.getElementById('modalName').value = '';
    document.getElementById('zoomModal').classList.add('active');
}

function closeModal(){
    document.getElementById('zoomModal').classList.remove('active');
    currentDetId = null;
}

function confirmRecognition(){
    var name = document.getElementById('modalName').value.trim();
    if(!name) return alert('Digite um nome!');
    fetch('/api/recognize', {method:'POST', body:JSON.stringify({id:currentDetId, name:name})})
        .then(r => r.json())
        .then(d => { alert(d.message); closeModal(); loadPage(); });
}

function undoRecognition(id){
    if(!confirm('Desfazer este reconhecimento?')) return;
    fetch('/api/detections/undo', {method:'POST', body:JSON.stringify({id:id})})
        .then(r => r.json())
        .then(d => { alert(d.message); loadPage(); });
}

function removeDet(id){
    if(!confirm('Remover esta deteccao?')) return;
    fetch('/api/detections/delete', {method:'POST', body:JSON.stringify({id:id})})
        .then(r => r.json())
        .then(d => { loadPage(); });
}

loadPage('all', 1);
</script>
</body></html>'''
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.end_headers()
        self.wfile.write(html.encode())

_detection_id_counter = [0]  # contador global para IDs unicos

def rerun_recognition():
    """Revisita todas as deteccoes e tenta reconhecer contra rostos cadastrados"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Carregar todos os rostos cadastrados
    c.execute("SELECT name, embedding FROM faces")
    faces = [(r[0], pickle.loads(r[1])) for r in c.fetchall()]
    
    if not faces:
        conn.close()
        return {"success": True, "message": "Nenhum rosto cadastrado para comparar", "matched": 0, "total": 0}
    
    # Carregar deteccoes desconhecidas
    c.execute("SELECT id, embedding FROM detections WHERE best_match='Desconhecido' OR best_sim < ?", (SIMILARITY_THRESHOLD,))
    detections = [(r[0], pickle.loads(r[1])) for r in c.fetchall()]
    
    matched = 0
    for det_id, det_emb in detections:
        best_name = "Desconhecido"
        best_sim = 0.0
        for name, face_emb in faces:
            sim = 1 - cosine(det_emb, face_emb)
            if sim > best_sim and sim >= SIMILARITY_THRESHOLD:
                best_sim = sim
                best_name = name
        if best_name != "Desconhecido":
            c.execute("UPDATE detections SET best_match=?, best_sim=? WHERE id=?",
                      (best_name, best_sim, det_id))
            matched += 1
    
    conn.commit()
    conn.close()
    
    # Atualizar log em memoria
    with lock:
        for entry in detection_log:
            if entry['best_match'] == 'Desconhecido':
                for name, face_emb in faces:
                    det_emb_bytes = bytes.fromhex(entry.get('_embedding', ''))
                    if det_emb_bytes:
                        det_emb = pickle.loads(det_emb_bytes)
                        sim = 1 - cosine(det_emb, face_emb)
                        if sim >= SIMILARITY_THRESHOLD:
                            entry['best_match'] = name
                            entry['sim'] = int(sim * 100)
                            break
    
    return {"success": True, "message": f"{matched} deteccoes identificadas!", "matched": matched, "total": len(detections)}

def save_detection(face_img, embedding, best_name, best_sim):
    """Salva deteccao no SQLite e log em memoria"""
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    # Thumbnail 64x64
    thumb = cv2.resize(face_img, (64, 64))
    _, thumb_jpg = cv2.imencode('.jpg', thumb, [cv2.IMWRITE_JPEG_QUALITY, 50])
    thumb_b64 = base64.b64encode(thumb_jpg).decode()
    
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO detections (timestamp, embedding, thumbnail, best_match, best_sim) VALUES (?,?,?,?,?)",
              (ts, pickle.dumps(embedding), thumb_jpg.tobytes(), best_name, best_sim))
    detection_id = c.lastrowid
    conn.commit()
    conn.close()
    
    _detection_id_counter[0] += 1
    entry = {
        "id": detection_id or _detection_id_counter[0],
        "time": time.strftime("%H:%M:%S"),
        "best_match": best_name,
        "sim": int(best_sim * 100),
        "thumb": thumb_b64,
        "_embedding": pickle.dumps(embedding).hex()  # para reconhecimento via API
    }
    detection_log.append(entry)
    if len(detection_log) > MAX_LOG_ENTRIES:
        detection_log.pop(0)



def start_web_server():
    server = HTTPServer(('0.0.0.0', WEB_PORT), FaceHandler)
    print(f"\n🌐 Interface web: http://{get_ip()}:{WEB_PORT}")
    server.serve_forever()

def get_ip():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    except:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip

# ==================== LOOP PRINCIPAL ====================
def main():
    # Carregar config
    cfg = ConfigManager()
    cfg.load()
    print(f"[Config] Sistema: {cfg.get('system','name')}")
    # Aplicar config ao face_recognition global
    global USE_EXTERNAL_STREAM, EXTERNAL_STREAM_URL, SKIP_LOCAL_DETECTION
    global SIMILARITY_THRESHOLD, DETECTION_INTERVAL, MAX_LOG_ENTRIES
    global LOG_COOLDOWN, DETECTION_COOLDOWN
    USE_EXTERNAL_STREAM = cfg.get('stream', 'mode') == 'external'
    EXTERNAL_STREAM_URL = cfg.get('stream', 'external_url', default='http://192.168.0.38:8080/stream')
    SKIP_LOCAL_DETECTION = cfg.get('stream', 'skip_detection', default=False)
    SIMILARITY_THRESHOLD = cfg.get('detection', 'similarity_threshold', default=0.65)
    DETECTION_INTERVAL = cfg.get('detection', 'interval', default=4)
    MAX_LOG_ENTRIES = cfg.get('detection', 'max_log_entries', default=100)
    LOG_COOLDOWN = cfg.get('detection', 'log_cooldown', default=5)
    DETECTION_COOLDOWN = cfg.get('detection', 'cooldown_seconds', default=3)

    global latest_frame, latest_faces, recognition_log, detection_log, last_seen, last_detected
    
    init_detections_db()
    
    web_thread = threading.Thread(target=start_web_server, daemon=False)
    web_thread.start()
    
    print("\n📷 Inicializando camera USB...")
    cap = None
    cap = None
    cap_is_rtsp = False
    
    if USE_EXTERNAL_STREAM:
        url = EXTERNAL_STREAM_URL
        if url.startswith('rtsp://') or url.startswith('rtmp://'):
            print(f"[i] Conectando RTSP: {url}")
            cap = cv2.VideoCapture(url)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if cap.isOpened():
                cap_is_rtsp = True
                print(f"[i] RTSP conectado!")
            else:
                print(f"[i] RTSP falhou, tentando como MJPEG...")
        else:
            print(f"[i] Usando stream MJPEG: {url}")
    else:
        for attempt in range(10):
            cap = cv2.VideoCapture(CAMERA_INDEX)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            if cap.isOpened():
                break
            cap = cv2.VideoCapture(1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
            if cap.isOpened():
                break
            print(f"  Tentativa {attempt+1}/10...")
            time.sleep(2)
        
        if not cap or not cap.isOpened():
            print("⚠️ Camera indisponivel.")
    
    fps_counter, fps_time, fps_display = 0, time.time(), 0.0
    frame_count = 0
    
    while True:
        if cap_is_rtsp:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue
        elif USE_EXTERNAL_STREAM:
            frame = get_stream_frame(EXTERNAL_STREAM_URL)
            if frame is None:
                time.sleep(0.5)
                continue
        else:
            if cap is None:
                time.sleep(1)
                continue
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue
            frame = cv2.flip(frame, 1)
        frame_count += 1
        
        # FPS
        fps_counter += 1
        if time.time() - fps_time >= 1.0:
            fps_display = fps_counter / (time.time() - fps_time)
            fps_counter, fps_time = 0, time.time()
        
        # Deteccao apenas a cada DETECTION_INTERVAL frames (1/4 da frequencia)
        if frame_count % DETECTION_INTERVAL == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=MIN_FACE_SIZE)
        else:
            faces = []  # frames pulados: sem deteccao, so video
        
        face_results = []
        for (x, y, w, h) in faces:
            # Adicionar margem de 20% para melhor alinhamento
            margin_w = int(w * FACE_MARGIN)
            margin_h = int(h * FACE_MARGIN)
            x1 = max(0, x - margin_w)
            y1 = max(0, y - margin_h)
            x2 = min(frame.shape[1], x + w + margin_w)
            y2 = min(frame.shape[0], y + h + margin_h)
            face_img = frame[y1:y2, x1:x2]
            emb = get_embedding(face_img)
            name, sim = compare_with_db(emb)
            color = (0, 255, 0) if name != "Desconhecido" else (0, 165, 255)
            label = f"{name} ({sim:.0%})"
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x, y-lh-10), (x+lw+10, y), color, -1)
            cv2.putText(frame, label, (x+5, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            face_results.append({"name": name, "sim": sim})
            
            # Log de detecao (toda face, inclusive desconhecidos)
            face_hash = f"{x//10}_{y//10}_{w//10}_{h//10}"  # aprox posicao
            now_ts = time.time()
            if face_hash not in last_detected or (now_ts - last_detected[face_hash]) > DETECTION_COOLDOWN:
                last_detected[face_hash] = now_ts
                save_detection(face_img, emb, name, sim)
            
            # Log de reconhecimento (evita repetir mesma pessoa)
            now_ts = time.time()
            if name != "Desconhecido" and sim >= SIMILARITY_THRESHOLD:
                if name not in last_seen or (now_ts - last_seen[name]) > LOG_COOLDOWN:
                    last_seen[name] = now_ts
                    entry = {
                        "name": name,
                        "sim": int(sim * 100),
                        "time": time.strftime("%H:%M:%S")
                    }
                    recognition_log.append(entry)
                    if len(recognition_log) > MAX_LOG_ENTRIES:
                        recognition_log.pop(0)
        
        # Info bar
        h_frame, w_frame = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w_frame, 35), (30, 30, 30), -1)
        cv2.putText(frame, f"FPS: {fps_display:.1f} | Rostos: {len(faces)} | Web: :{WEB_PORT}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Atualizar frame global
        with lock:
            latest_frame = frame.copy()
            latest_faces = face_results
        
        time.sleep(0.01)  # Pequena pausa
    
    cap.release()
    detector.release()
    recognizer.release()
    print("Sistema encerrado.")

if __name__ == '__main__':
    main()
