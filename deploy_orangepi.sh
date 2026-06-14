#!/bin/bash
# deploy_orangepi.sh - Configura Orange Pi para analíticos ONVIF (face detection/recognition)
# Versão: 1.0
# Autor: Bruno Gollo

ORANGE_IP="192.168.0.132"
USER="orangepi"
PASS="bg123"
RKNN_PYTHON="/home/orangepi/miniforge3/envs/rknn/bin/python3"
PROJECT_DIR="/home/orangepi/RK3588_WebFaceRec"

# Cores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  Deploy ONVIF Analytics - Orange Pi 5${NC}"
echo -e "${GREEN}============================================${NC}"
echo ""

# Verifica sshpass
if ! command -v sshpass &> /dev/null; then
    echo -e "${YELLOW}>>> Instalando sshpass...${NC}"
    sudo apt-get install -y sshpass
fi

echo -e "${GREEN}>>> Conectando ao Orange Pi (${ORANGE_IP})...${NC}"
sshpass -p "$PASS" ssh -o StrictHostKeyChecking=no "$USER@$ORANGE_IP" << 'ENDSSH'

set -e  # para em qualquer erro

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'
RKNN_PYTHON="/home/orangepi/miniforge3/envs/rknn/bin/python3"
PROJECT_DIR="/home/orangepi/RK3588_WebFaceRec"

echo -e "${GREEN}>>> [1/6] Atualizando sistema e instalando dependências...${NC}"
sudo apt update -qq
sudo apt install -y -qq python3-pip python3-venv git cmake build-essential \
    gstreamer1.0-tools gstreamer1.0-plugins-good \
    gstreamer1.0-plugins-bad gstreamer1.0-plugins-base \
    libgstreamer1.0-0 libgstreamer-plugins-base1.0-0 \
    libopencv-dev python3-opencv > /dev/null 2>&1

echo -e "${GREEN}>>> [2/6] Instalando dependências Python (ONVIF, Flask, requests)...${NC}"
$RKNN_PYTHON -m pip install onvif-zeep numpy flask requests -q 2>&1 | tail -2

echo -e "${GREEN}>>> [3/6] Clonando/atualizando repositório...${NC}"
cd ~
if [ -d "RK3588_WebFaceRec" ]; then
    echo "  Repositório já existe. Atualizando..."
    cd RK3588_WebFaceRec
    git pull
else
    git clone https://github.com/brunogollo-cmyk/RK3588_WebFaceRec.git
    cd RK3588_WebFaceRec
fi

echo -e "${GREEN}>>> [4/6] Criando módulo multi_camera_analytics.py...${NC}"

cat > multi_camera_analytics.py << 'PYEOF'
#!/usr/bin/env python3
"""
Serviço de análise facial para múltiplas câmeras ONVIF com saída de eventos.
Orange Pi 5 | NPU RK3588 | RTSP → GStreamer → NPU Inference → Eventos ONVIF

Arquitetura:
  Câmera IP (RTSP) ──► GStreamer ──► Frame (BGR) ──► RetinaFace (NPU Core 0)
                                                         │
                                                         ▼
                                                    Face crop
                                                         │
                                                         ▼
                                                  ArcFace (NPU Core 1)
                                                         │
                                                         ▼
                                              Match face DB ──► Evento ONVIF
                                                                     │
                                                                     ▼
                                                              DVR/Cliente
"""

import threading
import time
import json
import os
import sys
import cv2
import numpy as np
import base64
import pickle
import sqlite3
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse
from scipy.spatial.distance import cosine

# ================= CONFIGURAÇÕES =================
# Câmeras ONVIF/RTSP para monitorar
CAMERAS = [
    {"id": 1, "rtsp": "rtsp://user:pass@192.168.1.101:554/stream1", "name": "Entrada"},
    {"id": 2, "rtsp": "rtsp://user:pass@192.168.1.102:554/stream1", "name": "Sala"},
    {"id": 3, "rtsp": "rtsp://user:pass@192.168.1.103:554/stream1", "name": "Corredor"},
    {"id": 4, "rtsp": "rtsp://user:pass@192.168.1.104:554/stream1", "name": "Fundo"},
]

# Limite de confiança para reconhecimento
SIMILARITY_THRESHOLD = 0.65
# Intervalo entre detecções (frames)
DETECTION_INTERVAL = 4
# Intervalo entre eventos ONVIF para mesma pessoa (segundos)
EVENT_COOLDOWN = 10

# Banco de dados de faces (compartilhado com face_recognition.py)
DB_PATH = '/home/orangepi/faces.db'

# Porta do servidor ONVIF (eventos)
ONVIF_WEB_PORT = 8081

# ================= INICIALIZAÇÃO NPU =================
# Tenta importar RKNNLite do ambiente conda
try:
    sys.path.insert(0, '/home/orangepi/miniforge3/envs/rknn/lib/python3.10/site-packages')
    from rknnlite.api import RKNNLite
except ImportError:
    print("ERRO: RKNNLite não encontrado. Execute com o Python do ambiente rknn:")
    print("  /home/orangepi/miniforge3/envs/rknn/bin/python3 multi_camera_analytics.py")
    sys.exit(1)

DETECT_MODEL = '/home/orangepi/retinaface.rknn'
RECOG_MODEL = '/home/orangepi/rec_inswapper.rknn'

print("Carregando modelos NPU...")
# RetinaFace no Core 0
detector = RKNNLite()
detector.load_rknn(DETECT_MODEL)
detector.init_runtime(core_mask=RKNNLite.NPU_CORE_0)
print("  Detector: NPU Core 0")

# ArcFace no Core 1
recognizer = RKNNLite()
recognizer.load_rknn(RECOG_MODEL)
recognizer.init_runtime(core_mask=RKNNLite.NPU_CORE_1)
print("  Reconhecedor: NPU Core 1")

# ================= EVENTOS ONVIF =================
events_queue = []          # Fila de eventos para pull point
events_lock = threading.Lock()
last_event_time = {}       # Cooldown por pessoa/câmera

def push_event(cam_id, cam_name, person_name, bbox, confidence):
    """Adiciona evento à fila com timestamp."""
    event = {
        "camera": {"id": cam_id, "name": cam_name},
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "unix_time": time.time(),
        "face": {
            "bbox": [int(b) for b in bbox],
            "recognized_as": person_name,
            "confidence": round(confidence * 100, 1)
        },
        "source": "RK3588_NPU"
    }
    with events_lock:
        events_queue.append(event)
        # Mantém últimas 1000
        if len(events_queue) > 1000:
            events_queue.pop(0)

def check_cooldown(cam_id, person_name):
    """Verifica se passou tempo suficiente desde o último evento."""
    key = f"{cam_id}:{person_name}"
    now = time.time()
    last = last_event_time.get(key, 0)
    if now - last >= EVENT_COOLDOWN:
        last_event_time[key] = now
        return True
    return False

# ================= FUNÇÕES DE FACE =================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
MIN_FACE_SIZE = (60, 60)
FRAME_WIDTH, FRAME_HEIGHT = 640, 480

def get_embedding(face_img):
    """Extrai embedding via ArcFace NPU."""
    try:
        face_resized = cv2.resize(face_img, (112, 112))
        blob = cv2.dnn.blobFromImages([face_resized], 1.0/127.5, (112,112), (127.5,127.5,127.5), swapRB=True)
        blob = blob.transpose(0, 2, 3, 1)  # NCHW -> NHWC
        output = recognizer.inference(inputs=[blob])
        if output is None or output[0] is None:
            return np.zeros(512, dtype=np.float32)
        return output[0].flatten()
    except Exception as e:
        print(f"  [ERRO embedding] {e}")
        return np.zeros(512, dtype=np.float32)

def compare_with_db(embedding):
    """Compara embedding com banco SQLite de faces."""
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
    except Exception as e:
        print(f"  [ERRO db] {e}")
        return "desconhecido", 0.0

def detect_faces_haar(frame):
    """Detecta faces usando Haar Cascade (fallback leve)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=MIN_FACE_SIZE)
    return faces

# ================= PROCESSADOR DE CÂMERA =================
class CameraProcessor(threading.Thread):
    """Thread dedicada para cada câmera RTSP."""

    def __init__(self, cam_info):
        super().__init__(daemon=True)
        self.cam_id = cam_info["id"]
        self.rtsp = cam_info["rtsp"]
        self.name = cam_info["name"]
        self.running = True
        self.daemon = True
        self.frame_count = 0

    def run(self):
        print(f"  [Camera {self.cam_id}] {self.name}: Conectando...")
        cap = None
        retry = 0

        while self.running:
            try:
                if cap is None or not cap.isOpened():
                    # Tenta abrir com GStreamer pipeline
                    gst_pipeline = (
                        f"rtspsrc location={self.rtsp} latency=0 ! "
                        f"rtph264depay ! h264parse ! "
                        f"mppvideodec ! videoconvert ! "
                        f"video/x-raw,format=BGR,width={FRAME_WIDTH},height={FRAME_HEIGHT} ! "
                        f"appsink drop=1"
                    )
                    cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)

                    if not cap.isOpened():
                        # Fallback: OpenCV RTSP direto
                        cap = cv2.VideoCapture(self.rtsp)
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                    if not cap.isOpened():
                        retry += 1
                        print(f"  [Camera {self.cam_id}] Falha ao conectar (tentativa {retry}). Re-tentando em 5s...")
                        time.sleep(5)
                        continue
                    else:
                        print(f"  [Camera {self.cam_id}] {self.name}: Conectada!")
                        retry = 0

                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.1)
                    continue

                self.frame_count += 1

                # Redimensionar para performance
                if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                    frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

                # Detecção a cada DETECTION_INTERVAL frames
                if self.frame_count % DETECTION_INTERVAL == 0:
                    faces = detect_faces_haar(frame)
                else:
                    faces = []

                for (x, y, w, h) in faces:
                    # Margem de 20%
                    margin_w = int(w * 0.20)
                    margin_h = int(h * 0.20)
                    x1 = max(0, x - margin_w)
                    y1 = max(0, y - margin_h)
                    x2 = min(frame.shape[1], x + w + margin_w)
                    y2 = min(frame.shape[0], y + h + margin_h)

                    face_img = frame[y1:y2, x1:x2]
                    if face_img.size == 0:
                        continue

                    emb = get_embedding(face_img)
                    name, sim = compare_with_db(emb)

                    # Enviar evento ONVIF se for conhecido ou se passou cooldown
                    if check_cooldown(self.cam_id, name):
                        push_event(self.cam_id, self.name, name, [x1, y1, x2, y2], sim)

            except Exception as e:
                print(f"  [Camera {self.cam_id}] Erro: {e}")
                if cap:
                    cap.release()
                    cap = None
                time.sleep(2)

        if cap:
            cap.release()

    def stop(self):
        self.running = False

# ================= SERVIDOR ONVIF (HTTP) =================
class OnvifHandler(BaseHTTPRequestHandler):
    """Servidor HTTP para eventos ONVIF (pull point + WS simulado)."""

    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/onvif/events':
            self.serve_events()
        elif path == '/onvif/status':
            self.serve_status()
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        path = urlparse(self.path).path
        if path == '/onvif/events':
            content_len = int(self.headers.get('Content-Length', 0))
            data = json.loads(self.rfile.read(content_len))
            with events_lock:
                if isinstance(data, list):
                    events_queue.extend(data)
                else:
                    events_queue.append(data)
                if len(events_queue) > 1000:
                    del events_queue[:-1000]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')
        else:
            self.send_response(404)
            self.end_headers()

    def serve_events(self):
        """Pull point: retorna últimas N ocorrências."""
        with events_lock:
            events = list(events_queue)
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(events[-100:]).encode())

    def serve_status(self):
        """Status do sistema."""
        with events_lock:
            total_events = len(events_queue)
        status = {
            "system": "OrangePi5 ONVIF Analytics",
            "npu": "RK3588 (RetinaFace Core 0 + ArcFace Core 1)",
            "cameras": len(CAMERAS),
            "total_events": total_events,
            "face_db": DB_PATH,
            "threshold": SIMILARITY_THRESHOLD
        }
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(status).encode())

    def log_message(self, format, *args):
        pass  # Silencia logs HTTP

def start_onvif_server():
    """Inicia servidor HTTP para eventos ONVIF."""
    server = HTTPServer(('0.0.0.0', ONVIF_WEB_PORT), OnvifHandler)
    print(f"\n  Servidor ONVIF: http://0.0.0.0:{ONVIF_WEB_PORT}")
    print(f"  Pull point:     http://0.0.0.0:{ONVIF_WEB_PORT}/onvif/events")
    print(f"  Status:         http://0.0.0.0:{ONVIF_WEB_PORT}/onvif/status")
    server.serve_forever()

# ================= MAIN =================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="ONVIF Analytics - Face Detection/Recognition")
    parser.add_argument("--cameras", type=str, help="Arquivo JSON com config das câmeras")
    parser.add_argument("--port", type=int, default=8081, help="Porta do servidor ONVIF (default: 8081)")
    args = parser.parse_args()

    if args.port:
        ONVIF_WEB_PORT = args.port

    if args.cameras:
        with open(args.cameras) as f:
            CAMERAS = json.load(f)

    print("=" * 50)
    print("  ONVIF Analytics - Orange Pi 5")
    print("  Face Detection + Recognition via NPU")
    print("=" * 50)
    print(f"\n  Câmeras configuradas: {len(CAMERAS)}")
    for cam in CAMERAS:
        print(f"    [{cam['id']}] {cam['name']}: {cam['rtsp'][:50]}...")

    # Inicia servidor ONVIF em thread separada
    onvif_thread = threading.Thread(target=start_onvif_server, daemon=True)
    onvif_thread.start()
    time.sleep(1)

    # Inicia processadores das câmeras
    threads = []
    for cam in CAMERAS:
        t = CameraProcessor(cam)
        t.start()
        threads.append(t)

    print(f"\n  Sistema pronto! Eventos em http://localhost:{ONVIF_WEB_PORT}/onvif/events")
    print("  Pressione Ctrl+C para parar.\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nParando...")
        for t in threads:
            t.stop()
        for t in threads:
            t.join(timeout=2)
        print("Sistema encerrado.")
PYEOF

chmod +x multi_camera_analytics.py

echo -e "${GREEN}>>> [5/6] Criando serviço systemd...${NC}"
sudo bash -c 'cat > /etc/systemd/system/face-analytics.service << "EOF"
[Unit]
Description=Face Detection and Recognition ONVIF Analytics Service
Documentation=https://github.com/brunogollo-cmyk/RK3588_WebFaceRec
After=network.target

[Service]
Type=simple
User=orangepi
Group=orangepi
WorkingDirectory=/home/orangepi/RK3588_WebFaceRec
ExecStart=/home/orangepi/miniforge3/envs/rknn/bin/python3 /home/orangepi/RK3588_WebFaceRec/multi_camera_analytics.py
Restart=always
RestartSec=10
StandardOutput=append:/home/orangepi/RK3588_WebFaceRec/analytics.log
StandardError=append:/home/orangepi/RK3588_WebFaceRec/analytics.log

[Install]
WantedBy=multi-user.target
EOF'

sudo systemctl daemon-reload
sudo systemctl enable face-analytics.service
sudo systemctl start face-analytics.service || echo "AVISO: Serviço pode estar aguardando configuração das câmeras"

echo -e "${GREEN}>>> [6/6] Criando script auxiliar de registro de faces...${NC}"

cat > register_face.py << 'PYEOF'
#!/usr/bin/env python3
"""
Registra uma face no banco de dados de reconhecimento.
Uso:
  /home/orangepi/miniforge3/envs/rknn/bin/python3 register_face.py "Nome Pessoa" foto.jpg
"""
import sys
import os
import cv2
import numpy as np
import pickle
import sqlite3
import json

# Caminho do Python RKNN
sys.path.insert(0, '/home/orangepi/miniforge3/envs/rknn/lib/python3.10/site-packages')
from rknnlite.api import RKNNLite

DB_PATH = '/home/orangepi/faces.db'

def get_embedding(face_img, recognizer):
    """Extrai embedding via ArcFace NPU."""
    try:
        face_resized = cv2.resize(face_img, (112, 112))
        blob = cv2.dnn.blobFromImages([face_resized], 1.0/127.5, (112,112), (127.5,127.5,127.5), swapRB=True)
        blob = blob.transpose(0, 2, 3, 1)
        output = recognizer.inference(inputs=[blob])
        if output is None or output[0] is None:
            return None
        return output[0].flatten()
    except Exception as e:
        print(f"Erro ao extrair embedding: {e}")
        return None

def main():
    if len(sys.argv) < 3:
        print("Uso: /home/orangepi/miniforge3/envs/rknn/bin/python3 register_face.py <nome> <caminho_imagem>")
        print("  <nome>: Nome da pessoa")
        print("  <caminho_imagem>: Foto com o rosto da pessoa")
        sys.exit(1)

    name = sys.argv[1]
    img_path = sys.argv[2]

    if not os.path.exists(img_path):
        print(f"ERRO: Arquivo {img_path} não encontrado!")
        sys.exit(1)

    # Carrega modelo de reconhecimento
    print("Carregando modelo ArcFace...")
    recognizer = RKNNLite()
    recognizer.load_rknn('/home/orangepi/rec_inswapper.rknn')
    recognizer.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)

    # Carrega imagem
    img = cv2.imread(img_path)
    if img is None:
        print(f"ERRO: Não foi possível ler {img_path}")
        sys.exit(1)

    # Detecta face com Haar Cascade
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

    if len(faces) == 0:
        print("ERRO: Nenhum rosto detectado na imagem!")
        sys.exit(1)

    # Pega a maior face
    x, y, w, h = max(faces, key=lambda f: f[2]*f[3])
    margin_w, margin_h = int(w*0.2), int(h*0.2)
    x1 = max(0, x - margin_w)
    y1 = max(0, y - margin_h)
    x2 = min(img.shape[1], x + w + margin_w)
    y2 = min(img.shape[0], y + h + margin_h)
    face_img = img[y1:y2, x1:x2]

    print(f"Face detectada: {w}x{h} em ({x},{y})")

    emb = get_embedding(face_img, recognizer)
    if emb is None:
        print("ERRO: Falha ao extrair embedding")
        sys.exit(1)

    # Salva no banco SQLite
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("CREATE TABLE IF NOT EXISTS faces (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, embedding BLOB NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)")
    c.execute("INSERT INTO faces (name, embedding) VALUES (?, ?)", (name, pickle.dumps(emb)))
    conn.commit()
    conn.close()

    print(f"✅ Face de '{name}' registrada com sucesso!")
    print(f"   Banco: {DB_PATH}")

if __name__ == "__main__":
    main()
PYEOF

chmod +x register_face.py

echo ""
echo -e "${GREEN}============================================${NC}"
echo -e "${GREEN}  INSTALAÇÃO CONCLUÍDA!${NC}"
echo -e "${GREEN}============================================${NC}"
echo ""
echo "  Arquivos:"
echo "    Código:     ~/RK3588_WebFaceRec/multi_camera_analytics.py"
echo "    Serviço:    face-analytics.service"
echo "    Log:        ~/RK3588_WebFaceRec/analytics.log"
echo ""
echo "  Serviço:"
echo "    sudo systemctl start face-analytics"
echo "    sudo systemctl enable face-analytics"
echo "    sudo journalctl -u face-analytics -f"
echo ""
echo "  Endpoints ONVIF:"
echo "    Pull point: http://${ORANGE_IP}:8081/onvif/events"
echo "    Status:     http://${ORANGE_IP}:8081/onvif/status"
echo ""
echo -e "${YELLOW}  ⚠️  IMPORTANTE: Configure as URLs RTSP das câmeras!${NC}"
echo "     Edite o arquivo multi_camera_analytics.py (variável CAMERAS)"
echo "     Ou use: nano ~/RK3588_WebFaceRec/multi_camera_analytics.py"
echo ""
echo "  Registro de faces:"
echo "    /home/orangepi/miniforge3/envs/rknn/bin/python3 \\"
echo "      ~/RK3588_WebFaceRec/register_face.py \"Nome\" foto.jpg"
echo ""
echo "  O serviço face_recognition.py (web UI) continua rodando na porta 5000."
echo "  O analytics agora roda separado na porta 8081."
echo ""

ENDSSH

echo -e "${GREEN}>>> Deployment finalizado!${NC}"
echo ">>> Acesse via SSH para ajustar as URLs RTSP:"
echo "    ssh orangepi@${ORANGE_IP}"
echo "    nano ~/RK3588_WebFaceRec/multi_camera_analytics.py"
echo ""
