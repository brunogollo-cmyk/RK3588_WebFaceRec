#!/bin/bash
# ==============================================================
# Pipeline de Reconhecimento Facial - Orange Pi 5 + Câmera USB
# Sistema: Armbian 26.5.1, kernel 6.1.115-vendor-rk35xx
# ==============================================================
set -e

echo "========================================="
echo " 🧠 Reconhecimento Facial - Orange Pi 5"
echo "========================================="

# ==========================================
# 1. Instalar dependências
# ==========================================
echo ">>> [1/6] Instalando dependências..."
echo "bg123" | sudo -S apt update -qq 2>/dev/null
echo "bg123" | sudo -S apt install -y python3-pip python3-opencv python3-numpy sqlite3 v4l-utils 2>&1 | tail -5

echo ">>> Verificando câmeras..."
v4l2-ctl --list-devices 2>/dev/null || echo "AVISO: Nenhuma câmera USB detectada"

# ==========================================
# 2. Instalar RKNN Toolkit2 Lite (runtime NPU)
# ==========================================
echo ">>> [2/6] Instalando RKNN Toolkit2 Lite..."
cd /tmp
wget -q "https://github.com/airockchip/rknn-toolkit2/raw/master/rknn_toolkit_lite2/packages/rknn_toolkit_lite2-1.4.0-cp310-cp310-linux_aarch64.whl" -O rknn_lite.whl 2>&1 || {
    echo "ERRO: Não foi possível baixar o RKNN Toolkit2 Lite"
    echo "Tente baixar manualmente de: https://github.com/airockchip/rknn-toolkit2/releases"
}
pip3 install --break-system-packages rknn_lite.whl 2>&1 | tail -3 || {
    echo "AVISO: Falha ao instalar RKNN Lite. Tentando sem --break-system-packages..."
    pip3 install rknn_lite.whl 2>&1 | tail -3
}

# ==========================================
# 3. Instalar scipy (necessário para cosine distance)
# ==========================================
echo ">>> Instalando scipy..."
pip3 install --break-system-packages scipy 2>&1 | tail -3 || pip3 install scipy 2>&1 | tail -3

# ==========================================
# 4. Criar banco de dados SQLite
# ==========================================
echo ">>> [3/6] Criando banco de dados..."
sqlite3 /home/orangepi/faces.db "CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    embedding BLOB NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);"
echo "OK: /home/orangepi/faces.db"

# ==========================================
# 5. Verificar/criar links para os modelos
# ==========================================
echo ">>> Verificando modelos RKNN..."
if [ ! -f /home/orangepi/retinaface.rknn ]; then
    if [ -f /home/orangepi/models/RetinaFace.rknn ]; then
        ln -sf /home/orangepi/models/RetinaFace.rknn /home/orangepi/retinaface.rknn
        echo "  Link criado: retinaface.rknn -> models/RetinaFace.rknn"
    else
        echo "  ERRO: RetinaFace.rknn não encontrado!"
    fi
fi
if [ ! -f /home/orangepi/arcface_mobilefacenet.rknn ]; then
    if [ -f /home/orangepi/models/arcface_mobilefacenet.rknn ]; then
        ln -sf /home/orangepi/models/arcface_mobilefacenet.rknn /home/orangepi/arcface_mobilefacenet.rknn
        echo "  Link criado: arcface_mobilefacenet.rknn -> models/arcface_mobilefacenet.rknn"
    else
        echo "  ERRO: arcface_mobilefacenet.rknn não encontrado!"
    fi
fi
echo "Modelos:"
ls -lh /home/orangepi/*.rknn 2>/dev/null

# ==========================================
# 6. Criar script Python principal
# ==========================================
echo ">>> [4/6] Criando script face_recognition.py..."

cat > /home/orangepi/face_recognition.py << 'PYEOF'
#!/usr/bin/env python3
"""
Sistema de Reconhecimento Facial - Orange Pi 5
Câmera USB + NPU RK3588 | Armbian 26.5.1
"""

import cv2
import numpy as np
import sqlite3
import pickle
import time
import os
from rknnlite.api import RKNNLite
from scipy.spatial.distance import cosine

# ==================== CONFIGURACOES ====================
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS_CAMERA = 30

DETECT_MODEL = '/home/orangepi/retinaface.rknn'
RECOG_MODEL = '/home/orangepi/arcface_mobilefacenet.rknn'
DB_PATH = '/home/orangepi/faces.db'

SIMILARITY_THRESHOLD = 0.55
MIN_FACE_SIZE = (60, 60)

# ==================== CORES ====================
GREEN = (0, 255, 0)
ORANGE = (0, 165, 255)
WHITE = (255, 255, 255)

# ==================== INICIALIZACAO NPU ====================
print("Carregando modelos NPU...")
detector = RKNNLite()
detector.load_rknn(DETECT_MODEL)
detector.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
print("OK: Detector carregado!")

recognizer = RKNNLite()
recognizer.load_rknn(RECOG_MODEL)
recognizer.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
print("OK: Reconhecedor carregado!")

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# ==================== FUNCOES ====================
def get_embedding(face_img):
    face_resized = cv2.resize(face_img, (112, 112))
    face_rgb = cv2.cvtColor(face_resized, cv2.COLOR_BGR2RGB)
    face_blob = face_rgb.astype(np.float32) / 127.5 - 1.0
    face_blob = np.transpose(face_blob, (2, 0, 1))
    face_blob = np.expand_dims(face_blob, axis=0)
    output = recognizer.inference(inputs=[face_blob])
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

def register_new_face(name, embedding):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO faces (name, embedding) VALUES (?, ?)",
              (name, pickle.dumps(embedding)))
    conn.commit()
    conn.close()
    print(f"OK: {name} cadastrado!")

def list_registered_faces():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT id, name, created_at FROM faces")
    faces = c.fetchall()
    conn.close()
    return faces

def delete_face(face_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM faces WHERE id = ?", (face_id,))
    conn.commit()
    conn.close()

def draw_interface(frame, faces_detected, fps):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 40), (30, 30, 30), -1)
    cv2.putText(frame, f"FPS: {fps:.1f} | Rostos: {faces_detected}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
    cv2.rectangle(frame, (0, h-30), (w, h), (30, 30, 30), -1)
    cv2.putText(frame, "Q=Sair | R=Cadastrar | L=Listar | D=Deletar",
                (10, h-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, WHITE, 1)
    return frame

# ==================== LOOP PRINCIPAL ====================
def main():
    print("\nInicializando camera USB...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS_CAMERA)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    
    if not cap.isOpened():
        print("Camera indice 0 nao abriu, tentando indice 1...")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("ERRO: Nenhuma camera encontrada!")
            return
    
    w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"Camera: {w}x{h}")
    print("Comandos: Q=Sair | R=Cadastrar | L=Listar | D=Deletar\n")
    
    fps_counter, fps_time, fps_display = 0, time.time(), 0.0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        
        # FPS
        fps_counter += 1
        if time.time() - fps_time >= 1.0:
            fps_display = fps_counter / (time.time() - fps_time)
            fps_counter, fps_time = 0, time.time()
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=MIN_FACE_SIZE)
        
        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            emb = get_embedding(face_img)
            name, sim = compare_with_db(emb)
            color = GREEN if name != "Desconhecido" else ORANGE
            label = f"{name} ({sim:.0%})"
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x, y-lh-10), (x+lw+10, y), color, -1)
            cv2.putText(frame, label, (x+5, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, WHITE, 2)
        
        frame = draw_interface(frame, len(faces), fps_display)
        cv2.imshow('Reconhecimento Facial - Orange Pi 5', frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            nome = input("Nome para cadastro: ").strip()
            if not nome:
                continue
            print("Capturando em 3 segundos...")
            time.sleep(3)
            ret, frame = cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=MIN_FACE_SIZE)
                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda f: f[2]*f[3])
                    emb = get_embedding(frame[y:y+h, x:x+w])
                    register_new_face(nome, emb)
                else:
                    print("ERRO: Nenhum rosto detectado.")
        elif key == ord('l'):
            print("\nRostos cadastrados:")
            for face_id, name, created in list_registered_faces():
                print(f"  ID:{face_id} | {name} | {created}")
        elif key == ord('d'):
            print("\nDeletar rosto:")
            for face_id, name, _ in list_registered_faces():
                print(f"  ID:{face_id} | {name}")
            try:
                fid = int(input("ID a deletar: "))
                delete_face(fid)
                print(f"OK: ID {fid} removido.")
            except ValueError:
                print("ID invalido.")
    
    cap.release()
    cv2.destroyAllWindows()
    detector.release()
    recognizer.release()
    print("Sistema encerrado.")

if __name__ == '__main__':
    main()
PYEOF

chmod +x /home/orangepi/face_recognition.py
echo "OK: Script criado!"

# ==========================================
# 7. Criar serviço systemd
# ==========================================
echo ">>> [5/6] Criando serviço systemd..."

echo "bg123" | sudo -S tee /etc/systemd/system/face-recognition.service > /dev/null << 'EOF'
[Unit]
Description=Face Recognition Service (Orange Pi 5)
After=network.target display-manager.service
Wants=display-manager.service

[Service]
Type=simple
User=orangepi
WorkingDirectory=/home/orangepi
Environment=DISPLAY=:0
Environment=XAUTHORITY=/home/orangepi/.Xauthority
ExecStart=/usr/bin/python3 /home/orangepi/face_recognition.py
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

echo "bg123" | sudo -S systemctl daemon-reload
echo "bg123" | sudo -S systemctl enable face-recognition.service 2>/dev/null || echo "AVISO: Não foi possível habilitar o serviço"

# ==========================================
# 8. Final
# ==========================================
echo ""
echo "========================================="
echo " INSTALACAO CONCLUIDA!"
echo "========================================="
echo ""
echo " Arquivos:"
echo "   Script:  /home/orangepi/face_recognition.py"
echo "   Banco:   /home/orangepi/faces.db"
echo ""
echo " Para executar (com display):"
echo "   export DISPLAY=:0"
echo "   python3 /home/orangepi/face_recognition.py"
echo ""
echo " Servico:"
echo "   sudo systemctl start face-recognition"
echo ""
echo " Logs:"
echo "   sudo journalctl -u face-recognition -f"
echo "========================================="
