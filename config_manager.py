#!/usr/bin/env python3
"""
Módulo de Configuração do Sistema de Visão Computacional - Orange Pi 5
Gerencia: câmeras, streams, analytics ONVIF, parâmetros de detecção
"""
import json
import os
import time

CONFIG_DIR = '/home/orangepi/config'
CONFIG_FILE = os.path.join(CONFIG_DIR, 'system_config.json')
CAMERAS_FILE = os.path.join(CONFIG_DIR, 'cameras.json')

# ================= CONFIGURAÇÃO PADRÃO =================
DEFAULT_CONFIG = {
    "system": {
        "name": "OrangePi5 Smart Vision",
        "hostname": "orangepi5",
        "version": "1.0"
    },
    "stream": {
        "mode": "local",           # local, external, rtsp
        "external_url": "http://192.168.0.38:8080/stream",
        "skip_detection": False,
        "detection_mode": "auto"
    },
    "detection": {
        "method": "haar",          # haar, retinaface
        "interval": 4,
        "min_face_size": 60,
        "similarity_threshold": 0.65,
        "face_margin": 0.20,
        "cooldown_seconds": 3,
        "log_cooldown": 5,
        "max_log_entries": 100
    },
    "camera_local": {
        "index": 0,
        "width": 640,
        "height": 480,
        "fps": 30
    },
    "analytics": {
        "enabled": False,
        "port": 8081,
        "event_cooldown": 10
    },
    "onvif": {
        "ws_discovery": False,
        "announce_interval": 60
    }
}

DEFAULT_CAMERAS = [
    {"id": 1, "rtsp": "rtsp://user:pass@192.168.1.101:554/stream1", "name": "Entrada", "enabled": False},
    {"id": 2, "rtsp": "rtsp://user:pass@192.168.1.102:554/stream1", "name": "Sala", "enabled": False},
    {"id": 3, "rtsp": "rtsp://user:pass@192.168.1.103:554/stream1", "name": "Corredor", "enabled": False},
    {"id": 4, "rtsp": "rtsp://user:pass@192.168.1.104:554/stream1", "name": "Fundo", "enabled": False},
]

# ================= GERENCIADOR DE CONFIG =================
class ConfigManager:
    """Singleton para gerenciar config do sistema."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self):
        """Carrega config do disco ou cria padrão."""
        if self._loaded:
            return True

        if not os.path.exists(CONFIG_DIR):
            os.makedirs(CONFIG_DIR, exist_ok=True)

        # Carrega config do sistema
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, 'r') as f:
                    self.config = json.load(f)
                print(f"[Config] Carregado: {CONFIG_FILE}")
            except:
                self.config = dict(DEFAULT_CONFIG)
                self.save()
        else:
            self.config = dict(DEFAULT_CONFIG)
            self.save()

        # Carrega câmeras
        if os.path.exists(CAMERAS_FILE):
            try:
                with open(CAMERAS_FILE, 'r') as f:
                    self.cameras = json.load(f)
            except:
                self.cameras = list(DEFAULT_CAMERAS)
                self.save_cameras()
        else:
            self.cameras = list(DEFAULT_CAMERAS)
            self.save_cameras()

        self._loaded = True
        return True

    def save(self):
        """Salva config do sistema."""
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(CONFIG_FILE, 'w') as f:
            json.dump(self.config, f, indent=2)

    def save_cameras(self):
        """Salva config das câmeras."""
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(CAMERAS_FILE, 'w') as f:
            json.dump(self.cameras, f, indent=2)

    def get(self, *keys, default=None):
        """Pega valor aninhado: cfg.get('stream','mode')"""
        d = self.config
        for k in keys:
            if isinstance(d, dict):
                d = d.get(k)
            else:
                return default
        return d if d is not None else default

    def set(self, *args):
        """Define valor aninhado: cfg.set('stream','mode','external')"""
        if len(args) < 2:
            return
        value = args[-1]
        keys = args[:-1]
        d = self.config
        for k in keys[:-1]:
            if k not in d or not isinstance(d[k], dict):
                d[k] = {}
            d = d[k]
        d[keys[-1]] = value
        self.save()

    def get_cameras(self):
        return self.cameras

    def update_camera(self, cam_id, data):
        """Atualiza uma câmera específica."""
        for i, cam in enumerate(self.cameras):
            if cam['id'] == cam_id:
                self.cameras[i].update(data)
                self.save_cameras()
                return True
        # Se não encontrou, adiciona
        data['id'] = cam_id
        self.cameras.append(data)
        self.save_cameras()
        return True

    def delete_camera(self, cam_id):
        self.cameras = [c for c in self.cameras if c['id'] != cam_id]
        self.save_cameras()

    def get_all(self):
        """Retorna config completa + câmeras para frontend."""
        return {
            "config": self.config,
            "cameras": self.cameras,
            "status": get_system_status()
        }


# ================= STATUS DO SISTEMA =================
def get_system_status():
    """Retorna status atual do sistema em tempo real."""
    import subprocess
    import pwd

    status = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hostname": os.uname().nodename,
        "uptime": _get_uptime(),
        "cpu_temp": _get_cpu_temp(),
        "memory": _get_memory(),
        "disk": _get_disk(),
        "services": _get_services(),
        "npumodels": _get_npu_models(),
        "face_db": _get_face_db_info(),
        "network": _get_network()
    }
    return status

def _get_uptime():
    try:
        with open('/proc/uptime') as f:
            uptime_sec = float(f.read().split()[0])
        days, rem = divmod(uptime_sec, 86400)
        hours, rem = divmod(rem, 3600)
        mins, secs = divmod(rem, 60)
        return f"{int(days)}d {int(hours)}h {int(mins)}m {int(secs)}s"
    except:
        return "N/A"

def _get_cpu_temp():
    try:
        with open('/sys/class/thermal/thermal_zone0/temp') as f:
            temp = int(f.read().strip()) / 1000
        return f"{temp:.1f}°C"
    except:
        return "N/A"

def _get_memory():
    try:
        with open('/proc/meminfo') as f:
            lines = f.readlines()
        total = int([l for l in lines if 'MemTotal' in l][0].split()[1]) // 1024
        avail = int([l for l in lines if 'MemAvailable' in l][0].split()[1]) // 1024
        used = total - avail
        pct = (used / total) * 100
        return {"total_mb": total, "used_mb": used, "avail_mb": avail, "percent": round(pct, 1)}
    except:
        return {"error": "N/A"}

def _get_disk():
    try:
        st = os.statvfs('/')
        total = (st.f_blocks * st.f_frsize) // (1024*1024)
        free = (st.f_bfree * st.f_frsize) // (1024*1024)
        used = total - free
        pct = (used / total) * 100
        return {"total_mb": total, "used_mb": used, "free_mb": free, "percent": round(pct, 1)}
    except:
        return {"error": "N/A"}

def _get_services():
    services = {}
    for name in ['face-recognition', 'face-analytics', 'camera-stream', 'face-detection']:
        try:
            import subprocess
            r = subprocess.run(['systemctl', 'is-active', name], capture_output=True, text=True, timeout=3)
            services[name] = r.stdout.strip()
        except:
            services[name] = "unknown"
    return services

def _get_npu_models():
    models = []
    for f in ['/home/orangepi/retinaface.rknn', '/home/orangepi/rec_inswapper.rknn',
              '/home/orangepi/arcface_mobilefacenet.rknn']:
        if os.path.exists(f):
            size = os.path.getsize(f) // (1024*1024)
            models.append({"path": f, "name": os.path.basename(f), "size_mb": size})
    return models

def _get_face_db_info():
    db_path = '/home/orangepi/faces.db'
    if os.path.exists(db_path):
        import sqlite3
        try:
            conn = sqlite3.connect(db_path)
            c = conn.cursor()
            c.execute("SELECT COUNT(*) FROM faces")
            faces_count = c.fetchone()[0]
            c.execute("SELECT COUNT(*) FROM detections")
            detections_count = c.fetchone()[0]
            conn.close()
            size_mb = os.path.getsize(db_path) // (1024*1024)
            return {"path": db_path, "faces": faces_count, "detections": detections_count, "size_mb": size_mb}
        except:
            return {"path": db_path, "error": "erro ao ler"}
    return {"path": db_path, "error": "nao encontrado"}

def _get_network():
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return {"ip": ip, "hostname": socket.gethostname()}
    except:
        return {"ip": "N/A"}


# ================= TESTE RÁPIDO =================
if __name__ == "__main__":
    cfg = ConfigManager()
    cfg.load()
    print(json.dumps(cfg.get_all(), indent=2))
