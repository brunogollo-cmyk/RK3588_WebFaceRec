# 🧠 RK3588 WebFaceRec — ONVIF Analytics Branch

> **Branch:** `RK3588_WebFaceRec_Onvif`
> 
> Sistema de Reconhecimento Facial + Analíticos ONVIF para Orange Pi 5 (RK3588)
> com interface web, suporte a streams WiFi, câmeras IP RTSP, e painel de configuração.

---

## 📋 Índice

- [Arquitetura](#arquitetura)
- [Funcionalidades](#funcionalidades)
- [Hardware](#hardware)
- [Quick Start](#quick-start)
- [Estrutura de Arquivos](#estrutura-de-arquivos)
- [APIs](#apis)
- [Painel de Configuração](#painel-de-configuração)
- [Modo de Uso](#modo-de-uso)
- [Analytics ONVIF](#analytics-onvif)
- [Deploy Automático](#deploy-automático)

---

## 🏗 Arquitetura

```
┌─────────────────────────────────────────────────────────┐
│                   Orange Pi 5 (RK3588)                  │
│                                                         │
│  ┌──────────┐   ┌──────────────┐   ┌────────────────┐  │
│  │ Câmera   │   │  GStreamer   │   │  Face Pipeline │  │
│  │ USB      │──▶│  / OpenCV    │──▶│  (NPU Cores)   │  │
│  └──────────┘   └──────────────┘   └───────┬────────┘  │
│                                             │           │
│  ┌──────────┐                               │           │
│  │ Pi Zero  │──▶ WiFi (MJPEG) ──────────────┘           │
│  │ 2W       │                                          │
│  └──────────┘                                          │
│                                                         │
│  ┌──────────┐   ┌──────────────┐                       │
│  │ Câmeras  │   │  Analytics   │──▶ Eventos ONVIF      │
│  │ IP RTSP  │──▶│  ONVIF       │   (Pull Point)        │
│  └──────────┘   └──────────────┘                       │
│                                                         │
│  ┌──────────────────────────────────────────────────┐   │
│  │         Web UI (porta 5000)                      │   │
│  │  📷 Câmera │ ⚙️ Config │ 📁 Arquivo │ 👤 Faces  │   │
│  └──────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

### Fluxo de Inferência (NPU)

```
Frame BGR (640×480)
       │
       ▼
┌──────────────────┐
│  RetinaFace      │  NPU Core 0  —  Detecção facial
│  (RKNN)          │
└────────┬─────────┘
         │ face crop (112×112)
         ▼
┌──────────────────┐
│  ArcFace         │  NPU Core 1  —  Extração de embedding
│  (RKNN)          │
└────────┬─────────┘
         │ embedding (512-dim)
         ▼
┌──────────────────┐
│  Match DB        │  Cosine distance vs faces.db
│  (SQLite)        │  (16.000+ faces LFW)
└────────┬─────────┘
         │
    ┌────┴────┐
    ▼         ▼
 Conhecido  Desconhecido
    │         │
    └────┬────┘
         ▼
   Evento ONVIF (JSON)
```

---

## ✨ Funcionalidades

### 🎯 Reconhecimento Facial
- **Detecção:** RetinaFace via NPU RK3588 (Core 0) ou Haar Cascade (fallback leve)
- **Reconhecimento:** ArcFace via NPU (Core 1) — embeddings de 512 dimensões
- **Banco de faces:** SQLite com >16.000 faces (dataset LFW + cadastros manuais)
- **Cooldown:** Evita logs repetidos da mesma pessoa (configurável)

### 📡 Múltiplas Fontes de Vídeo
| Fonte | Como usar |
|-------|-----------|
| 📷 **Câmera USB local** | Modo padrão — VideoCapture direto |
| 🟠 **Pi Zero 2W (WiFi)** | Stream MJPEG via HTTP — `http://192.168.0.38:8080/stream` |
| 🌐 **Câmera IP RTSP** | GStreamer pipeline — `rtsp://user:pass@ip:554/stream1` |
| 📹 **URL personalizada** | Qualquer stream MJPEG HTTP |

### 🌐 Interface Web (porta 5000)
- 📷 **Live:** Stream de vídeo com detecções em tempo real
- ⚙️ **Config:** Painel completo de configuração (5 abas)
- 📁 **Archive:** Histórico de todas as detecções com thumbnails
- 👤 **Manage:** Gerenciamento de faces cadastradas (renomear, trocar, deletar)
- 🤖 **Re-reconhecimento:** Revisitar detecções passadas com novas faces

### 📊 Analytics ONVIF (porta 8081)
- Pull point REST: `GET /onvif/events`
- Eventos JSON com timestamp, bounding box, nome reconhecido
- Cooldown configurável entre eventos
- Pronto para integração com DVRs ONVIF compatíveis

### ⚙️ Painel de Configuração Web
| Aba | Parâmetros |
|-----|------------|
| 📡 Stream | Fonte (USB/WiFi/RTSP), URL, resolução, skip detection |
| 🧠 Detecção | Método, intervalo, similaridade, margem, cooldown |
| 📹 Câmeras IP | Gerenciar câmeras RTSP (adicionar/editar/deletar) |
| 📊 Analytics | Ativar ONVIF, porta, cooldown eventos |
| 🖧 Sistema | Status serviços, modelos NPU, hardware, DB |

---

## 💻 Hardware

### Requerido
| Componente | Especificação |
|------------|---------------|
| **Orange Pi 5** | RK3588, 8GB RAM recomendado |
| **Armbian** | 26.5.1+, kernel 6.1.115-vendor-rk35xx |
| **Câmera USB** | UVC compatible (qualquer webcam) |
| **RKNN Driver** | 0.9.8+ |

### Opcional
| Componente | Função |
|------------|--------|
| **Pi Zero 2W** | Stream WiFi remoto + detecção facial leve |
| **Câmeras IP** | RTSP/H.264 para analytics ONVIF |
| **DVR ONVIF** | Consumir eventos de face detection |

---

## 🚀 Quick Start

### 1. Deploy Completo (recomendado)
```bash
# Editar as URLs RTSP e senhas antes de executar
nano deploy_orangepi.sh

# Executar
chmod +x deploy_orangepi.sh
./deploy_orangepi.sh
```

### 2. Manual (para ajustes finos)
```bash
# Instalar dependências
sudo apt install -y python3-pip python3-opencv gstreamer1.0-tools \
    gstreamer1.0-plugins-good gstreamer1.0-plugins-bad

# Ambiente Python com RKNN
~/miniforge3/bin/conda create -n rknn python=3.10 -y
~/miniforge3/envs/rknn/bin/pip install opencv-python scipy scikit-learn flask
~/miniforge3/envs/rknn/bin/pip install onvif-zeep requests

# Instalar RKNN Toolkit Lite 2
~/miniforge3/envs/rknn/bin/pip install \
  https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknn-toolkit-lite2/packages/rknn_toolkit_lite2-2.3.2-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl

# Rodar
~/miniforge3/envs/rknn/bin/python3 face_recognition.py
```

### 3. Registro de Faces
```bash
/home/orangepi/miniforge3/envs/rknn/bin/python3 register_face.py "Nome Pessoa" foto.jpg
```

---

## 📁 Estrutura de Arquivos

```
/home/orangepi/RK3588_WebFaceRec/
├── face_recognition.py           # 🧠 Main — Face detection + recognition + web UI
├── config_manager.py             # ⚙️ Gerenciador de configuração
├── config_panel.html             # 🖥 Painel de configuração web
├── deploy_orangepi.sh            # 🚀 Script de deploy automatizado
├── multi_camera_analytics.py     # 📊 Analytics ONVIF para múltiplas câmeras
├── register_face.py              # 👤 Script de cadastro de faces
├── setup_orangepi_v2.sh          # 🔧 Script de setup original
├── templates/
│   ├── index.html                # 📷 Página principal (live stream)
│   ├── archive.html              # 📁 Arquivo de detecções
│   └── metadata.html             # 📊 Metadados
├── face_recognition_headless.py  # 📜 Versão original do GitHub
├── LICENSE
└── README.md
```

### Configuração (gerada automaticamente)
```
/home/orangepi/config/
├── config_manager.py             # Módulo de configuração
├── config_panel.html             # Frontend do painel
├── system_config.json            # Config atual do sistema
└── cameras.json                  # Lista de câmeras IP
```

### Modelos RKNN
```
/home/orangepi/
├── retinaface.rknn               # Detecção facial (NPU Core 0)
├── rec_inswapper.rknn            # Reconhecimento facial (NPU Core 1)
└── arcface_mobilefacenet.rknn    # Alternativo
```

---

## 🌐 APIs

### Face Detection API (porta 5000)

| Método | Rota | Descrição |
|--------|------|-----------|
| GET | `/` | Página principal (live stream) |
| GET | `/config` | Painel de configuração |
| GET | `/video` | Frame JPEG atual |
| GET | `/manage` | Gerenciar faces |
| GET | `/archive` | Arquivo de detecções |
| GET | `/api/status` | Status (FPS, faces detectadas) |
| GET | `/api/log` | Log de reconhecimentos |
| GET | `/api/faces` | Lista faces cadastradas |
| GET | `/api/detections` | Últimas detecções |
| GET | `/api/config` | Config completa + status |
| GET | `/api/stream/config` | Config do stream atual |
| GET | `/api/stream/sources` | Fontes de stream disponíveis |
| POST | `/api/register` | Cadastrar face |
| POST | `/api/delete` | Deletar face |
| POST | `/api/recognize` | Reconhecer detecção |
| POST | `/api/stream/config` | Alterar fonte do stream |
| POST | `/api/config/save` | Salvar configuração |
| POST | `/api/service/toggle` | Iniciar/parar serviço |
| POST | `/api/rerun-recognition` | Re-reconhecer detecções |

### Analytics ONVIF API (porta 8081)

| Método | Rota | Descrição |
|--------|------|-----------|
| GET | `/onvif/events` | Pull point — últimas 100 ocorrências |
| GET | `/onvif/status` | Status do sistema |
| POST | `/onvif/events` | Receber evento (para integração) |

### Exemplo de Evento ONVIF
```json
{
  "camera": {"id": 1, "name": "Entrada"},
  "timestamp": "2026-06-14T10:30:00",
  "unix_time": 1781437800,
  "face": {
    "bbox": [120, 80, 200, 220],
    "recognized_as": "João Silva",
    "confidence": 87.3
  },
  "source": "RK3588_NPU"
}
```

---

## ⚙️ Painel de Configuração

Acesse: **http://192.168.0.132:5000/config**

### Aba Stream
```
┌─────────────────────────────────────────────┐
│ 📡 Fonte de Vídeo                           │
│                                             │
│ Modo: [📷 Câmera USB Local] [🟠 WiFi] [🌐 RTSP] │
│ URL:  [_____________________________]       │
│ Res:  [640×480] [320×240] [1280×720]       │
│                                             │
│ [⏩ Só Reconhecer]  [💾 Salvar]             │
└─────────────────────────────────────────────┘
```

### Aba Sistema
Exibe em tempo real:
- 🌡️ Temperatura da CPU
- 💾 RAM e disco usados
- 🕐 Uptime do sistema
- 🧠 Modelos NPU carregados
- 👤 Faces no banco de dados
- ⚙️ Status de todos os serviços

---

## 🎮 Modo de Uso

### Trocar fonte de vídeo via Web UI
1. Acesse **http://192.168.0.132:5000/**
2. Clique em **Pi Zero 2W** no seletor de stream
3. Para URL personalizada, digite e clique **Ir**
4. Ative **Só Reconhecer** para pular detecção local

### Trocar fonte via API
```bash
# Para WiFi (Pi Zero)
curl -X POST http://192.168.0.132:5000/api/stream/config \
  -H 'Content-Type: application/json' \
  -d '{"use_external":true,"url":"http://192.168.0.38:8080/stream"}'

# Para câmera USB local
curl -X POST http://192.168.0.132:5000/api/stream/config \
  -H 'Content-Type: application/json' \
  -d '{"use_external":false}'

# Ativar "Só Reconhecer"
curl -X POST http://192.168.0.132:5000/api/stream/config \
  -H 'Content-Type: application/json' \
  -d '{"skip_detection":true}'
```

---

## 📊 Analytics ONVIF

O módulo `multi_camera_analytics.py` processa múltiplas câmeras IP simultaneamente
e gera eventos ONVIF com as faces detectadas/reconhecidas.

### Configuração
```bash
# Editar o arquivo de configuração das câmeras
nano ~/RK3588_WebFaceRec/multi_camera_analytics.py
# ou via API:
curl -X POST http://192.168.0.132:5000/api/config/save \
  -H 'Content-Type: application/json' \
  -d '{"analytics":{"enabled":true,"port":8081,"event_cooldown":10}}'
```

### Serviço systemd
```bash
sudo systemctl start face-analytics
sudo systemctl enable face-analytics
sudo journalctl -u face-analytics -f
```

---

## 🚀 Deploy Automático

```bash
# 1. Clone
git clone https://github.com/brunogollo-cmyk/RK3588_WebFaceRec.git
cd RK3588_WebFaceRec

# 2. (Opcional) Mudar para branch ONVIF
git checkout RK3588_WebFaceRec_Onvif

# 3. Configurar
nano deploy_orangepi.sh
# Editar: ORANGE_IP, USER, PASS, CAMERAS (URLs RTSP)

# 4. Executar
chmod +x deploy_orangepi.sh
./deploy_orangepi.sh

# 5. Verificar
curl http://192.168.0.132:5000/api/status
```

---

## 🔧 Serviços Systemd

| Serviço | Descrição | Porta |
|---------|-----------|-------|
| `face-recognition.service` | Web UI + Face Recognition | 5000 |
| `face-analytics.service` | Analytics ONVIF (opcional) | 8081 |

```bash
# Gerenciar serviços
sudo systemctl status face-recognition
sudo systemctl restart face-recognition
sudo journalctl -u face-recognition -f
```

---

## 📝 Licença

MIT License — veja [LICENSE](LICENSE)

---

## 🤝 Contribuindo

1. Faça um fork
2. Crie sua branch de feature (`git checkout -b feature/nova-funcionalidade`)
3. Commit suas mudanças (`git commit -am 'Adiciona nova funcionalidade'`)
4. Push para a branch (`git push origin feature/nova-funcionalidade`)
5. Abra um Pull Request
