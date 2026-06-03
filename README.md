# Face Recognition - Orange Pi 5 (RK3588)

Real-time face detection and recognition system for the **Orange Pi 5** using the **RK3588 NPU** (3 cores) and a USB camera.

## Features

- 🎥 **Real-time face detection** using RetinaFace (NPU cores 0+1) at 2 FPS
- 🧠 **Face recognition** using ArcFace embeddings (NPU core 2)
- 🌐 **Web interface** on port 8080 with live video feed
- 📁 **Archive page** with all historical detections and thumbnails
- 📷 **Face management** — rename, swap, or delete registered faces
- 📝 **Recognition log** with cooldown to avoid repeats
- 🔄 **Re-run recognition** scans past detections against registered faces
- 🗑 **Reset database** — clear all detections and registrations

## Hardware Requirements

- **Orange Pi 5** (RK3588) or any RK3588 board
- USB Camera (UVC compatible)
- Armbian 26.5+ (or any Linux with RKNN driver 0.9.8+)

## Quick Start

### 1. Install RKNN Toolkit Lite 2

```bash
# Install miniforge for Python 3.10
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh
bash Miniforge3-Linux-aarch64.sh -b -p ~/miniforge3

# Create environment and install RKNN Lite
~/miniforge3/bin/conda create -n rknn python=3.10 -y
~/miniforge3/envs/rknn/bin/pip install opencv-python scipy scikit-learn
~/miniforge3/envs/rknn/bin/pip install https://raw.githubusercontent.com/airockchip/rknn-toolkit2/master/rknn-toolkit-lite2/packages/rknn_toolkit_lite2-2.3.2-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
```

### 2. Download models

```bash
# RetinaFace (face detection)
wget -O ~/retinaface.rknn https://github.com/airockchip/rknn_model_zoo/raw/main/examples/RetinaFace/model/RetinaFace.rknn

# ArcFace (face recognition) - from RKNN-Inswapper
wget -O ~/rec_inswapper.rknn https://raw.githubusercontent.com/Basicname/RKNN-Inswapper/main/rec.rknn
```

### 3. Run

```bash
~/miniforge3/envs/rknn/bin/python3 face_recognition.py
```

Then open **http://[orange-pi-ip]:8080** in your browser.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Main page with camera feed |
| GET | `/archive` | Historical detections archive |
| GET | `/manage` | Face management (rename, swap, delete) |
| GET | `/video` | JPEG video frame |
| GET | `/api/status` | Faces detected count |
| GET | `/api/log` | Recognition log |
| GET | `/api/detections` | Live detection log |
| GET | `/api/detections/all?page=1&type=all` | Paginated detections |
| GET | `/api/faces/detail` | Registered faces with thumbnails |
| POST | `/api/register` | Register a new face |
| POST | `/api/recognize` | Assign name to a detection |
| POST | `/api/faces/rename` | Rename a registered face |
| POST | `/api/faces/swap` | Swap names between two faces |
| POST | `/api/delete` | Delete a registered face |
| POST | `/api/detections/delete` | Delete a detection |
| POST | `/api/detections/undo` | Undo a recognition |
| POST | `/api/rerun-recognition` | Re-scan all detections |
| POST | `/api/reset` | Clear all databases |

## Configuration

Edit these variables in `face_recognition.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `WEB_PORT` | 8080 | HTTP server port |
| `WEB_FPS` | 6 | Frames per second for web feed |
| `DETECTION_INTERVAL` | 3 | Run detection every N frames |
| `SIMILARITY_THRESHOLD` | 0.70 | Minimum similarity for recognition |
| `FACE_MARGIN` | 0.20 | Padding around detected faces |

## NPU Core Allocation

| Model | NPU Cores | Task |
|-------|-----------|------|
| RetinaFace | 0 + 1 | Face detection |
| ArcFace (Inswapper) | 2 | Embedding extraction |

## Credits

- **RetinaFace**: [biubug6/Pytorch_Retinaface](https://github.com/biubug6/Pytorch_Retinaface)
- **ArcFace model**: [Basicname/RKNN-Inswapper](https://github.com/Basicname/RKNN-Inswapper)
- **RKNN Toolkit**: [airockchip/rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2)

## License

MIT License — see [LICENSE](LICENSE) file.
