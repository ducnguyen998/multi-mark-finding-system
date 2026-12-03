# Multi-Model Mark Finding System

**Master AI Server Module** for contact alignment inspection tasks, providing multi-model object detection, segmentation, dataset class-imbalance solving, and training with MLflow tracking.

> By **ducnguyen.998**

---

## Overview

This repository implements the backend AI inference and training server built with **FastAPI**, **Ultralytics** (`YOLOv9`, `RT-DETR`, `SAM 2`, `FastSAM`, `YOLO11`), **PyTorch**, and **MLflow**:

- **Multi-Stage Mark & Region Detection (`Detector`)**: Supports `RTDETR` and `YOLOV9` across three inference sequences (`SEQ0`: region detection only, `SEQ1`: two-stage region-to-mark detection for `Cell` / `Connector` / `Jig`, `SEQ2`: direct mark detection).
- **Segmentation Pipeline (`Segmentor`)**: Integrates `SAM 2.0/2.1`, `FastSAM`, `YOLO11`, and `U2-Net` (`models/u2net`).
- **Class Imbalance Solver (`ClassImbalanceSolver` / DeepFillv2)**: Removes target objects/marks via DeepFillv2 inpainting (`tools/utils/deepFill.py`) and applies torchvision augmentations to generate synthetic training samples.
- **Model Training & Experiment Tracking**: CLI trainer (`models/trainer/trainer_ultralytics.py`) with MLflow integration (`runs/mlflow`).
- **Image Upload & Model Update Endpoints**: REST routes for uploading inspection images and checking/downloading model updates.

---

## Project Structure

```text
multi-mark-finding-system/
├── app.py                              # FastAPI application setup, middleware, and routers
├── server.py                           # Uvicorn entry point (127.0.0.1:5000)
├── requirements.txt                    # Core Python dependencies
├── solve_dataset_imbalance.ipynb       # Notebook for dataset imbalance analysis
├── auto_start_server_ai.bat            # Windows script to start inference server
├── auto_start_server_tracking.bat      # Windows script to start MLflow tracking server
├── auto_train.bat                      # Windows script to launch training
├── config/
│   ├── base.py                         # Paths for weights, logs, and sample assets
│   └── conf_inferencer.py              # Model weight names and warmup sample config
├── middleware/
│   ├── cors.py                         # CORS configuration
│   └── http.py                         # Rotating HTTP request/response logger
├── models/
│   ├── define.py                       # Enums: EModel, ESequence, ERegion, ESegModel
│   ├── inferencer.py                   # Detector (YOLOv9, RT-DETR) & Remover (DeepFillv2)
│   ├── preprocessing.py                # ClassImbalanceSolver for synthetic augmentation
│   ├── segmentor.py                    # Segmentor (SAM2, FastSAM, YOLO11, U2-Net)
│   ├── trainer/
│   │   └── trainer_ultralytics.py      # Ultralytics training script with MLflow logging
│   └── u2net/                          # U2-Net architecture and data loader
├── routes/
│   ├── base.py                         # Router aggregation
│   ├── route_inferencer.py             # /detect/... and /solver/rmv_pil endpoints
│   ├── route_image_retriever.py        # /upload/... endpoint
│   └── route_model_supplier.py         # /update/checker and /download/... endpoints
├── schemas/
│   └── schema_detection.py             # Pydantic response schemas
├── tools/
│   ├── object_remover.py               # Standalone DeepFillv2 object removal script
│   └── utils/                          # DeepFillv2 generator and ObjectRemove helper
└── utils/
    └── logger.py                       # Rotating file & stream logger
```

---

## Setup

### 1. Create and Activate Virtual Environment

```powershell
python -m venv venv-master-server
venv-master-server\Scripts\activate.bat
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

> **Note**: `requirements.txt` pins `ultralytics==8.1.40`, `fastapi==0.110.0`, and `mlflow==2.12.1`. Depending on your environment, additional packages used by the modules include `torch`, `torchvision`, `uvicorn`, `pillow`, `opencv-python`, `numpy`, `pydantic`, `requests`, and `matplotlib`.

### 3. Prepare Weights & Assets (Not Tracked in Git)

Model weights and datasets are excluded via `.gitignore`. Before running inference or training, place the required files in:

- **Detection weights** (`models/weights/`): `yolov9c.pt`, `yolov9c-marks.pt`, `rtdetr-l.pt`, `rtdetr-l-marks.pt`
- **Warmup sample image** (`models/assets/`): `000.jpg`
- **DeepFillv2 checkpoint** (`tools/assests/`): `states_pt_places2.pth`
- **Pretrained training weights** (`models/trainer/pretrained/`): e.g. `yolov9c.pt`, `yolov9e.pt`, `yolov8m.pt`, `rtdetr-l.pt`

---

## Usage

### Manual Execution

#### 1. Start the Inference Server

```powershell
python server.py
```

The FastAPI server starts on `http://127.0.0.1:5000` (Swagger UI available at `http://127.0.0.1:5000/docs`).

#### 2. Start the MLflow Tracking Server

```powershell
mlflow server --backend-store-uri runs/mlflow --port 8080
```

#### 3. Train a Model

Make sure the MLflow tracking server is running first, then run:

```powershell
python models/trainer/trainer_ultralytics.py --model yolov9c --epochs 100 --imgsz 480 --bs 16 --workers 12 --exp-key marks
```

Supported `--model` options: `yolov9c`, `yolov9e`, `yolov8m`, `rtdetr`.
Supported `--exp-key` options: `region`, `marks`.

### Windows Batch Scripts

For convenience on Windows (update the virtual environment / dataset paths inside the `.bat` files to match your machine):

- `auto_start_server_ai.bat` — Start the FastAPI inference server
- `auto_start_server_tracking.bat` — Start the MLflow tracking server
- `auto_train.bat` — Run Ultralytics training

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/detect/{str_e_model}/{str_e_region}/{str_e_seq}` | Run detection (`EModel`: `RTDETR`/`YOLOV9`, `ERegion`: `P1`/`P2`/`P3`, `ESequence`: `SEQ0`/`SEQ1`/`SEQ2`) |
| `POST` | `/solver/rmv_pil?x1=...&y1=...&x2=...&y2=...` | Remove region via DeepFillv2 inpainting and return base64 images (`rmv_pil`, `rmv_pil_aug_1`, `rmv_pil_aug_2`) |
| `POST` | `/upload/{str_eqp_id}/{str_filename}` | Upload and store an image under `uploads/` |
| `POST` | `/update/checker` | Check whether configured model weight files have been updated |
| `GET` | `/download/{file_name}` | Download a file by name/path |
