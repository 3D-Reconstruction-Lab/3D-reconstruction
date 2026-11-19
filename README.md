# 3D Object Reconstruction from Images (Pixel2Mesh)

Interactive full-stack application for single-image 3D mesh reconstruction based on **Pixel2Mesh: Generating 3D Mesh Models from Single RGB Images (ECCV 2018)**.

The system utilizes a coarse-to-fine Graph Convolutional Network (GCN) with perceptual camera-projection feature pooling to deform an initial ellipsoid template mesh into the 3D target geometry.

---

## 🛠 Tech Stack

- **Machine Learning**: PyTorch, Graph Convolutions, Multi-scale VGG-16 Feature Pooling, ShapeNet Core v2
- **Backend**: FastAPI, Uvicorn, Trimesh, NumPy, Pydantic
- **Frontend**: React, Vite, Tailwind CSS, Three.js (WebGL OrbitControls, Wireframe/Normal Shading)
- **3D Formats**: Wavefront OBJ, Binary glTF (GLB)

---

## 📐 Architecture & Pipeline

```
┌─────────────────────────┐       ┌─────────────────────────┐
│ Single 2D Product Photo │       │ Base Ellipsoid Template │
└────────────┬────────────┘       └────────────┬────────────┘
             │                                 │
             ▼                                 ▼
┌─────────────────────────┐       ┌─────────────────────────┐
│   VGG-16 CNN Encoder    │       │  Stage 1: Coarse GCN    │
│  Multi-scale Feature    │──────►│  (156 Vertices)         │
│  Maps (conv3, 4, 5)     │       └────────────┬────────────┘
└────────────┬────────────┘                    │
             │                                 ▼
             │                    ┌─────────────────────────┐
             │                    │  Stage 2: Mid GCN       │
             ├───────────────────►│  (618 Vertices)         │
             │                    └────────────┬────────────┘
             │                                 │
             ▼                                 ▼
┌─────────────────────────┐       ┌─────────────────────────┐
│ Perceptual Feature      │──────►│  Stage 3: Fine GCN      │
│ Projection & Pooling    │       │  (2,466 Vertices, 4,928)│
└─────────────────────────┘       └────────────┬────────────┘
                                               │
                                               ▼
                                  ┌─────────────────────────┐
                                  │   3D Mesh (OBJ / GLB)   │
                                  │   Interactive Viewer    │
                                  └─────────────────────────┘
```

---

## 🚀 Quick Start (Demo Day Launch)

### 1. Launch All Services (One Command)
Run the automated runner script to boot both FastAPI and the React dev server:

```bash
./start.sh
```

- **Frontend Application**: [http://localhost:5173](http://localhost:5173)
- **FastAPI Backend**: [http://localhost:8000](http://localhost:8000)
- **Interactive API Docs (Swagger)**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

### 2. Manual Startup (Individual Terminals)

#### Backend
```bash
# Activate your python environment
source .venv/bin/activate

# Start the server
./run_backend.sh
```

#### Frontend
```bash
./run_frontend.sh
```

---

## 🎯 Model Training & Live Checkpoint Hookup

1. Train the network on ShapeNet using `ml/train.py`:
   ```bash
   PYTHONPATH=. python ml/train.py \
       --data-root /path/to/shapenet \
       --ellipsoid-dir ml/datasets/data/ellipsoid \
       --ckpt-dir ml/weights \
       --epochs 8 --batch-size 8
   ```

2. Save or copy your trained checkpoint to:
   ```bash
   ml/weights/pixel2mesh_shapenet.pt
   ```

3. When present, the backend automatically transitions from the demo presentation engine to **live PyTorch model inference**.

---

## 📊 Evaluation & Quality Metrics

- **Chamfer Distance ($CD$)**: Measures bidirectional Euclidean distance between sampled points on the predicted mesh and ground-truth points.
- **F-Score @ 1%**: Percentage of surface points within a 1% bounding-box diagonal distance threshold.
- **Confidence Badge**: Surfaced in the UI based on CD and F-Score thresholds (High vs. Flagged for review).
