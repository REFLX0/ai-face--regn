# AI Face Recognition System

Real-time face recognition system using ArcFace (InsightFace) deep learning model.

## Features

- **Real-time face recognition** via webcam
- **ArcFace embeddings** (512-dimensional) for high accuracy
- **Data augmentation** when adding new faces
- **Threaded processing** for smooth camera performance

## Requirements

```bash
pip install opencv-python numpy onnxruntime
```

## Setup

### 1. Download ArcFace Model

The model file is too large for GitHub. Download it from InsightFace:

```python
# Run this once to download the model
from insightface.app import FaceAnalysis
app = FaceAnalysis(name='buffalo_l')
app.prepare(ctx_id=0)
```

Then copy `w600k_r50.onnx` from:
- Windows: `C:\Users\<username>\.insightface\models\buffalo_l\w600k_r50.onnx`
- Linux: `~/.insightface/models/buffalo_l/w600k_r50.onnx`

Rename it to `arcface_model.onnx` and place it in the project folder.

### 2. Create Database

The database file `recognition_database_arcface.pkl` stores face embeddings. Use `add_person.py` to create/populate it.

## Usage

### Run Face Recognition Camera
```bash
python face_recognition_camera.py
```
Press `Q` to quit.

### Add New Person to Database
```bash
python add_person.py
```
- Enter person's name
- Camera opens - press **SPACE** to capture photos (10-15 recommended)
- Press **Q** when done
- Data augmentation is applied automatically

### View Database Contents
```bash
python view_database.py
```

## How It Works

1. **Face Detection**: OpenCV Haar Cascade detects faces
2. **Preprocessing**: Face aligned and resized to 112x112
3. **Feature Extraction**: ArcFace model generates 512D embedding
4. **Matching**: Cosine similarity compares against database (threshold: 0.45)

## Files

- `face_recognition_camera.py` - Main camera application
- `add_person.py` - Add new people with data augmentation
- `view_database.py` - View database contents
- `arcface_model.onnx` - ArcFace model (not in repo, download separately)
- `recognition_database_arcface.pkl` - Face embeddings database

## Data Augmentation

When adding a new person, these augmentations are applied:
- Horizontal flip
- Brightness adjustment (±15, ±30)
- Contrast adjustment (0.8, 1.2)
- Rotation (±5°, ±10°)
- Gaussian blur
- Random noise

## Credits

- ArcFace model from [InsightFace](https://github.com/deepinsight/insightface)
- OpenCV for face detection and image processing
