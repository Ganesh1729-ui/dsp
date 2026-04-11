# FaceAuth Project

A secure face authentication system with liveness detection, deepfake detection, and anti-injection protection.

## Overview

FaceAuth is a full-stack face authentication solution featuring:

- **Multi-layer Security**: Anti-injection, face detection, liveness detection, deepfake detection, and face recognition
- **Browser-first UX**: Default browser capture with optional native camera attestation for stronger validation
- **Hybrid ML Stack**: Layer 1-2 run on first execution via library weights; layers 3-4 implemented with rPPG/challenge/spectral paths
- **Academic/Local Profile**: CPU-first execution, Windows-targeted, Python 3.13 compatible

## Project Structure

```
FaceAuth project/
├── backend/
│   ├── app/
│   │   ├── config.py           # Configuration and thresholds
│   │   ├── main.py             # FastAPI endpoints
│   │   ├── pipeline.py         # Authentication pipeline orchestration
│   │   ├── models/
│   │   │   ├── anti_injection.py   # Camera attestation
│   │   │   ├── detector.py         # Face detection (insightface)
│   │   │   ├── recognizer.py       # Face recognition (ArcFace)
│   │   │   ├── liveness.py         # Liveness detection (CNN + rPPG + challenge)
│   │   │   └── deepfake.py         # Deepfake detection (spectral + CNN)
│   │   └── db/
│   │       ├── models.py       # SQLAlchemy models
│   │       ├── crud.py         # Database operations
│   │       └── crypto.py       # AES-256-GCM encryption
│   └── requirements.txt
├── frontend/
│   └── src/
│       └── components/
│           └── CameraCapture.jsx   # Webcam capture component
├── training/
│   ├── train_liveness.py       # Liveness model training
│   ├── train_deepfake.py       # Deepfake model training
│   └── evaluate.py             # Model evaluation
├── tests/
├── .env.example
├── README.md
└── artifacts/                  # Model checkpoints (gitignored)
```

## Quick Start

### Prerequisites

- Python 3.12 or 3.13 (Windows recommended)
- Node.js 18+ (for frontend)

### Backend Setup

```bash
cd backend

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Copy and configure environment
copy ..\.env.example .env  # Windows
# cp ../.env.example .env  # Linux/Mac

# Run server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Run development server
npm run dev
```

## API Endpoints

### POST /api/v1/register

Register a new user with face enrollment.

**Request:**
- `username` (form): Username
- `email` (form): Email address
- `password` (form): Password
- `full_name` (form, optional): Full name
- `frames[]` (files): 5 JPEG frames OR `face_video` (file): Video clip
- `capture_mode` (form): 'browser' or 'native'
- `device_label` (form): Camera device label
- `device_id_hash` (form): Hashed device ID

**Response:**
```json
{
  "user_id": 1,
  "liveness_score": 0.85,
  "face_quality": 0.92,
  "status": "registered",
  "threat_flags": [],
  "scores": {...}
}
```

### POST /api/v1/authenticate

Authenticate a user with face verification.

**Request:**
- `username` (form): Username
- `face_frame` (file): Single JPEG OR `face_video` (file): 3s clip
- `capture_mode` (form): 'browser' or 'native'
- `device_label` (form): Camera device label
- `device_id_hash` (form): Hashed device ID

**Response:**
```json
{
  "authenticated": true,
  "confidence": 0.88,
  "threat_flags": [],
  "scores": {...},
  "jwt_token": "eyJhbGc..."
}
```

### GET /api/v1/users/{user_id}/history

Get last 10 authentication attempts.

**Response:**
```json
{
  "user_id": 1,
  "history": [...]
}
```

## Configuration

Environment variables (see `.env.example`):

- `MODEL_PROFILE`: academic_local | dev | prod
- `STRICT_NATIVE_ATTESTATION`: true | false
- `AES_KEY`: 32-byte key for AES-256-GCM
- `DATABASE_URL`: SQLite database URL
- `COMPUTE_PROVIDER`: cpu | cuda

## Security Layers

1. **Anti-Injection**: Virtual camera detection, replay attack prevention, FPS jitter analysis
2. **Face Detection**: RetinaFace/SCRFD with pose quality gating
3. **Liveness Detection**: Passive CNN + rPPG physiological signals + challenge-response
4. **Deepfake Detection**: Spectral analysis + EfficientNet-B4 classifier
5. **Face Recognition**: ArcFace embeddings with FAISS indexing

## Training

Training scripts require external datasets (not bundled due to licensing):

```bash
# Train liveness model
python training/train_liveness.py --data_root /path/to/CelebA-Spoof

# Train deepfake model  
python training/train_deepfake.py --data_root /path/to/FF++

# Evaluate models
python training/evaluate.py --checkpoint path/to/checkpoint.pt
```

## Testing

```bash
# Run tests
pytest tests/

# Run specific test categories
pytest tests/test_crypto.py
pytest tests/test_pipeline.py
```

## License

Academic/non-commercial use only. The default dev profile uses `insightface` weights which are marked as non-commercial research assets.

## Datasets

Supported datasets (external, not bundled):
- FF++ (FaceForensics++)
- DFDC (Deepfake Detection Challenge)
- Celeb-DF v2
- CelebA-Spoof
- NUAA
- CASIA-SURF
