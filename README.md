# Facial Recognition Authentication System

A production-ready facial recognition authentication system with advanced liveness detection and deepfake prevention.

## Architecture

### AI Model Stack (4 Layers)

1. **Layer 0: Anti-Injection Guard**
   - Virtual camera detection (OBS, ManyCam, v4l2loopback)
   - PRNU (Photo Response Non-Uniformity) analysis
   - Frame metadata validation

2. **Layer 1: Face Detection & Alignment**
   - RetinaFace with MobileNet-0.25 backbone
   - 5-point facial landmark detection
   - Similarity transform alignment to 112×112

3. **Layer 2: Face Recognition**
   - ArcFace (InsightFace buffalo_l, IResNet-100)
   - 512-d L2-normalized embeddings
   - FAISS indexing for fast matching

4. **Layer 3: Liveness Detection**
   - Passive CNN (MobileNetV3-Small)
   - rPPG blood flow detection
   - Active challenges (blink, head turn, smile)
   - Late-fusion MLP scoring

5. **Layer 4: Deepfake Detection**
   - Frequency domain FFT analysis
   - Spatial CNN (EfficientNet-B4)
   - Weighted fusion for final score

## Quick Start

### Backend Setup

```bash
cd backend

# Install dependencies
pip install -r requirements.txt

# Initialize models (downloads weights on first run)
python -c "from insightface.app import FaceAnalysis; FaceAnalysis(name='buffalo_l')"

# Run server
uvicorn app.main:app --reload --port 8000
```

### Frontend Setup

```bash
cd frontend

# Install dependencies
npm install

# Run dev server
npm run dev
```

Access the application at http://localhost:5173

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/v1/register` | Register new user with face biometrics |
| POST | `/api/v1/authenticate` | Authenticate user via facial recognition |
| GET | `/api/v1/users/{id}/history` | Get auth history for user |
| GET | `/api/v1/health` | Health check |
| GET | `/api/v1/benchmark` | Run model performance benchmark |

## Security Features

- AES-256-GCM encrypted embedding storage
- JWT RS256 tokens (15-min expiry)
- Rate limiting (5 attempts/min/IP)
- No raw face data logging
- Virtual camera injection detection
- Deepfake/synthetic face detection

## Training Custom Models

### Liveness Detection

```bash
python backend/training/train_liveness.py \
  --train_dir data/liveness/train \
  --val_dir data/liveness/val \
  --epochs 30 \
  --batch_size 32
```

### Deepfake Detection

```bash
python backend/training/train_deepfake.py \
  --train_dir data/deepfake/train \
  --val_dir data/deepfake/val \
  --epochs 20 \
  --batch_size 16
```

## Docker Deployment

```bash
# Build backend image
docker build -t facial-auth-backend ./backend

# Run container
docker run -p 8000:8000 facial-auth-backend
```

## Performance Benchmarks

Typical CPU performance (Intel i7):

| Component | Mean Latency |
|-----------|--------------|
| Face Detection | ~50ms |
| Liveness CNN | ~15ms |
| Deepfake Detection | ~80ms |
| ArcFace Embedding | ~40ms |
| **Total Pipeline** | ~185ms |

## Threat Model Coverage

✓ Deepfake photos/videos (Stable Diffusion, StyleGAN3, FLUX)
✓ AI face-swap avatars
✓ Virtual camera injection (OBS, ManyCam, v4l2loopback)
✓ 3D silicone masks (via liveness + rPPG)
✓ Replay attacks (pre-recorded video)
✓ GAN-synthesized faces
✓ Adversarial perturbations

## File Structure

```
backend/
├── app/
│   ├── main.py              # FastAPI entry point
│   ├── pipeline.py          # Auth orchestration
│   ├── config.py            # Settings & thresholds
│   ├── crypto.py            # AES encryption
│   ├── models/
│   │   ├── anti_injection.py
│   │   ├── detector.py
│   │   ├── recognizer.py
│   │   ├── liveness.py
│   │   └── deepfake.py
│   └── db/
│       ├── models.py
│       └── crud.py
├── training/
│   ├── train_liveness.py
│   ├── train_deepfake.py
│   └── evaluate.py
└── requirements.txt

frontend/
├── src/
│   ├── pages/
│   │   ├── Register.jsx
│   │   └── Login.jsx
│   ├── components/
│   │   └── CameraCapture.jsx
│   ├── api/
│   │   └── client.js
│   ├── App.jsx
│   └── main.jsx
└── package.json
```

## License

MIT License - See LICENSE file for details.
