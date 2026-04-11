"""
Configuration settings for the Facial Recognition Authentication System.
Environment variables and system thresholds.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ============== SECURITY SETTINGS ==============
# AES-256-GCM encryption key (32 bytes, base64 encoded in production)
ENCRYPTION_KEY = os.getenv("ENCRYPTION_KEY", "0123456789abcdef0123456789abcdef")

# JWT Settings
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "your-super-secret-jwt-key-change-in-prod")
JWT_ALGORITHM = "RS256"
JWT_EXPIRE_MINUTES = 15

# RSA keys for JWT (generate once, store securely)
RSA_PRIVATE_KEY_PATH = os.getenv("RSA_PRIVATE_KEY_PATH", "backend/app/rsa_private.pem")
RSA_PUBLIC_KEY_PATH = os.getenv("RSA_PUBLIC_KEY_PATH", "backend/app/rsa_public.pem")

# ============== THRESHOLDS ==============
# Face Detection
FACE_DETECTION_THRESHOLD = 0.9
MIN_FACE_AREA_PERCENT = 0.05  # 5% of frame
MAX_YAW = 30.0  # degrees
MAX_PITCH = 20.0  # degrees

# Face Recognition (ArcFace)
RECOGNITION_THRESHOLD = 0.40  # Cosine similarity threshold

# Liveness Detection
LIVENESS_CNN_THRESHOLD = 0.85
RPPG_MIN_BPM = 45
RPPG_MAX_BPM = 180
RPPG_SIGNAL_QUALITY_THRESHOLD = 0.5
ACTIVE_CHALLENGE_THRESHOLD = 0.85  # Trigger active challenge if passive < this
FINAL_LIVENESS_THRESHOLD = 0.80

# Deepfake Detection
DEEPFAKE_THRESHOLD = 0.30  # Flag if score > this
DEEPFAKE_SPECTRAL_WEIGHT = 0.4
DEEPFAKE_SPATIAL_WEIGHT = 0.6

# Anti-Injection
VIRTUAL_CAMERA_KEYWORDS = [
    "OBS-Camera", "ManyCam", "v4l2loopback", "DroidCam", 
    "EpocCam", "XSplit VCam", "OBS Virtual Camera"
]

# ============== DATABASE ==============
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./auth_system.db")

# ============== RATE LIMITING ==============
RATE_LIMIT_PER_MINUTE = 5

# ============== MODEL PATHS ==============
MODELS_DIR = os.getenv("MODELS_DIR", "backend/app/models/weights")
RETINAFACE_MODEL_PATH = os.path.join(MODELS_DIR, "retinaface.onnx")
ARCFACE_MODEL_PATH = os.path.join(MODELS_DIR, "arcface.onnx")
LIVENESS_MODEL_PATH = os.path.join(MODELS_DIR, "liveness.onnx")
DEEPFAKE_MODEL_PATH = os.path.join(MODELS_DIR, "deepfake.onnx")
SPECTRAL_MLP_PATH = os.path.join(MODELS_DIR, "spectral_mlp.onnx")

# ============== HARDWARE ==============
DEVICE = "cuda" if os.getenv("USE_CUDA", "false").lower() == "true" else "cpu"
