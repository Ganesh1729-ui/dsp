# Backend Configuration

from pydantic_settings import BaseSettings
from typing import Literal
import os


class Settings(BaseSettings):
    # Model profile: academic_local, dev, prod
    MODEL_PROFILE: Literal["academic_local", "dev", "prod"] = "academic_local"
    
    # Attestation settings
    STRICT_NATIVE_ATTESTATION: bool = False
    
    # Artifact paths
    ARTIFACTS_DIR: str = "./artifacts"
    LIVENESS_CNN_PATH: str = "./artifacts/liveness_cnn.pt"
    DEEPFAKE_CNN_PATH: str = "./artifacts/deepfake_cnn.pt"
    FACE_INDEX_PATH: str = "./artifacts/face_index.faiss"
    FACE_EMBEDDINGS_PATH: str = "./artifacts/face_embeddings.npy"
    
    # JWT settings
    JWT_PRIVATE_KEY_PATH: str = "./keys/jwt_private.pem"
    JWT_PUBLIC_KEY_PATH: str = "./keys/jwt_public.pem"
    JWT_ALGORITHM: str = "RS256"
    JWT_EXPIRE_MINUTES: int = 15
    
    # Encryption
    AES_KEY: str = ""  # 32-byte key for AES-256-GCM, should be set via env
    
    # Database
    DATABASE_URL: str = "sqlite+aiosqlite:///./facauth.db"
    
    # Hardware provider
    COMPUTE_PROVIDER: Literal["cpu", "cuda"] = "cpu"
    
    # Thresholds
    DETECTION_CONFIDENCE_THRESHOLD: float = 0.9
    POSE_YAW_THRESHOLD: float = 30.0  # degrees
    POSE_PITCH_THRESHOLD: float = 20.0  # degrees
    POSE_ROLL_THRESHOLD: float = 20.0  # degrees
    RECOGNITION_SIMILARITY_THRESHOLD: float = 0.4
    LIVENESS_PASSIVE_THRESHOLD: float = 0.5
    LIVENESS_RPPG_THRESHOLD: float = 0.5
    LIVENESS_CHALLENGE_THRESHOLD: float = 0.5
    LIVENESS_FUSION_THRESHOLD: float = 0.5
    DEEPFAKE_SPECTRAL_THRESHOLD: float = 0.5
    DEEPFAKE_CNN_THRESHOLD: float = 0.5
    DEEPFAKE_FUSION_THRESHOLD: float = 0.5
    AUTH_DECISION_THRESHOLD: float = 0.6
    
    # Rate limiting
    RATE_LIMIT_PER_MINUTE: int = 5
    
    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()

# Ensure artifacts directory exists
os.makedirs(settings.ARTIFACTS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(settings.JWT_PRIVATE_KEY_PATH), exist_ok=True)
os.makedirs(os.path.dirname(settings.JWT_PUBLIC_KEY_PATH), exist_ok=True)
