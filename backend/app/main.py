"""
FastAPI backend for Facial Recognition Authentication System.
Main entry point with all API endpoints.
"""
import os
import io
import base64
import uuid
from datetime import datetime, timedelta
from typing import List, Optional
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, Depends, HTTPException, status, File, UploadFile, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session
from jose import jwt, RSAKey
from passlib.context import CryptContext
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from PIL import Image

from app.config import (
    JWT_SECRET_KEY, JWT_ALGORITHM, JWT_EXPIRE_MINUTES,
    RATE_LIMIT_PER_MINUTE, DATABASE_URL
)
from app.db.models import Base, User
from app.db.crud import (
    init_db, get_db, create_user, get_user_by_username,
    get_user_by_id, update_user_embedding, log_auth_attempt,
    get_user_auth_history
)
from app.crypto import get_crypto
from app.pipeline import get_auth_pipeline


# ============== Lifespan & App Initialization ==============

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database on startup."""
    init_db()
    print("Database initialized")
    
    # Generate RSA keys if they don't exist
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives.asymmetric import rsa
    
    if not os.path.exists("backend/app/rsa_private.pem"):
        private_key = rsa.generate_private_key(
            public_exponent=65537,
            key_size=2048,
            backend=default_backend()
        )
        public_key = private_key.public_key()
        
        # Save private key
        pem_private = private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption()
        )
        with open("backend/app/rsa_private.pem", "wb") as f:
            f.write(pem_private)
        
        # Save public key
        pem_public = public_key.public_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PublicFormat.SubjectPublicKeyInfo
        )
        with open("backend/app/rsa_public.pem", "wb") as f:
            f.write(pem_public)
        
        print("RSA keys generated")
    
    yield


app = FastAPI(
    title="Facial Recognition Authentication System",
    description="Production-ready facial recognition with liveness and deepfake detection",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate limiting
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Security
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/authenticate")


# ============== Helper Functions ==============

def hash_password(password: str) -> str:
    """Hash password using bcrypt."""
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify password against hash."""
    return pwd_context.verify(plain_password, hashed_password)


def create_jwt_token(user_id: int, username: str) -> str:
    """Create JWT token for authenticated user."""
    expire = datetime.utcnow() + timedelta(minutes=JWT_EXPIRE_MINUTES)
    
    payload = {
        "sub": str(user_id),
        "username": username,
        "exp": expire,
        "iat": datetime.utcnow()
    }
    
    # Load RSA private key
    try:
        with open("backend/app/rsa_private.pem", "rb") as f:
            private_key = f.read()
        
        token = jwt.encode(payload, private_key, algorithm=JWT_ALGORITHM)
    except Exception as e:
        # Fallback to HS256 if RSA not available
        token = jwt.encode(payload, JWT_SECRET_KEY, algorithm="HS256")
    
    return token


def decode_jwt_token(token: str) -> Optional[dict]:
    """Decode and verify JWT token."""
    try:
        # Try RS256 first
        try:
            with open("backend/app/rsa_public.pem", "rb") as f:
                public_key = f.read()
            
            payload = jwt.decode(token, public_key, algorithms=[JWT_ALGORITHM])
        except:
            # Fallback to HS256
            payload = jwt.decode(token, JWT_SECRET_KEY, algorithms=["HS256"])
        
        return payload
    except Exception as e:
        return None


def extract_frames_from_video(video_bytes: bytes, num_frames: int = 5) -> List[np.ndarray]:
    """Extract evenly spaced frames from video."""
    frames = []
    
    # Write to temp file
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(video_bytes)
        temp_path = f.name
    
    try:
        cap = cv2.VideoCapture(temp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        if total_frames < num_frames:
            num_frames = total_frames
        
        # Extract evenly spaced frames
        frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
        
        cap.release()
    finally:
        os.unlink(temp_path)
    
    return frames


def image_to_frame(image_bytes: bytes) -> np.ndarray:
    """Convert image bytes to OpenCV frame."""
    image = Image.open(io.BytesIO(image_bytes))
    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    return frame


async def get_current_user(token: str = Depends(oauth2_scheme), 
                           db: Session = Depends(get_db)) -> Optional[User]:
    """Get current user from JWT token."""
    payload = decode_jwt_token(token)
    if payload is None:
        return None
    
    user_id = int(payload.get("sub"))
    user = get_user_by_id(db, user_id)
    return user


# ============== API Endpoints ==============

@app.post("/api/v1/register")
@limiter.limit(f"{RATE_LIMIT_PER_MINUTE}/minute")
async def register(
    request: Request,
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    face_video: Optional[UploadFile] = File(None),
    face_images: List[UploadFile] = Form(default=[]),
    db: Session = Depends(get_db)
):
    """
    Register a new user with face biometrics.
    
    Accepts either:
    - face_video: A video file (5s clip) from which 5 frames will be extracted
    - face_images: Multiple JPEG images (at least 3)
    """
    # Check if user already exists
    existing_user = get_user_by_username(db, username)
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Username already registered"
        )
    
    # Extract frames from video or images
    frames = []
    
    if face_video:
        video_bytes = await face_video.read()
        frames = extract_frames_from_video(video_bytes, num_frames=5)
    elif face_images:
        for img_file in face_images:
            img_bytes = await img_file.read()
            frame = image_to_frame(img_bytes)
            frames.append(frame)
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Either face_video or face_images must be provided"
        )
    
    if len(frames) < 3:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Need at least 3 valid face frames"
        )
    
    # Create user in database
    password_hash = hash_password(password)
    user = create_user(db, username=username, email=email, password_hash=password_hash)
    
    # Process registration through AI pipeline
    pipeline = get_auth_pipeline()
    result = pipeline.process_registration(frames, user_id=user.id)
    
    if not result["success"]:
        # Clean up user if registration failed
        db.delete(user)
        db.commit()
        
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=result.get("message", "Registration failed")
        )
    
    # Encrypt and store embedding
    crypto = get_crypto()
    # Get the stored embedding from recognizer
    recognizer = pipeline.recognizer
    if user.id in recognizer.embedding_db:
        embedding = recognizer.embedding_db[user.id].tolist()
        embedding_enc = crypto.encrypt(embedding)
        update_user_embedding(db, user, embedding_enc)
    
    return {
        "user_id": user.id,
        "username": username,
        "liveness_score": result["liveness_score"],
        "face_quality": result["face_quality"],
        "status": "registered"
    }


@app.post("/api/v1/authenticate")
@limiter.limit(f"{RATE_LIMIT_PER_MINUTE}/minute")
async def authenticate(
    request: Request,
    username: str = Form(...),
    face_frame: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Authenticate user via facial recognition.
    
    Returns JWT token on success.
    """
    # Get client IP
    ip_address = request.client.host
    
    # Load face frame
    frame_bytes = await face_frame.read()
    frame = image_to_frame(frame_bytes)
    
    # Run authentication pipeline
    pipeline = get_auth_pipeline()
    result = pipeline.process_authentication(
        frame=frame,
        claimed_username=username,
        ip_address=ip_address
    )
    
    # Log the attempt
    user = get_user_by_username(db, username)
    user_id = user.id if user else None
    
    log_auth_attempt(
        db=db,
        user_id=user_id,
        ip_address=ip_address,
        liveness_score=result["scores"].get("liveness_score", 0),
        deepfake_score=result["scores"].get("deepfake_score", 0),
        similarity_score=result["scores"].get("similarity", 0),
        threat_flags=result["threat_flags"],
        decision=result["decision"],
        confidence=result["confidence"],
        failure_reason=result.get("failure_reason")
    )
    
    if result["decision"] == "DENY":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "reason": result.get("failure_reason", "authentication_failed"),
                "threat_flags": result["threat_flags"]
            },
            headers={"WWW-Authenticate": "Bearer"}
        )
    
    # Generate JWT token
    token = create_jwt_token(result["user_id"], username)
    
    return {
        "authenticated": True,
        "user_id": result["user_id"],
        "username": username,
        "confidence": result["confidence"],
        "jwt_token": token,
        "token_type": "bearer",
        "expires_in": JWT_EXPIRE_MINUTES * 60
    }


@app.get("/api/v1/users/{user_id}/history")
async def get_user_history(
    user_id: int,
    limit: int = 10,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Get authentication history for a user.
    Requires authentication.
    """
    if current_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated"
        )
    
    # Users can only view their own history (unless admin)
    if current_user.id != user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to view this user's history"
        )
    
    history = get_user_auth_history(db, user_id, limit)
    
    return {
        "user_id": user_id,
        "auth_attempts": [
            {
                "id": log.id,
                "timestamp": log.timestamp.isoformat(),
                "ip_address": log.ip_address,
                "liveness_score": log.liveness_score,
                "deepfake_score": log.deepfake_score,
                "similarity_score": log.similarity_score,
                "threat_flags": log.threat_flags,
                "decision": log.decision,
                "confidence": log.confidence,
                "failure_reason": log.failure_reason
            }
            for log in history
        ]
    }


@app.get("/api/v1/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat()
    }


@app.get("/api/v1/benchmark")
async def benchmark_models():
    """Run performance benchmark on all models."""
    pipeline = get_auth_pipeline()
    results = pipeline.benchmark_performance(num_iterations=10)
    
    return {
        "benchmark_results": results,
        "timestamp": datetime.utcnow().isoformat()
    }


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Facial Recognition Authentication System",
        "version": "1.0.0",
        "endpoints": [
            "POST /api/v1/register",
            "POST /api/v1/authenticate",
            "GET /api/v1/users/{user_id}/history",
            "GET /api/v1/health",
            "GET /api/v1/benchmark"
        ]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
