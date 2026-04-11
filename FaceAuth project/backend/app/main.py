# FastAPI Main Application

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from typing import List, Optional
import numpy as np
from PIL import Image
import io
import base64
from datetime import datetime

from .config import settings
from .db.models import Base
from .db.crud import Database, UserCRUD, AuthLogCRUD
from .db.crypto import hash_password, verify_password, encrypt_embedding, get_cipher
from .pipeline import AuthPipeline, AuthResult


# Initialize rate limiter
limiter = Limiter(key_func=get_remote_address)

# Create FastAPI app
app = FastAPI(
    title="FaceAuth API",
    description="Secure face authentication with liveness and deepfake detection",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add rate limiter middleware
app.state.limiter = limiter
app.add_exception_handler(429, _rate_limit_exceeded_handler)

# Initialize database
db = Database(settings.DATABASE_URL)
auth_pipeline = AuthPipeline(settings)


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Load image from bytes to numpy array."""
    image = Image.open(io.BytesIO(image_bytes))
    return np.array(image)


async def get_db_session():
    """Dependency for database session."""
    async for session in db.get_session():
        yield session


@app.on_event("startup")
async def startup_event():
    """Initialize database on startup."""
    await db.create_tables()
    
    # Initialize cipher if key is provided
    if settings.AES_KEY:
        get_cipher(settings.AES_KEY)


@app.post("/api/v1/register")
@limiter.limit(f"{settings.RATE_LIMIT_PER_MINUTE}/minute")
async def register(
    request: Request,
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    full_name: Optional[str] = Form(None),
    frames: List[UploadFile] = File(None),
    face_video: Optional[UploadFile] = File(None),
    capture_mode: str = Form("browser"),
    device_label: str = Form(""),
    device_id_hash: str = Form("")
):
    """
    Register a new user with face enrollment.
    
    Accepts 5 JPEG frames OR a video clip.
    Returns user_id, liveness_score, face_quality, status, threat_flags, scores.
    """
    async for session in db.get_session():
        # Check if user already exists
        existing = await UserCRUD.get_by_username(session, username)
        if existing:
            raise HTTPException(status_code=400, detail="Username already exists")
        
        existing_email = await UserCRUD.get_by_email(session, email)
        if existing_email:
            raise HTTPException(status_code=400, detail="Email already registered")
        
        # Process uploaded frames
        frame_images = []
        timestamps = []
        
        if frames:
            if len(frames) < 3:
                raise HTTPException(
                    status_code=400,
                    detail=f"Minimum 3 frames required, got {len(frames)}"
                )
            
            for i, frame_file in enumerate(frames):
                content = await frame_file.read()
                img = load_image_from_bytes(content)
                frame_images.append(img)
                timestamps.append(datetime.utcnow().timestamp())
        
        elif face_video:
            # Process video - extract frames
            # In production, use OpenCV or similar to extract frames
            raise HTTPException(
                status_code=400,
                detail="Video upload not yet implemented. Use frames[] instead."
            )
        
        else:
            raise HTTPException(
                status_code=400,
                detail="Either frames[] or face_video must be provided"
            )
        
        # Run authentication pipeline (without recognition since user doesn't exist yet)
        auth_result = auth_pipeline.process_authentication(
            frames=frame_images,
            timestamps=timestamps,
            device_label=device_label,
            device_id_hash=device_id_hash,
            capture_mode=capture_mode,
            username=None  # No recognition for registration
        )
        
        # Check if registration should proceed
        if auth_result.decision == "rejected":
            # Log failed registration attempt
            await AuthLogCRUD.create(
                session=session,
                user_id=None,
                success=False,
                detection_score=auth_result.scores.get("detection_score"),
                liveness_score=auth_result.scores.get("liveness_score"),
                deepfake_score=auth_result.scores.get("deepfake_score"),
                injection_confidence=auth_result.scores.get("injection_confidence"),
                threat_flags=auth_result.threat_flags,
                capture_mode=capture_mode,
                device_label=device_label,
                ip_address=request.client.host
            )
            
            raise HTTPException(
                status_code=400,
                detail={
                    "status": "rejected",
                    "threat_flags": auth_result.threat_flags,
                    "scores": auth_result.scores
                }
            )
        
        # Create user account
        password_hash = hash_password(password)
        user = await UserCRUD.create(
            session=session,
            username=username,
            email=email,
            password_hash=password_hash,
            full_name=full_name
        )
        
        # Enroll face embeddings
        enrollment_success, enrollment_info = auth_pipeline.process_enrollment(
            frames=frame_images,
            user_id=str(user.id)
        )
        
        if enrollment_success:
            # Encrypt and store embedding (in production, store the actual embedding vector)
            # For now, we just mark that enrollment succeeded
            pass
        
        # Log successful registration
        await AuthLogCRUD.create(
            session=session,
            user_id=user.id,
            success=True,
            detection_score=auth_result.scores.get("detection_score"),
            liveness_score=auth_result.scores.get("liveness_score"),
            deepfake_score=auth_result.scores.get("deepfake_score"),
            injection_confidence=auth_result.scores.get("injection_confidence"),
            threat_flags=auth_result.threat_flags,
            capture_mode=capture_mode,
            device_label=device_label,
            ip_address=request.client.host
        )
        
        return {
            "user_id": user.id,
            "liveness_score": auth_result.scores.get("liveness_score", 0),
            "face_quality": auth_result.scores.get("detection_score", 0),
            "status": "registered",
            "threat_flags": auth_result.threat_flags,
            "scores": auth_result.scores
        }


@app.post("/api/v1/authenticate")
@limiter.limit(f"{settings.RATE_LIMIT_PER_MINUTE}/minute")
async def authenticate(
    request: Request,
    username: str = Form(...),
    face_frame: Optional[UploadFile] = File(None),
    face_video: Optional[UploadFile] = File(None),
    capture_mode: str = Form("browser"),
    device_label: str = Form(""),
    device_id_hash: str = Form("")
):
    """
    Authenticate a user with face verification.
    
    Accepts single JPEG OR optional 3s clip.
    Returns authenticated, confidence, threat_flags, scores, jwt_token.
    """
    from jose import jwt
    
    async for session in db.get_session():
        # Get user
        user = await UserCRUD.get_by_username(session, username)
        if not user:
            raise HTTPException(status_code=401, detail="User not found")
        
        if not user.is_active:
            raise HTTPException(status_code=401, detail="User account is inactive")
        
        # Process uploaded frame/video
        frame_images = []
        timestamps = []
        
        if face_frame:
            content = await face_frame.read()
            img = load_image_from_bytes(content)
            frame_images.append(img)
            timestamps.append(datetime.utcnow().timestamp())
        
        elif face_video:
            # Process video - extract frames
            raise HTTPException(
                status_code=400,
                detail="Video upload not yet implemented. Use face_frame instead."
            )
        
        else:
            raise HTTPException(
                status_code=400,
                detail="Either face_frame or face_video must be provided"
            )
        
        # Run authentication pipeline
        auth_result = auth_pipeline.process_authentication(
            frames=frame_images,
            timestamps=timestamps,
            device_label=device_label,
            device_id_hash=device_id_hash,
            capture_mode=capture_mode,
            username=username
        )
        
        # Log authentication attempt
        await AuthLogCRUD.create(
            session=session,
            user_id=user.id,
            success=(auth_result.decision == "approved"),
            detection_score=auth_result.scores.get("detection_score"),
            recognition_similarity=auth_result.scores.get("recognition_similarity"),
            liveness_score=auth_result.scores.get("liveness_score"),
            deepfake_score=auth_result.scores.get("deepfake_score"),
            injection_confidence=auth_result.scores.get("injection_confidence"),
            threat_flags=auth_result.threat_flags,
            capture_mode=capture_mode,
            device_label=device_label,
            ip_address=request.client.host
        )
        
        if auth_result.decision != "approved":
            raise HTTPException(
                status_code=401,
                detail={
                    "authenticated": False,
                    "confidence": auth_result.confidence,
                    "threat_flags": auth_result.threat_flags,
                    "scores": auth_result.scores
                }
            )
        
        # Generate JWT token
        from jose import jwk
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.backends import default_backend
        from cryptography.hazmat.primitives.asymmetric import rsa
        
        # In production, load actual RSA keys from settings.JWT_PRIVATE_KEY_PATH
        # For development, we'll use HS256 with a secret (NOT FOR PRODUCTION)
        jwt_secret = "dev-secret-change-in-production"
        
        token_data = {
            "sub": str(user.id),
            "username": user.username,
            "exp": datetime.utcnow().timestamp() + settings.JWT_EXPIRE_MINUTES * 60
        }
        
        jwt_token = jwt.encode(token_data, jwt_secret, algorithm="HS256")
        
        return {
            "authenticated": True,
            "confidence": auth_result.confidence,
            "threat_flags": auth_result.threat_flags,
            "scores": auth_result.scores,
            "jwt_token": jwt_token
        }


@app.get("/api/v1/users/{user_id}/history")
@limiter.limit(f"{settings.RATE_LIMIT_PER_MINUTE}/minute")
async def get_user_history(request: Request, user_id: int):
    """
    Get last 10 authentication attempts for a user.
    
    Returns list of auth log entries with scores and flags.
    """
    async for session in db.get_session():
        # Verify user exists
        user = await UserCRUD.get_by_id(session, user_id)
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        
        # Get last 10 auth logs
        logs = await AuthLogCRUD.get_last_n(session, user_id, n=10)
        
        return {
            "user_id": user_id,
            "history": [log.to_dict() for log in logs]
        }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}
