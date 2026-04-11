# Database Models

from sqlalchemy import Column, Integer, String, DateTime, Float, Boolean, ForeignKey, Text
from sqlalchemy.orm import relationship, declarative_base
from datetime import datetime

Base = declarative_base()


class User(Base):
    """User table for storing registration information."""
    
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(64), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    password_hash = Column(String(255), nullable=False)
    full_name = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    
    # Encrypted face embedding (stored as base64 string)
    face_embedding_encrypted = Column(Text, nullable=True)
    
    # Relationship to auth logs
    auth_logs = relationship("AuthLog", back_populates="user", cascade="all, delete-orphan")
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "full_name": self.full_name,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "is_active": self.is_active
        }


class AuthLog(Base):
    """Authentication log table - stores only numeric scores and flags, never raw face data."""
    
    __tablename__ = "auth_logs"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    
    # Authentication attempt details
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    success = Column(Boolean, nullable=False)
    
    # Scores (numeric only, no raw biometric data)
    detection_score = Column(Float, nullable=True)
    recognition_similarity = Column(Float, nullable=True)
    liveness_score = Column(Float, nullable=True)
    deepfake_score = Column(Float, nullable=True)
    injection_confidence = Column(Float, nullable=True)
    
    # Threat flags (comma-separated string)
    threat_flags = Column(Text, nullable=True)
    
    # Device/capture metadata (non-biometric)
    capture_mode = Column(String(32), nullable=True)  # 'browser' or 'native'
    device_label = Column(String(255), nullable=True)
    ip_address = Column(String(45), nullable=True)  # IPv6 compatible
    
    # Relationship back to user
    user = relationship("User", back_populates="auth_logs")
    
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "success": self.success,
            "detection_score": self.detection_score,
            "recognition_similarity": self.recognition_similarity,
            "liveness_score": self.liveness_score,
            "deepfake_score": self.deepfake_score,
            "injection_confidence": self.injection_confidence,
            "threat_flags": self.threat_flags.split(",") if self.threat_flags else [],
            "capture_mode": self.capture_mode,
            "device_label": self.device_label
        }
