"""
SQLAlchemy ORM models for the authentication system.
"""
from sqlalchemy import Column, Integer, String, Float, DateTime, JSON, ForeignKey, Text
from sqlalchemy.orm import relationship, declarative_base
from datetime import datetime

Base = declarative_base()


class User(Base):
    """User table with encrypted face embedding."""
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(64), unique=True, index=True, nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    embedding_enc = Column(Text, nullable=True)  # AES-256-GCM encrypted embedding
    created_at = Column(DateTime, default=datetime.utcnow)
    
    auth_logs = relationship("AuthLog", back_populates="user")
    
    def __repr__(self):
        return f"<User(id={self.id}, username='{self.username}')>"


class AuthLog(Base):
    """Audit log for authentication attempts."""
    __tablename__ = "auth_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    ip_address = Column(String(45), nullable=True)  # IPv6 compatible
    liveness_score = Column(Float, nullable=True)
    deepfake_score = Column(Float, nullable=True)
    similarity_score = Column(Float, nullable=True)
    threat_flags = Column(JSON, nullable=True)
    decision = Column(String(32), nullable=False)  # GRANT or DENY
    confidence = Column(Float, nullable=True)
    failure_reason = Column(String(64), nullable=True)
    
    user = relationship("User", back_populates="auth_logs")
    
    def __repr__(self):
        return f"<AuthLog(id={self.id}, user_id={self.user_id}, decision='{self.decision}')>"
