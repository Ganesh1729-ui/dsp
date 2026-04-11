"""
Database CRUD operations.
"""
from sqlalchemy import create_engine, desc
from sqlalchemy.orm import sessionmaker
from typing import Optional, List
from datetime import datetime

from app.db.models import Base, User, AuthLog
from app.config import DATABASE_URL


# Database setup
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Initialize database tables."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """Dependency for FastAPI to get DB session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# User CRUD
def create_user(db, username: str, email: str, password_hash: str, embedding_enc: str = None):
    """Create a new user."""
    user = User(
        username=username,
        email=email,
        password_hash=password_hash,
        embedding_enc=embedding_enc
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def get_user_by_username(db, username: str) -> Optional[User]:
    """Get user by username."""
    return db.query(User).filter(User.username == username).first()


def get_user_by_id(db, user_id: int) -> Optional[User]:
    """Get user by ID."""
    return db.query(User).filter(User.id == user_id).first()


def update_user_embedding(db, user: User, embedding_enc: str):
    """Update user's face embedding."""
    user.embedding_enc = embedding_enc
    db.commit()
    db.refresh(user)
    return user


# Auth Log CRUD
def log_auth_attempt(
    db,
    user_id: Optional[int],
    ip_address: str,
    liveness_score: float,
    deepfake_score: float,
    similarity_score: float,
    threat_flags: list,
    decision: str,
    confidence: float,
    failure_reason: str = None
):
    """Log an authentication attempt."""
    auth_log = AuthLog(
        user_id=user_id,
        ip_address=ip_address,
        liveness_score=liveness_score,
        deepfake_score=deepfake_score,
        similarity_score=similarity_score,
        threat_flags=threat_flags,
        decision=decision,
        confidence=confidence,
        failure_reason=failure_reason
    )
    db.add(auth_log)
    db.commit()
    db.refresh(auth_log)
    return auth_log


def get_user_auth_history(db, user_id: int, limit: int = 10) -> List[AuthLog]:
    """Get last N auth attempts for a user."""
    return db.query(AuthLog).filter(
        AuthLog.user_id == user_id
    ).order_by(
        desc(AuthLog.timestamp)
    ).limit(limit).all()
