# Database CRUD Operations

from typing import List, Optional, Dict, Any
from datetime import datetime
import asyncio
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy import select, desc

from .models import Base, User, AuthLog


class Database:
    """Async database manager."""
    
    def __init__(self, database_url: str):
        self.engine = create_async_engine(database_url, echo=False)
        self.async_session_maker = async_sessionmaker(
            self.engine, class_=AsyncSession, expire_on_commit=False
        )
    
    async def create_tables(self):
        """Create all tables."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
    
    async def get_session(self) -> AsyncSession:
        """Get database session."""
        async with self.async_session_maker() as session:
            yield session


class UserCRUD:
    """User CRUD operations."""
    
    @staticmethod
    async def create(
        session: AsyncSession,
        username: str,
        email: str,
        password_hash: str,
        full_name: Optional[str] = None
    ) -> User:
        """Create a new user."""
        user = User(
            username=username,
            email=email,
            password_hash=password_hash,
            full_name=full_name
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)
        return user
    
    @staticmethod
    async def get_by_username(session: AsyncSession, username: str) -> Optional[User]:
        """Get user by username."""
        result = await session.execute(
            select(User).where(User.username == username)
        )
        return result.scalar_one_or_none()
    
    @staticmethod
    async def get_by_id(session: AsyncSession, user_id: int) -> Optional[User]:
        """Get user by ID."""
        result = await session.execute(
            select(User).where(User.id == user_id)
        )
        return result.scalar_one_or_none()
    
    @staticmethod
    async def get_by_email(session: AsyncSession, email: str) -> Optional[User]:
        """Get user by email."""
        result = await session.execute(
            select(User).where(User.email == email)
        )
        return result.scalar_one_or_none()
    
    @staticmethod
    async def update_embedding(
        session: AsyncSession,
        user_id: int,
        embedding_encrypted: str
    ) -> bool:
        """Update user's encrypted face embedding."""
        result = await session.execute(
            select(User).where(User.id == user_id)
        )
        user = result.scalar_one_or_none()
        if user:
            user.face_embedding_encrypted = embedding_encrypted
            await session.commit()
            return True
        return False
    
    @staticmethod
    async def get_embedding(session: AsyncSession, user_id: int) -> Optional[str]:
        """Get user's encrypted face embedding."""
        result = await session.execute(
            select(User.face_embedding_encrypted).where(User.id == user_id)
        )
        return result.scalar_one_or_none()


class AuthLogCRUD:
    """Auth log CRUD operations."""
    
    @staticmethod
    async def create(
        session: AsyncSession,
        user_id: Optional[int],
        success: bool,
        detection_score: Optional[float] = None,
        recognition_similarity: Optional[float] = None,
        liveness_score: Optional[float] = None,
        deepfake_score: Optional[float] = None,
        injection_confidence: Optional[float] = None,
        threat_flags: Optional[List[str]] = None,
        capture_mode: Optional[str] = None,
        device_label: Optional[str] = None,
        ip_address: Optional[str] = None
    ) -> AuthLog:
        """Create a new auth log entry."""
        log = AuthLog(
            user_id=user_id,
            success=success,
            detection_score=detection_score,
            recognition_similarity=recognition_similarity,
            liveness_score=liveness_score,
            deepfake_score=deepfake_score,
            injection_confidence=injection_confidence,
            threat_flags=",".join(threat_flags) if threat_flags else None,
            capture_mode=capture_mode,
            device_label=device_label,
            ip_address=ip_address
        )
        session.add(log)
        await session.commit()
        await session.refresh(log)
        return log
    
    @staticmethod
    async def get_last_n(
        session: AsyncSession,
        user_id: int,
        n: int = 10
    ) -> List[AuthLog]:
        """Get last N auth attempts for a user."""
        result = await session.execute(
            select(AuthLog)
            .where(AuthLog.user_id == user_id)
            .order_by(desc(AuthLog.timestamp))
            .limit(n)
        )
        logs = result.scalars().all()
        # Return in chronological order (oldest first)
        return list(reversed(logs))
    
    @staticmethod
    async def get_recent_failures(
        session: AsyncSession,
        user_id: int,
        minutes: int = 5
    ) -> int:
        """Count recent failed attempts for rate limiting."""
        from datetime import timedelta
        cutoff = datetime.utcnow() - timedelta(minutes=minutes)
        result = await session.execute(
            select(AuthLog)
            .where(AuthLog.user_id == user_id)
            .where(AuthLog.success == False)
            .where(AuthLog.timestamp >= cutoff)
        )
        return len(result.scalars().all())
