# Cryptography Utilities

import base64
import hashlib
from typing import Optional
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from passlib.context import CryptContext


# Password hashing context
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    """Hash a password using bcrypt."""
    return pwd_context.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a password against its hash."""
    try:
        return pwd_context.verify(password, password_hash)
    except Exception:
        return False


class AESCipher:
    """
    AES-256-GCM encryption for face embeddings.
    
    Uses 96-bit nonce and 128-bit authentication tag.
    """
    
    def __init__(self, key: bytes):
        """
        Initialize cipher with 32-byte (256-bit) key.
        
        Args:
            key: 32-byte encryption key
        """
        if len(key) != 32:
            raise ValueError("Key must be 32 bytes for AES-256")
        self.key = key
        self.aesgcm = AESGCM(key)
    
    @classmethod
    def from_hex_key(cls, hex_key: str) -> "AESCipher":
        """Create cipher from 64-character hex string."""
        key = bytes.fromhex(hex_key)
        return cls(key)
    
    @classmethod
    def from_env_key(cls, env_key: str) -> "AESCipher":
        """
        Create cipher from environment variable string.
        
        If key is not 32 bytes, derives one using SHA-256.
        """
        if len(env_key) == 64:
            # Already a hex string
            return cls.from_hex_key(env_key)
        elif len(env_key) == 32:
            # Raw bytes as string
            return cls(env_key.encode('utf-8') if isinstance(env_key, str) else env_key)
        else:
            # Derive key using SHA-256
            derived_key = hashlib.sha256(env_key.encode('utf-8')).digest()
            return cls(derived_key)
    
    def encrypt(self, plaintext: bytes, associated_data: Optional[bytes] = None) -> str:
        """
        Encrypt data using AES-GCM.
        
        Args:
            plaintext: Data to encrypt
            associated_data: Optional additional authenticated data
            
        Returns:
            Base64-encoded ciphertext (nonce + tag + ciphertext)
        """
        import os
        nonce = os.urandom(12)  # 96-bit nonce
        
        ciphertext = self.aesgcm.encrypt(
            nonce,
            plaintext,
            associated_data
        )
        
        # Combine nonce + ciphertext (tag is included in ciphertext by pycryptodome)
        combined = nonce + ciphertext
        return base64.b64encode(combined).decode('ascii')
    
    def decrypt(self, ciphertext_b64: str, associated_data: Optional[bytes] = None) -> bytes:
        """
        Decrypt data using AES-GCM.
        
        Args:
            ciphertext_b64: Base64-encoded ciphertext
            associated_data: Optional additional authenticated data
            
        Returns:
            Decrypted plaintext
        """
        combined = base64.b64decode(ciphertext_b64)
        
        # Extract nonce (first 12 bytes)
        nonce = combined[:12]
        ciphertext = combined[12:]
        
        plaintext = self.aesgcm.decrypt(
            nonce,
            ciphertext,
            associated_data
        )
        
        return plaintext


def generate_aes_key() -> str:
    """Generate a random 32-byte AES key as hex string."""
    import os
    return os.urandom(32).hex()


# Global cipher instance (lazy initialization)
_cipher_instance: Optional[AESCipher] = None


def get_cipher(key: Optional[str] = None) -> AESCipher:
    """Get or create global AES cipher instance."""
    global _cipher_instance
    
    if key is not None:
        _cipher_instance = AESCipher.from_env_key(key)
    
    if _cipher_instance is None:
        raise RuntimeError("AES cipher not initialized. Set AES_KEY environment variable.")
    
    return _cipher_instance


def encrypt_embedding(embedding_bytes: bytes, key: str) -> str:
    """Encrypt a face embedding."""
    cipher = AESCipher.from_env_key(key)
    return cipher.encrypt(embedding_bytes)


def decrypt_embedding(encrypted_b64: str, key: str) -> bytes:
    """Decrypt a face embedding."""
    cipher = AESCipher.from_env_key(key)
    return cipher.decrypt(encrypted_b64)
