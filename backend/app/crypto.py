"""
AES-256-GCM encryption/decryption for face embeddings.
Secure storage of biometric templates.
"""
import base64
import os
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from app.config import ENCRYPTION_KEY


class EmbeddingCrypto:
    """Encrypts and decrypts 512-d face embeddings using AES-256-GCM."""
    
    def __init__(self, key: str = None):
        self.key = (key or ENCRYPTION_KEY).encode('utf-8')
        # Ensure key is exactly 32 bytes for AES-256
        if len(self.key) < 32:
            self.key = self.key.ljust(32, b'\0')
        elif len(self.key) > 32:
            self.key = self.key[:32]
        self.aesgcm = AESGCM(self.key)
    
    def encrypt(self, embedding: list) -> str:
        """
        Encrypt a 512-d embedding vector.
        Returns base64-encoded ciphertext with nonce prepended.
        """
        import numpy as np
        # Convert to bytes
        embedding_bytes = np.array(embedding, dtype=np.float32).tobytes()
        
        # Generate random nonce (12 bytes for GCM)
        nonce = os.urandom(12)
        
        # Encrypt
        ciphertext = self.aesgcm.encrypt(nonce, embedding_bytes, None)
        
        # Prepend nonce and base64 encode
        encrypted_data = nonce + ciphertext
        return base64.b64encode(encrypted_data).decode('utf-8')
    
    def decrypt(self, encrypted_b64: str) -> list:
        """
        Decrypt a base64-encoded encrypted embedding.
        Returns the original 512-d embedding as a list.
        """
        import numpy as np
        
        # Decode and extract nonce
        encrypted_data = base64.b64decode(encrypted_b64)
        nonce = encrypted_data[:12]
        ciphertext = encrypted_data[12:]
        
        # Decrypt
        plaintext = self.aesgcm.decrypt(nonce, ciphertext, None)
        
        # Convert back to list
        embedding = np.frombuffer(plaintext, dtype=np.float32).tolist()
        return embedding


# Singleton instance
_crypto_instance = None

def get_crypto() -> EmbeddingCrypto:
    global _crypto_instance
    if _crypto_instance is None:
        _crypto_instance = EmbeddingCrypto()
    return _crypto_instance
