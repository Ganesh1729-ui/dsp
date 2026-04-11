# Face Recognizer Module

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
import numpy as np
import os


@dataclass
class RecognitionResult:
    user_id: Optional[str]
    similarity: float
    is_match: bool
    enrolled_user: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "similarity": self.similarity,
            "is_match": self.is_match,
            "enrolled_user": self.enrolled_user
        }


class FaceRecognizer:
    """
    Face recognizer using ArcFace embeddings via insightface.
    
    Uses buffalo_l model for 512-dim embeddings, cosine similarity,
    FAISS IndexFlatIP for efficient search, and supports enrollment
    with 5-frame averaging.
    """
    
    def __init__(self, 
                 model_name: str = "buffalo_l",
                 similarity_threshold: float = 0.4,
                 index_path: str = "./artifacts/face_index.faiss",
                 embeddings_path: str = "./artifacts/face_embeddings.npy"):
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.index_path = index_path
        self.embeddings_path = embeddings_path
        self.model = None
        self.index = None
        self.embeddings = None
        self.user_ids = []
        self._initialized = False
    
    def _ensure_initialized(self):
        if not self._initialized:
            try:
                from insightface.app import FaceAnalysis
                self.model = FaceAnalysis(name=self.model_name, providers=['CPUExecutionProvider'])
                self.model.prepare(ctx_id=0)
                self._initialized = True
                
                # Load existing index if available
                self._load_index()
            except Exception as e:
                raise RuntimeError(f"Failed to initialize face recognizer: {e}")
    
    def _load_index(self):
        """Load FAISS index and embeddings from disk."""
        import faiss
        
        if os.path.exists(self.index_path) and os.path.exists(self.embeddings_path):
            try:
                self.index = faiss.read_index(self.index_path)
                self.embeddings = np.load(self.embeddings_path)
                
                # Load user IDs mapping
                ids_path = self.embeddings_path.replace('.npy', '_ids.npy')
                if os.path.exists(ids_path):
                    self.user_ids = list(np.load(ids_path, allow_pickle=True))
            except Exception as e:
                print(f"Warning: Could not load existing index: {e}")
                self.index = None
                self.embeddings = None
                self.user_ids = []
    
    def _save_index(self):
        """Save FAISS index and embeddings to disk."""
        import faiss
        
        if self.index is not None and self.embeddings is not None:
            faiss.write_index(self.index, self.index_path)
            np.save(self.embeddings_path, self.embeddings)
            
            # Save user IDs mapping
            ids_path = self.embeddings_path.replace('.npy', '_ids.npy')
            np.save(ids_path, np.array(self.user_ids, dtype=object))
    
    def get_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract ArcFace embedding from a face image.
        
        Args:
            image: Face image (preferably aligned 112x112)
            
        Returns:
            512-dimensional embedding or None if detection fails
        """
        self._ensure_initialized()
        
        # Ensure proper format
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:
            image = image[:, :, :3]
        
        faces = self.model.get(image)
        
        if len(faces) == 0:
            return None
        
        # Return embedding of the first detected face
        face = faces[0]
        if hasattr(face, 'normed_embedding') and face.normed_embedding is not None:
            return face.normed_embedding.reshape(1, -1).astype(np.float32)
        
        return None
    
    def enroll(self, user_id: str, images: List[np.ndarray]) -> bool:
        """
        Enroll a user with multiple face images.
        
        Args:
            user_id: Unique user identifier
            images: List of face images (ideally 5 frames)
            
        Returns:
            True if enrollment successful
        """
        self._ensure_initialized()
        import faiss
        
        # Extract embeddings from all images
        embeddings_list = []
        for img in images:
            emb = self.get_embedding(img)
            if emb is not None:
                embeddings_list.append(emb)
        
        if len(embeddings_list) == 0:
            return False
        
        # Average embeddings for robustness
        avg_embedding = np.mean(embeddings_list, axis=0, keepdims=True)
        # Normalize for cosine similarity (IP with normalized vectors)
        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding, axis=1, keepdims=True)
        
        # Add to index
        if self.index is None:
            dim = avg_embedding.shape[1]
            self.index = faiss.IndexFlatIP(dim)
            self.embeddings = avg_embedding
            self.user_ids = [user_id]
        else:
            self.index.add(avg_embedding)
            self.embeddings = np.vstack([self.embeddings, avg_embedding])
            self.user_ids.append(user_id)
        
        # Persist to disk
        self._save_index()
        return True
    
    def recognize(self, image: np.ndarray) -> RecognitionResult:
        """
        Recognize a face against enrolled users.
        
        Args:
            image: Face image
            
        Returns:
            RecognitionResult with best match
        """
        self._ensure_initialized()
        
        emb = self.get_embedding(image)
        if emb is None:
            return RecognitionResult(
                user_id=None,
                similarity=0.0,
                is_match=False
            )
        
        # Normalize
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        
        if self.index is None or self.index.ntotal == 0:
            return RecognitionResult(
                user_id=None,
                similarity=0.0,
                is_match=False
            )
        
        # Search
        similarities, indices = self.index.search(emb, k=1)
        sim = float(similarities[0][0])
        idx = int(indices[0][0])
        
        is_match = sim >= self.similarity_threshold
        user_id = self.user_ids[idx] if idx < len(self.user_ids) else None
        
        return RecognitionResult(
            user_id=user_id if is_match else None,
            similarity=sim,
            is_match=is_match,
            enrolled_user=user_id
        )
    
    def get_enrolled_count(self) -> int:
        """Get number of enrolled users."""
        self._ensure_initialized()
        return self.index.ntotal if self.index else 0
    
    def export_onnx(self, output_path: str = "./artifacts/recognizer.onnx"):
        """Export model to ONNX format (placeholder for future implementation)."""
        # This would require exporting the insightface model
        # Currently insightface models are already ONNX-based internally
        print(f"ONNX export placeholder: {output_path}")
    
    def export_int8(self, output_path: str = "./artifacts/recognizer_int8.onnx"):
        """Export INT8 quantized model (placeholder for future implementation)."""
        print(f"INT8 export placeholder: {output_path}")


# Global recognizer instance
_recognizer_instance: Optional[FaceRecognizer] = None


def get_recognizer(
    model_name: str = "buffalo_l",
    similarity_threshold: float = 0.4,
    index_path: str = "./artifacts/face_index.faiss",
    embeddings_path: str = "./artifacts/face_embeddings.npy"
) -> FaceRecognizer:
    """Get or create global recognizer instance."""
    global _recognizer_instance
    if _recognizer_instance is None:
        _recognizer_instance = FaceRecognizer(
            model_name=model_name,
            similarity_threshold=similarity_threshold,
            index_path=index_path,
            embeddings_path=embeddings_path
        )
    return _recognizer_instance
