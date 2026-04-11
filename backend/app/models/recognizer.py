"""
Layer 2: Face Recognition using ArcFace
Generates 512-d embeddings for face identification.
"""
import numpy as np
from typing import List, Optional, Dict
import faiss


class ArcFaceRecognizer:
    """
    ArcFace face recognition using InsightFace's pretrained models.
    Generates L2-normalized 512-d embeddings.
    """
    
    def __init__(self, model_name: str = "buffalo_l"):
        self.model_name = model_name
        self.app = None
        self.embedding_db = {}  # user_id -> embedding
        self.faiss_index = None
        
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the ArcFace model."""
        try:
            from insightface.app import FaceAnalysis
            self.app = FaceAnalysis(
                name=self.model_name,
                providers=['CPUExecutionProvider']
            )
            self.app.prepare(ctx_id=0, det_size=(112, 112))
            print(f"ArcFace model '{self.model_name}' initialized successfully")
        except Exception as e:
            print(f"Error initializing ArcFace: {e}")
            raise
    
    def get_embedding(self, aligned_face: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract 512-d embedding from an aligned face image.
        
        Args:
            aligned_face: 112x112 aligned face image (BGR)
        
        Returns:
            L2-normalized 512-d embedding or None if detection fails
        """
        if self.app is None:
            return None
        
        try:
            faces = self.app.get(aligned_face)
            
            if not faces:
                return None
            
            # Take first detected face (should be the only one in aligned crop)
            embedding = faces[0].embedding
            
            # L2 normalize
            embedding_norm = embedding / np.linalg.norm(embedding)
            
            return embedding_norm.astype(np.float32)
        
        except Exception as e:
            print(f"Error extracting embedding: {e}")
            return None
    
    def compute_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            emb1, emb2: L2-normalized embeddings
        
        Returns:
            Cosine similarity score [0, 1]
        """
        # For L2-normalized vectors, dot product = cosine similarity
        similarity = np.dot(emb1, emb2)
        
        # Clamp to [0, 1] range
        return float(np.clip(similarity, 0.0, 1.0))
    
    def register_user(self, user_id: int, embeddings: List[np.ndarray]) -> bool:
        """
        Register a new user with multiple face embeddings.
        
        Args:
            user_id: Unique user identifier
            embeddings: List of 512-d embeddings (typically 5 frames)
        
        Returns:
            True if successful
        """
        if not embeddings:
            return False
        
        # Average multiple embeddings for robustness
        avg_embedding = np.mean(embeddings, axis=0)
        
        # Re-normalize after averaging
        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
        
        # Store in memory
        self.embedding_db[user_id] = avg_embedding.astype(np.float32)
        
        # Update FAISS index
        self._rebuild_faiss_index()
        
        return True
    
    def _rebuild_faiss_index(self):
        """Rebuild FAISS index with current embeddings."""
        if not self.embedding_db:
            self.faiss_index = None
            return
        
        # Collect all embeddings
        user_ids = list(self.embedding_db.keys())
        embeddings = np.stack([self.embedding_db[uid] for uid in user_ids])
        
        # Create FAISS index (Inner Product = Cosine Similarity for normalized vectors)
        dimension = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dimension)
        self.faiss_index.add(embeddings)
        
        # Store mapping from index to user_id
        self.index_to_user = {i: uid for i, uid in enumerate(user_ids)}
    
    def identify(self, query_embedding: np.ndarray, 
                 threshold: float = 0.40) -> Dict:
        """
        Identify a face against registered users.
        
        Args:
            query_embedding: 512-d query embedding
            threshold: Minimum similarity threshold
        
        Returns:
            Dict with user_id, similarity, and match status
        """
        if not self.embedding_db:
            return {
                "user_id": None,
                "similarity": 0.0,
                "matched": False,
                "reason": "no_registered_users"
            }
        
        if self.faiss_index is None:
            self._rebuild_faiss_index()
        
        # Search FAISS index
        query_expanded = query_embedding.reshape(1, -1)
        similarities, indices = self.faiss_index.search(query_expanded, k=1)
        
        best_similarity = float(similarities[0][0])
        best_index = int(indices[0][0])
        
        if best_index >= 0 and best_index < len(self.index_to_user):
            best_user_id = self.index_to_user[best_index]
        else:
            best_user_id = None
        
        matched = best_similarity >= threshold
        
        return {
            "user_id": best_user_id,
            "similarity": best_similarity,
            "matched": matched,
            "reason": None if matched else "similarity_below_threshold"
        }
    
    def verify_identity(self, query_embedding: np.ndarray, 
                        claimed_user_id: int,
                        threshold: float = 0.40) -> Dict:
        """
        Verify identity against a specific claimed user.
        
        Args:
            query_embedding: Query embedding
            claimed_user_id: User ID being claimed
            threshold: Similarity threshold
        
        Returns:
            Verification result
        """
        if claimed_user_id not in self.embedding_db:
            return {
                "verified": False,
                "similarity": 0.0,
                "reason": "user_not_found"
            }
        
        stored_embedding = self.embedding_db[claimed_user_id]
        similarity = self.compute_similarity(query_embedding, stored_embedding)
        
        verified = similarity >= threshold
        
        return {
            "verified": verified,
            "similarity": similarity,
            "reason": None if verified else "identity_mismatch"
        }
    
    def export_onnx(self, output_path: str):
        """
        Export model to ONNX format.
        Note: InsightFace models are already ONNX-based.
        This method copies the appropriate model file.
        """
        import os
        import shutil
        
        # InsightFace stores models in ~/.insightface/models/
        # Copy the recognition model to specified path
        home_dir = os.path.expanduser("~")
        source_path = os.path.join(
            home_dir, ".insightface", "models", "buffalo_l", "w600k_r50.onnx"
        )
        
        if os.path.exists(source_path):
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            shutil.copy(source_path, output_path)
            print(f"Model exported to {output_path}")
        else:
            print(f"Source model not found at {source_path}")
    
    def quantize_int8(self, input_path: str, output_path: str):
        """
        Quantize model to INT8 for faster inference.
        Uses ONNX Runtime's quantization tools.
        """
        try:
            from onnxruntime.quantization import quantize_dynamic, QuantType
            
            quantize_dynamic(
                input_path,
                output_path,
                weight_type=QuantType.QUInt8
            )
            print(f"INT8 quantized model saved to {output_path}")
        
        except ImportError:
            print("onnxruntime-quantization not installed. Install with:")
            print("pip install onnxruntime-quantization")
        except Exception as e:
            print(f"Quantization error: {e}")


# Singleton instance
_recognizer_instance = None

def get_face_recognizer() -> ArcFaceRecognizer:
    global _recognizer_instance
    if _recognizer_instance is None:
        _recognizer_instance = ArcFaceRecognizer()
    return _recognizer_instance
