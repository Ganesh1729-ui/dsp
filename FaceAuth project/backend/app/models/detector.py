# Face Detector Module

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np


@dataclass
class DetectionResult:
    bbox: List[int]  # [x1, y1, x2, y2]
    landmarks: List[List[float]]  # 5 landmarks [[x,y], ...]
    pose: Dict[str, float]  # {yaw, pitch, roll}
    confidence: float
    aligned_face: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox": self.bbox,
            "landmarks": self.landmarks,
            "pose": self.pose,
            "confidence": self.confidence
        }


class FaceDetector:
    """
    Face detector wrapper using insightface.
    
    Uses RetinaFace or SCRFD detector with 5-landmark detection.
    Performs 112x112 similarity alignment for recognition input.
    """
    
    def __init__(self, model_name: str = "buffalo_l", det_thresh: float = 0.5):
        self.model_name = model_name
        self.det_thresh = det_thresh
        self.model = None
        self._initialized = False
    
    def _ensure_initialized(self):
        if not self._initialized:
            try:
                from insightface.app import FaceAnalysis
                self.model = FaceAnalysis(name=self.model_name, providers=['CPUExecutionProvider'])
                self.model.prepare(ctx_id=0, det_size=(640, 640), det_thresh=self.det_thresh)
                self._initialized = True
            except Exception as e:
                raise RuntimeError(f"Failed to initialize face detector: {e}")
    
    def detect(self, image: np.ndarray, max_num: int = 1) -> List[DetectionResult]:
        """
        Detect faces in an image.
        
        Args:
            image: BGR or RGB image as numpy array
            max_num: Maximum number of faces to detect
            
        Returns:
            List of DetectionResult objects
        """
        self._ensure_initialized()
        
        # Ensure BGR format for insightface
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:  # RGBA
            image = image[:, :, :3]
        
        faces = self.model.get(image, max_num=max_num)
        
        results = []
        for face in faces:
            bbox = face.bbox.astype(int).tolist()
            landmarks = face.kps.tolist()  # 5 landmarks
            pose = {
                "yaw": float(face.pose[0]) if hasattr(face, 'pose') and len(face.pose) > 0 else 0.0,
                "pitch": float(face.pose[1]) if hasattr(face, 'pose') and len(face.pose) > 1 else 0.0,
                "roll": float(face.pose[2]) if hasattr(face, 'pose') and len(face.pose) > 2 else 0.0
            }
            
            # Extract aligned face (112x112)
            aligned_face = None
            if hasattr(face, 'normed_embedding') and face.normed_embedding is not None:
                # insightface already provides aligned crop via face.crop_face
                if hasattr(face, 'crop_face'):
                    aligned_face = face.crop_face
                else:
                    # Fallback: use bbox to extract and resize
                    x1, y1, x2, y2 = bbox
                    aligned_face = image[y1:y2, x1:x2]
                    if aligned_face.size > 0:
                        import cv2
                        aligned_face = cv2.resize(aligned_face, (112, 112))
            
            results.append(DetectionResult(
                bbox=bbox,
                landmarks=landmarks,
                pose=pose,
                confidence=float(face.det_score),
                aligned_face=aligned_face
            ))
        
        return results
    
    def detect_single(self, image: np.ndarray) -> Optional[DetectionResult]:
        """Detect a single face, returning None if no face or multiple faces."""
        results = self.detect(image, max_num=2)
        if len(results) == 1:
            return results[0]
        return None
    
    def check_pose_quality(self, detection: DetectionResult, 
                          yaw_thresh: float = 30.0,
                          pitch_thresh: float = 20.0,
                          roll_thresh: float = 20.0) -> bool:
        """Check if face pose is within acceptable thresholds."""
        pose = detection.pose
        return (abs(pose.get("yaw", 0)) <= yaw_thresh and
                abs(pose.get("pitch", 0)) <= pitch_thresh and
                abs(pose.get("roll", 0)) <= roll_thresh)


# Global detector instance (lazy initialization)
_detector_instance: Optional[FaceDetector] = None


def get_detector(model_name: str = "buffalo_l", det_thresh: float = 0.5) -> FaceDetector:
    """Get or create global detector instance."""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = FaceDetector(model_name=model_name, det_thresh=det_thresh)
    return _detector_instance
