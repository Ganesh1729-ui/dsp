"""
Layer 1: Face Detection & Alignment using RetinaFace
Fast, accurate face detection with 5-point landmark localization.
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
import onnxruntime as ort


class RetinaFaceDetector:
    """
    RetinaFace detector with MobileNet-0.25 backbone.
    Detects faces and extracts 5 facial landmarks for alignment.
    """
    
    def __init__(self, model_path: str = None, confidence_threshold: float = 0.9):
        self.confidence_threshold = confidence_threshold
        self.input_size = (640, 640)  # RetinaFace input size
        
        # Initialize ONNX runtime session
        if model_path:
            self.session = ort.InferenceSession(
                model_path, 
                providers=['CPUExecutionProvider']
            )
        else:
            # Use insightface's bundled models as fallback
            self._init_insightface_models()
        
        # RetinaFace priors (simplified for common input sizes)
        self.min_sizes = [[16, 32], [64, 128], [256, 512]]
        self.steps = [8, 16, 32]
        self.variance = [0.1, 0.2]
    
    def _init_insightface_models(self):
        """Initialize using insightface's pre-built models."""
        try:
            from insightface.app import FaceAnalysis
            self.app = FaceAnalysis(providers=['CPUExecutionProvider'])
            self.app.prepare(ctx_id=0, det_size=(640, 640))
            self.use_insightface = True
        except Exception as e:
            print(f"Warning: Could not initialize insightface: {e}")
            self.use_insightface = False
    
    def detect_faces(self, image: np.ndarray) -> List[Dict]:
        """
        Detect faces in an image.
        
        Args:
            image: BGR image (H, W, 3)
        
        Returns:
            List of face detections with bbox, landmarks, confidence
        """
        if self.use_insightface:
            return self._detect_with_insightface(image)
        else:
            return self._detect_with_onnx(image)
    
    def _detect_with_insightface(self, image: np.ndarray) -> List[Dict]:
        """Use insightface's optimized detection."""
        faces = self.app.get(image)
        results = []
        
        for face in faces:
            bbox = face.bbox.astype(int)
            confidence = face.det_score
            
            if confidence < self.confidence_threshold:
                continue
            
            # Get landmarks (5 points: left_eye, right_eye, nose, mouth_left, mouth_right)
            landmarks = face.kps.astype(float)
            
            results.append({
                "bbox": bbox,  # [x1, y1, x2, y2]
                "confidence": float(confidence),
                "landmarks": landmarks,  # [[x1,y1], [x2,y2], ...]
                "face_area": (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            })
        
        return results
    
    def _detect_with_onnx(self, image: np.ndarray) -> List[Dict]:
        """Direct ONNX inference (fallback)."""
        # Preprocess
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, self.input_size)
        img_float = img_resized.astype(np.float32)
        img_normalized = (img_float - 127.0) / 128.0
        img_transposed = np.transpose(img_normalized, (2, 0, 1))
        img_batched = np.expand_dims(img_transposed, axis=0)
        
        # Inference
        outputs = self.session.run(None, {"input": img_batched})
        
        # Parse outputs (simplified - full parsing requires anchor generation)
        # This is a placeholder; production would use full RetinaFace post-processing
        results = []
        
        return results
    
    def align_face(self, image: np.ndarray, landmarks: np.ndarray, 
                   output_size: Tuple[int, int] = (112, 112)) -> np.ndarray:
        """
        Align face using similarity transform based on 5 landmarks.
        
        Args:
            image: Original image
            landmarks: 5 facial landmarks [[x1,y1], ..., [x5,y5]]
            output_size: Desired output size
        
        Returns:
            Aligned and cropped face image
        """
        # Standard 112x112 reference landmarks (MTCNN standard)
        src = np.array([
            [30.2946, 51.6963],
            [65.5318, 51.5014],
            [48.0252, 71.7366],
            [33.5493, 92.3655],
            [62.7299, 92.2041]
        ], dtype=np.float32)
        
        # Scale to output size if different from 112
        if output_size[0] != 112:
            scale = output_size[0] / 112.0
            src *= scale
        
        # Compute similarity transform
        M = self._estimate_similarity_transform(landmarks, src)
        
        # Warp image
        aligned = cv2.warpAffine(
            image, M, output_size, 
            borderMode=cv2.BORDER_REFLECT_101
        )
        
        return aligned
    
    def _estimate_similarity_transform(self, src_pts: np.ndarray, 
                                        dst_pts: np.ndarray) -> np.ndarray:
        """
        Estimate 2D similarity transform using Procrustes analysis.
        """
        # Add homogeneous coordinate
        src_homogeneous = np.column_stack([src_pts, np.ones(len(src_pts))])
        dst_homogeneous = np.column_stack([dst_pts, np.ones(len(dst_pts))])
        
        # Solve using least squares
        M, _, _, _ = np.linalg.lstsq(src_homogeneous, dst_homogeneous, rcond=None)
        
        # Convert to affine matrix
        affine_matrix = np.zeros((2, 3), dtype=np.float32)
        affine_matrix[0, :] = M[:, 0]
        affine_matrix[1, :] = M[:, 1]
        
        return affine_matrix
    
    def check_pose_quality(self, landmarks: np.ndarray, 
                           max_yaw: float = 30.0, 
                           max_pitch: float = 20.0) -> Dict:
        """
        Estimate head pose from landmarks and check quality.
        
        Returns:
            Quality metrics and pass/fail decision
        """
        # Simplified pose estimation from landmark ratios
        left_eye = landmarks[0]
        right_eye = landmarks[1]
        nose = landmarks[2]
        mouth_left = landmarks[3]
        mouth_right = landmarks[4]
        
        # Eye distance (for scale normalization)
        eye_dist = np.linalg.norm(left_eye - right_eye)
        
        # Yaw estimation: asymmetry in eye-to-mouth distances
        left_mouth_dist = np.linalg.norm(left_eye - mouth_left)
        right_mouth_dist = np.linalg.norm(right_eye - mouth_right)
        yaw_ratio = abs(left_mouth_dist - right_mouth_dist) / eye_dist
        estimated_yaw = yaw_ratio * 60  # Rough approximation
        
        # Pitch estimation: nose-to-mouth vs eye distance
        nose_mouth_dist = np.linalg.norm(nose - (mouth_left + mouth_right) / 2)
        pitch_ratio = nose_mouth_dist / eye_dist
        estimated_pitch = (pitch_ratio - 1.0) * 40  # Rough approximation
        
        # Roll: eye angle
        eye_angle = np.arctan2(
            right_eye[1] - left_eye[1],
            right_eye[0] - left_eye[0]
        )
        estimated_roll = np.degrees(eye_angle)
        
        passed = (abs(estimated_yaw) <= max_yaw and 
                  abs(estimated_pitch) <= max_pitch)
        
        return {
            "passed": passed,
            "yaw": float(estimated_yaw),
            "pitch": float(estimated_pitch),
            "roll": float(estimated_roll),
            "flags": [] if passed else ["excessive_pose"]
        }
    
    def process_frame(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Complete face processing pipeline: detect → validate → align.
        
        Args:
            frame: Input video frame
        
        Returns:
            Processed face data or None if no valid face found
        """
        # Detect faces
        faces = self.detect_faces(frame)
        
        if not faces:
            return None
        
        # Take best face (highest confidence)
        best_face = max(faces, key=lambda f: f["confidence"])
        
        # Check confidence threshold
        if best_face["confidence"] < self.confidence_threshold:
            return None
        
        # Check face area (reject too-small faces)
        h, w = frame.shape[:2]
        frame_area = h * w
        if best_face["face_area"] < 0.05 * frame_area:  # < 5% of frame
            return None
        
        # Check pose quality
        pose_result = self.check_pose_quality(best_face["landmarks"])
        if not pose_result["passed"]:
            return None
        
        # Align face
        aligned_face = self.align_face(frame, best_face["landmarks"])
        
        return {
            "aligned_face": aligned_face,
            "bbox": best_face["bbox"],
            "landmarks": best_face["landmarks"],
            "confidence": best_face["confidence"],
            "pose": pose_result
        }


# Singleton instance
_detector_instance = None

def get_face_detector() -> RetinaFaceDetector:
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = RetinaFaceDetector()
    return _detector_instance
