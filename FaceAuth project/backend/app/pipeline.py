# Authentication Pipeline

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
import base64

from .models.anti_injection import InjectionResult, probe_browser_capture, probe_native_camera
from .models.detector import DetectionResult, get_detector
from .models.recognizer import RecognitionResult, get_recognizer
from .models.liveness import LivenessResult, get_liveness_detector
from .models.deepfake import DeepfakeResult, get_deepfake_detector


@dataclass
class AuthResult:
    decision: str  # 'approved', 'rejected', 'challenge_required'
    confidence: float
    threat_flags: List[str] = field(default_factory=list)
    scores: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "decision": self.decision,
            "confidence": self.confidence,
            "threat_flags": self.threat_flags,
            "scores": self.scores
        }


class AuthPipeline:
    """
    Authentication pipeline orchestrating all security layers.
    
    Layer 1: Anti-injection / camera attestation
    Layer 2: Face detection and quality gating
    Layer 3: Liveness detection (passive + rPPG + challenge)
    Layer 4: Deepfake detection (spectral + CNN)
    Layer 5: Face recognition
    
    Deny order: injection -> detection -> liveness -> deepfake -> recognition
    """
    
    def __init__(self, config: Any):
        self.config = config
        self.detector = None
        self.recognizer = None
        self.liveness_detector = None
        self.deepfake_detector = None
    
    def _ensure_initialized(self):
        if self.detector is None:
            self.detector = get_detector(
                det_thresh=self.config.DETECTION_CONFIDENCE_THRESHOLD
            )
        if self.recognizer is None:
            self.recognizer = get_recognizer(
                similarity_threshold=self.config.RECOGNITION_SIMILARITY_THRESHOLD
            )
        if self.liveness_detector is None:
            self.liveness_detector = get_liveness_detector(
                cnn_path=self.config.LIVENESS_CNN_PATH,
                passive_thresh=self.config.LIVENESS_PASSIVE_THRESHOLD,
                rppg_thresh=self.config.LIVENESS_RPPG_THRESHOLD,
                challenge_thresh=self.config.LIVENESS_CHALLENGE_THRESHOLD,
                fusion_thresh=self.config.LIVENESS_FUSION_THRESHOLD
            )
        if self.deepfake_detector is None:
            self.deepfake_detector = get_deepfake_detector(
                cnn_path=self.config.DEEPFAKE_CNN_PATH,
                spectral_thresh=self.config.DEEPFAKE_SPECTRAL_THRESHOLD,
                cnn_thresh=self.config.DEEPFAKE_CNN_THRESHOLD,
                fusion_thresh=self.config.DEEPFAKE_FUSION_THRESHOLD
            )
    
    def _check_pose_quality(self, detection: DetectionResult) -> Tuple[bool, List[str]]:
        """Check face pose against thresholds."""
        flags = []
        pose = detection.pose
        
        if abs(pose.get("yaw", 0)) > self.config.POSE_YAW_THRESHOLD:
            flags.append(f"pose_yaw_exceeded:{abs(pose.get('yaw', 0)):.1f}")
        if abs(pose.get("pitch", 0)) > self.config.POSE_PITCH_THRESHOLD:
            flags.append(f"pose_pitch_exceeded:{abs(pose.get('pitch', 0)):.1f}")
        if abs(pose.get("roll", 0)) > self.config.POSE_ROLL_THRESHOLD:
            flags.append(f"pose_roll_exceeded:{abs(pose.get('roll', 0)):.1f}")
        
        passed = len(flags) == 0
        return passed, flags
    
    def process_authentication(
        self,
        frames: List[np.ndarray],
        timestamps: List[float],
        device_label: str,
        device_id_hash: str,
        capture_mode: str = "browser",
        username: Optional[str] = None,
        landmarks_list: Optional[List[List[List[float]]]] = None
    ) -> AuthResult:
        """
        Process authentication request through all layers.
        
        Args:
            frames: List of captured frames
            timestamps: Frame timestamps
            device_label: Camera device label
            device_id_hash: Hashed device ID
            capture_mode: 'browser' or 'native'
            username: Username for recognition (optional)
            landmarks_list: Facial landmarks per frame (optional)
            
        Returns:
            AuthResult with decision and scores
        """
        self._ensure_initialized()
        
        threat_flags = []
        scores = {}
        
        # ===== LAYER 1: Anti-Injection =====
        if capture_mode == "browser":
            injection_result = probe_browser_capture(
                frames, timestamps, device_label, device_id_hash
            )
        else:
            # Native capture would use probe_native_camera
            injection_result = probe_browser_capture(
                frames, timestamps, device_label, device_id_hash
            )
            # In production: probe_native_camera(device_label, list(zip(frames, timestamps)))
        
        if not injection_result.is_real_camera:
            threat_flags.extend(injection_result.flags)
            return AuthResult(
                decision="rejected",
                confidence=injection_result.confidence,
                threat_flags=threat_flags,
                scores={"injection_confidence": injection_result.confidence}
            )
        
        scores["injection_confidence"] = injection_result.confidence
        
        # ===== LAYER 2: Face Detection =====
        if len(frames) == 0:
            return AuthResult(
                decision="rejected",
                confidence=0.0,
                threat_flags=["no_frames_provided"],
                scores=scores
            )
        
        # Use primary frame for detection
        primary_frame = frames[0]
        detections = self.detector.detect(primary_frame, max_num=2)
        
        if len(detections) == 0:
            return AuthResult(
                decision="rejected",
                confidence=0.0,
                threat_flags=["no_face_detected"],
                scores=scores
            )
        
        if len(detections) > 1:
            return AuthResult(
                decision="rejected",
                confidence=0.0,
                threat_flags=["multiple_faces_detected"],
                scores=scores
            )
        
        detection = detections[0]
        scores["detection_score"] = detection.confidence
        
        # Check detection confidence
        if detection.confidence < self.config.DETECTION_CONFIDENCE_THRESHOLD:
            return AuthResult(
                decision="rejected",
                confidence=detection.confidence,
                threat_flags=["low_detection_confidence"],
                scores=scores
            )
        
        # Check pose quality
        pose_passed, pose_flags = self._check_pose_quality(detection)
        if not pose_passed:
            threat_flags.extend(pose_flags)
            return AuthResult(
                decision="rejected",
                confidence=detection.confidence,
                threat_flags=threat_flags,
                scores=scores
            )
        
        # Get aligned face for downstream processing
        aligned_face = detection.aligned_face
        if aligned_face is None:
            # Extract from bbox if not provided
            x1, y1, x2, y2 = detection.bbox
            if primary_frame.ndim == 3:
                aligned_face = primary_frame[y1:y2, x1:x2].copy()
            else:
                aligned_face = primary_frame[y1:y2, x1:x2].copy()
        
        # ===== LAYER 3: Liveness Detection =====
        liveness_result = self.liveness_detector.detect(
            frames, landmarks_list, fps=30.0
        )
        
        scores["liveness_score"] = liveness_result.confidence
        scores["liveness_passive"] = liveness_result.passive_score
        scores["liveness_rppg"] = liveness_result.rppg_score
        scores["liveness_challenge"] = liveness_result.challenge_score
        
        if not liveness_result.is_live:
            threat_flags.extend(liveness_result.flags)
            return AuthResult(
                decision="rejected",
                confidence=liveness_result.confidence,
                threat_flags=threat_flags,
                scores=scores
            )
        
        # ===== LAYER 4: Deepfake Detection =====
        deepfake_result = self.deepfake_detector.detect(aligned_face)
        
        scores["deepfake_score"] = deepfake_result.confidence
        scores["deepfake_spectral"] = deepfake_result.spectral_score
        scores["deepfake_cnn"] = deepfake_result.cnn_score
        
        if deepfake_result.is_deepfake:
            threat_flags.extend(deepfake_result.flags)
            return AuthResult(
                decision="rejected",
                confidence=deepfake_result.confidence,
                threat_flags=threat_flags,
                scores=scores
            )
        
        # ===== LAYER 5: Face Recognition =====
        if username is not None:
            recognition_result = self.recognizer.recognize(aligned_face)
            scores["recognition_similarity"] = recognition_result.similarity
            
            if not recognition_result.is_match:
                threat_flags.append("face_mismatch")
                return AuthResult(
                    decision="rejected",
                    confidence=recognition_result.similarity,
                    threat_flags=threat_flags,
                    scores=scores
                )
            
            # Verify recognized user matches requested username
            if recognition_result.user_id != username:
                threat_flags.append("user_identity_mismatch")
                return AuthResult(
                    decision="rejected",
                    confidence=recognition_result.similarity,
                    threat_flags=threat_flags,
                    scores=scores
                )
        else:
            scores["recognition_similarity"] = 0.0
        
        # ===== FINAL DECISION =====
        # Compute overall confidence
        overall_confidence = np.mean([
            scores.get("injection_confidence", 0),
            scores.get("detection_score", 0),
            scores.get("liveness_score", 0),
            1.0 - scores.get("deepfake_score", 0),  # Invert deepfake score
            scores.get("recognition_similarity", 0) if username else 0.5
        ])
        
        if overall_confidence >= self.config.AUTH_DECISION_THRESHOLD:
            decision = "approved"
        else:
            decision = "rejected"
            threat_flags.append("low_overall_confidence")
        
        return AuthResult(
            decision=decision,
            confidence=overall_confidence,
            threat_flags=threat_flags,
            scores=scores
        )
    
    def process_enrollment(
        self,
        frames: List[np.ndarray],
        user_id: str
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Process user enrollment with multiple frames.
        
        Args:
            frames: List of face frames (ideally 5)
            user_id: User identifier
            
        Returns:
            Tuple of (success, info dict)
        """
        self._ensure_initialized()
        
        if len(frames) < 3:
            return False, {"error": "Insufficient frames (minimum 3)"}
        
        # Quality check on each frame
        valid_frames = []
        for frame in frames:
            detections = self.detector.detect(frame, max_num=1)
            if len(detections) == 1 and detections[0].confidence >= self.config.DETECTION_CONFIDENCE_THRESHOLD:
                if self._check_pose_quality(detections[0])[0]:
                    valid_frames.append(frame)
        
        if len(valid_frames) < 3:
            return False, {
                "error": "Insufficient quality frames",
                "valid_count": len(valid_frames),
                "total_count": len(frames)
            }
        
        # Enroll with valid frames
        success = self.recognizer.enroll(user_id, valid_frames)
        
        if success:
            return True, {
                "enrolled_frames": len(valid_frames),
                "quality_scores": [self.detector.detect(f)[0].confidence for f in valid_frames]
            }
        else:
            return False, {"error": "Enrollment failed"}
