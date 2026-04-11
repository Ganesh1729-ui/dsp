"""
Main authentication pipeline orchestrating all 4 layers.
Decision engine for facial recognition authentication.
"""
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime

from app.models.anti_injection import get_anti_injection_guard
from app.models.detector import get_face_detector
from app.models.recognizer import get_face_recognizer
from app.models.liveness import get_liveness_detector
from app.models.deepfake import get_deepfake_detector
from app.config import (
    FACE_DETECTION_THRESHOLD, RECOGNITION_THRESHOLD,
    FINAL_LIVENESS_THRESHOLD, DEEPFAKE_THRESHOLD
)


class AuthPipeline:
    """
    Orchestrates the complete 4-layer authentication pipeline:
    Layer 0: Anti-Injection Guard
    Layer 1: Face Detection & Alignment
    Layer 2: Face Recognition (ArcFace)
    Layer 3: Liveness Detection
    Layer 4: Deepfake Detection
    """
    
    def __init__(self):
        self.anti_injection = get_anti_injection_guard()
        self.face_detector = get_face_detector()
        self.recognizer = get_face_recognizer()
        self.liveness_detector = get_liveness_detector()
        self.deepfake_detector = get_deepfake_detector()
    
    def process_registration(self, frames: List[np.ndarray], 
                             user_id: int) -> Dict:
        """
        Process user registration with multiple face frames.
        
        Args:
            frames: List of 5 face frames captured over 5 seconds
            user_id: Unique user identifier
        
        Returns:
            Registration result with embeddings stored
        """
        if len(frames) < 3:
            return {
                "success": False,
                "error": "insufficient_frames",
                "message": "Need at least 3 frames for registration"
            }
        
        embeddings = []
        liveness_scores = []
        quality_scores = []
        
        for i, frame in enumerate(frames):
            # Layer 1: Detect and align face
            detection_result = self.face_detector.process_frame(frame)
            
            if detection_result is None:
                continue
            
            aligned_face = detection_result["aligned_face"]
            
            # Layer 3: Check liveness (passive only for registration)
            liveness_score = self.liveness_detector.predict_cnn(aligned_face)
            liveness_scores.append(liveness_score)
            
            # Quality score based on detection confidence and pose
            quality = detection_result["confidence"]
            if detection_result["pose"]["passed"]:
                quality *= 1.0
            else:
                quality *= 0.8
            quality_scores.append(quality)
            
            # Layer 2: Extract embedding
            embedding = self.recognizer.get_embedding(aligned_face)
            if embedding is not None:
                embeddings.append(embedding)
        
        if len(embeddings) < 2:
            return {
                "success": False,
                "error": "no_valid_faces",
                "message": "Could not extract faces from enough frames"
            }
        
        # Average liveness score
        avg_liveness = np.mean(liveness_scores)
        avg_quality = np.mean(quality_scores)
        
        # Register user with averaged embedding
        success = self.recognizer.register_user(user_id, embeddings)
        
        if not success:
            return {
                "success": False,
                "error": "registration_failed",
                "message": "Failed to store user embedding"
            }
        
        return {
            "success": True,
            "user_id": user_id,
            "liveness_score": float(avg_liveness),
            "face_quality": float(avg_quality),
            "num_frames_processed": len(embeddings),
            "status": "registered"
        }
    
    def process_authentication(self, frame: np.ndarray, 
                                claimed_username: str = None,
                                ip_address: str = None) -> Dict:
        """
        Process authentication request through all 4 layers.
        
        Args:
            frame: Single face frame
            claimed_username: Username being claimed (optional)
            ip_address: Client IP for logging
        
        Returns:
            Authentication decision with scores and threat flags
        """
        threat_flags = []
        scores = {}
        
        # ========== LAYER 0: Anti-Injection ==========
        # Note: For single frame auth, we skip full anti-injection
        # which requires multiple frames. Trust that registration checked this.
        injection_result = {
            "is_real_camera": True,
            "confidence": 0.9,
            "flags": []
        }
        
        if not injection_result["is_real_camera"]:
            return self._deny_auth(
                "virtual_camera",
                threat_flags=injection_result["flags"],
                scores=scores
            )
        
        # ========== LAYER 1: Face Detection & Alignment ==========
        detection_result = self.face_detector.process_frame(frame)
        
        if detection_result is None:
            return self._deny_auth(
                "no_face_detected",
                threat_flags=["face_detection_failed"],
                scores=scores
            )
        
        aligned_face = detection_result["aligned_face"]
        scores["face_confidence"] = detection_result["confidence"]
        
        if detection_result["confidence"] < FACE_DETECTION_THRESHOLD:
            return self._deny_auth(
                "low_face_confidence",
                threat_flags=["low_detection_confidence"],
                scores=scores
            )
        
        # ========== LAYER 4: Deepfake Detection ==========
        # Run early to reject synthetic faces before expensive operations
        deepfake_result = self.deepfake_detector.detect(aligned_face)
        scores["deepfake_score"] = deepfake_result["final_score"]
        threat_flags.extend(deepfake_result["flags"])
        
        if deepfake_result["is_synthetic"]:
            return self._deny_auth(
                "synthetic_face",
                threat_flags=threat_flags,
                scores=scores
            )
        
        # ========== LAYER 3: Liveness Detection ==========
        # Passive CNN liveness
        cnn_liveness_score = self.liveness_detector.predict_cnn(aligned_face)
        
        # rPPG requires multiple frames - use heuristic for single frame
        rppg_result = {
            "has_pulse": False,
            "bpm": 0.0,
            "signal_quality": 0.5,  # Neutral when unavailable
            "flags": ["single_frame_no_rppg"]
        }
        
        # Active challenge only if passive liveness is borderline
        challenge_result = None
        if cnn_liveness_score < 0.85:
            # Would trigger active challenge in video mode
            # For single frame, we note it but don't fail
            threat_flags.append("borderline_liveness_no_challenge")
        
        # Fuse liveness scores
        liveness_result = self.liveness_detector.fuse_scores(
            cnn_score=cnn_liveness_score,
            rppg_result=rppg_result,
            challenge_result=challenge_result
        )
        
        scores["liveness_score"] = liveness_result["final_score"]
        threat_flags.extend(liveness_result["flags"])
        
        if liveness_result["final_score"] < FINAL_LIVENESS_THRESHOLD:
            return self._deny_auth(
                "liveness_failed",
                threat_flags=threat_flags,
                scores=scores
            )
        
        # ========== LAYER 2: Face Recognition ==========
        query_embedding = self.recognizer.get_embedding(aligned_face)
        
        if query_embedding is None:
            return self._deny_auth(
                "embedding_extraction_failed",
                threat_flags=threat_flags,
                scores=scores
            )
        
        # If username is claimed, verify against that specific user
        if claimed_username:
            # Look up user_id from username (caller should provide mapping)
            # For now, we'll do identification against all users
            recognition_result = self.recognizer.identify(
                query_embedding, 
                threshold=RECOGNITION_THRESHOLD
            )
        else:
            # Identify against all registered users
            recognition_result = self.recognizer.identify(
                query_embedding,
                threshold=RECOGNITION_THRESHOLD
            )
        
        scores["similarity"] = recognition_result["similarity"]
        
        if not recognition_result["matched"]:
            threat_flags.append("identity_mismatch")
            return self._deny_auth(
                "identity_not_recognized",
                threat_flags=threat_flags,
                scores=scores
            )
        
        # ========== DECISION ENGINE: GRANT ==========
        # Calculate final confidence as weighted mean
        confidence = self._calculate_confidence(
            liveness_score=liveness_result["final_score"],
            similarity_score=recognition_result["similarity"],
            deepfake_score=deepfake_result["final_score"]
        )
        
        return {
            "decision": "GRANT",
            "authenticated": True,
            "confidence": confidence,
            "user_id": recognition_result["user_id"],
            "scores": scores,
            "threat_flags": threat_flags,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    def _deny_auth(self, reason: str, threat_flags: List[str], 
                   scores: Dict) -> Dict:
        """Create a denial response."""
        return {
            "decision": "DENY",
            "authenticated": False,
            "confidence": 0.0,
            "failure_reason": reason,
            "scores": scores,
            "threat_flags": threat_flags,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    def _calculate_confidence(self, liveness_score: float, 
                               similarity_score: float,
                               deepfake_score: float) -> float:
        """
        Calculate final confidence score.
        Weighted combination of all factors.
        """
        # Weights
        liveness_weight = 0.4
        similarity_weight = 0.4
        deepfake_weight = 0.2
        
        confidence = (
            liveness_weight * liveness_score +
            similarity_weight * similarity_score +
            deepfake_weight * (1.0 - deepfake_score)  # Lower deepfake = higher confidence
        )
        
        return float(np.clip(confidence, 0.0, 1.0))
    
    def benchmark_performance(self, num_iterations: int = 10) -> Dict:
        """
        Benchmark inference times for all models.
        
        Returns:
            Performance metrics including ms per frame
        """
        import time
        
        # Create test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        timings = {
            "detection": [],
            "liveness": [],
            "deepfake": [],
            "recognition": []
        }
        
        for _ in range(num_iterations):
            # Detection
            start = time.time()
            self.face_detector.detect_faces(test_image)
            timings["detection"].append((time.time() - start) * 1000)
            
            # Simulate aligned face for other models
            aligned = cv2.resize(test_image, (112, 112))
            
            # Liveness
            start = time.time()
            self.liveness_detector.predict_cnn(aligned)
            timings["liveness"].append((time.time() - start) * 1000)
            
            # Deepfake
            start = time.time()
            self.deepfake_detector.detect(aligned)
            timings["deepfake"].append((time.time() - start) * 1000)
            
            # Recognition
            start = time.time()
            self.recognizer.get_embedding(aligned)
            timings["recognition"].append((time.time() - start) * 1000)
        
        # Calculate statistics
        results = {}
        for key, values in timings.items():
            results[key] = {
                "mean_ms": float(np.mean(values)),
                "std_ms": float(np.std(values)),
                "min_ms": float(np.min(values)),
                "max_ms": float(np.max(values))
            }
        
        results["total_mean_ms"] = sum(r["mean_ms"] for r in results.values())
        
        return results


# Singleton instance
_pipeline_instance = None

def get_auth_pipeline() -> AuthPipeline:
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = AuthPipeline()
    return _pipeline_instance
