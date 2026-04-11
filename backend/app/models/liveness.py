"""
Layer 3: Liveness Detection with Biometric Fusion
Combines passive CNN, rPPG blood flow detection, and active challenges.
"""
import cv2
import numpy as np
from typing import List, Dict, Optional, Tuple
from scipy import signal
from scipy.fft import fft, fftfreq


class LivenessDetector:
    """
    Multi-modal liveness detection:
    1. Passive CNN (MobileNetV3-based)
    2. rPPG (remote photoplethysmography for blood flow)
    3. Active challenge (blink, head turn, smile)
    """
    
    def __init__(self, model_path: str = None):
        self.model_path = model_path
        self.cnn_model = None
        self.input_size = (112, 112)
        
        # Initialize CNN if model path provided
        if model_path:
            self._load_cnn_model()
        else:
            # Use heuristic-based detection as fallback
            self.cnn_model = None
        
        # MediaPipe FaceMesh for active challenges
        self.face_mesh = None
        self._init_mediapipe()
    
    def _load_cnn_model(self):
        """Load the trained liveness CNN model."""
        try:
            import onnxruntime as ort
            self.session = ort.InferenceSession(
                self.model_path,
                providers=['CPUExecutionProvider']
            )
        except Exception as e:
            print(f"Warning: Could not load liveness CNN: {e}")
            self.session = None
    
    def _init_mediapipe(self):
        """Initialize MediaPipe FaceMesh."""
        try:
            import mediapipe as mp
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        except Exception as e:
            print(f"Warning: Could not initialize MediaPipe: {e}")
            self.face_mesh = None
    
    def predict_cnn(self, face_crop: np.ndarray) -> float:
        """
        Predict liveness score using CNN.
        
        Args:
            face_crop: 112x112 aligned face image
        
        Returns:
            Liveness score [0, 1]
        """
        if self.session is None:
            # Fallback to heuristic-based detection
            return self._heuristic_liveness(face_crop)
        
        # Preprocess
        img_resized = cv2.resize(face_crop, self.input_size)
        img_float = img_resized.astype(np.float32) / 255.0
        
        # Normalize (ImageNet stats)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_normalized = (img_float - mean) / std
        
        # Transpose for ONNX (NCHW)
        img_transposed = np.transpose(img_normalized, (2, 0, 1))
        img_batched = np.expand_dims(img_transposed, axis=0)
        
        # Inference
        outputs = self.session.run(None, {"input": img_batched})
        score = float(outputs[0][0][0])  # Assuming single output
        
        # Sigmoid if not already applied
        if score < 0 or score > 1:
            score = 1 / (1 + np.exp(-score))
        
        return score
    
    def _heuristic_liveness(self, face_crop: np.ndarray) -> float:
        """
        Heuristic liveness detection when CNN is unavailable.
        Uses texture analysis and frequency domain features.
        """
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        
        # Local Binary Pattern variance (real faces have more texture variation)
        from skimage.feature import local_binary_pattern
        try:
            lbp = local_binary_pattern(gray, P=8, R=1, method='uniform')
            lbp_variance = np.var(lbp)
            lbp_score = min(1.0, lbp_variance / 500.0)
        except:
            lbp_score = 0.5
        
        # Frequency domain analysis (photos show different spectral characteristics)
        fft_result = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft_result)
        magnitude = np.log(np.abs(fft_shift) + 1)
        
        # High frequency content ratio
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2
        low_freq = magnitude[center_h-20:center_h+20, center_w-20:center_w+20].mean()
        high_freq = magnitude.mean()
        freq_ratio = high_freq / (low_freq + 1e-6)
        freq_score = min(1.0, freq_ratio / 3.0)
        
        # Combine heuristics
        score = 0.6 * lbp_score + 0.4 * freq_score
        
        return float(score)
    
    def extract_rppg(self, frames: List[np.ndarray], 
                     landmarks_list: List[np.ndarray]) -> Dict:
        """
        Extract rPPG (blood flow) signal from face video.
        
        Args:
            frames: List of consecutive face frames
            landmarks_list: Corresponding facial landmarks
        
        Returns:
            rPPG analysis result with BPM and signal quality
        """
        if len(frames) < 30:  # Need at least 1 second at 30fps
            return {
                "has_pulse": False,
                "bpm": 0.0,
                "signal_quality": 0.0,
                "flags": ["insufficient_frames"]
            }
        
        # Extract forehead ROI signals
        green_signals = []
        
        for i, (frame, landmarks) in enumerate(zip(frames, landmarks_list)):
            if landmarks is None or len(landmarks) < 5:
                continue
            
            # Define forehead ROI (above eyes, below hairline)
            left_eye = landmarks[0]
            right_eye = landmarks[1]
            
            # Forehead region: above eyes, centered horizontally
            eye_center_x = int((left_eye[0] + right_eye[0]) / 2)
            eye_center_y = int(min(left_eye[1], right_eye[1]))
            
            # Approximate forehead dimensions
            eye_distance = np.linalg.norm(left_eye - right_eye)
            forehead_height = int(eye_distance * 0.5)
            forehead_width = int(eye_distance * 1.5)
            
            # Define ROI corners
            x1 = max(0, eye_center_x - forehead_width // 2)
            y1 = max(0, eye_center_y - forehead_height)
            x2 = min(frame.shape[1], eye_center_x + forehead_width // 2)
            y2 = max(0, eye_center_y)
            
            if x2 <= x1 or y2 <= y1:
                continue
            
            # Extract ROI and compute mean green channel
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                continue
            
            mean_green = np.mean(roi[:, :, 1])  # Green channel
            green_signals.append(mean_green)
        
        if len(green_signals) < 30:
            return {
                "has_pulse": False,
                "bpm": 0.0,
                "signal_quality": 0.0,
                "flags": ["insufficient_roi_detections"]
            }
        
        # Convert to numpy array and detrend
        signal_data = np.array(green_signals)
        signal_detrended = signal.detrend(signal_data)
        
        # Bandpass filter (0.75-3.0 Hz = 45-180 BPM)
        fs = 30.0  # Assumed frame rate
        nyquist = fs / 2
        lowcut = 0.75 / nyquist
        highcut = 3.0 / nyquist
        
        try:
            b, a = signal.butter(4, [lowcut, highcut], btype='band')
            filtered_signal = signal.filtfilt(b, a, signal_detrended)
        except:
            return {
                "has_pulse": False,
                "bpm": 0.0,
                "signal_quality": 0.0,
                "flags": ["filter_error"]
            }
        
        # FFT to find dominant frequency
        n = len(filtered_signal)
        freqs = fftfreq(n, 1/fs)
        fft_magnitude = np.abs(fft(filtered_signal))
        
        # Only consider positive frequencies in heart rate range
        positive_mask = (freqs > 0.75) & (freqs < 3.0)
        if not np.any(positive_mask):
            return {
                "has_pulse": False,
                "bpm": 0.0,
                "signal_quality": 0.0,
                "flags": ["no_valid_frequency"]
            }
        
        # Find peak frequency
        peak_idx = np.argmax(fft_magnitude[positive_mask])
        valid_freqs = freqs[positive_mask]
        peak_freq = valid_freqs[peak_idx]
        
        # Convert to BPM
        bpm = peak_freq * 60
        
        # Signal quality: ratio of peak to mean magnitude
        peak_magnitude = fft_magnitude[positive_mask][peak_idx]
        mean_magnitude = np.mean(fft_magnitude[positive_mask])
        signal_quality = peak_magnitude / (mean_magnitude + 1e-6)
        
        # Normalize signal quality to [0, 1]
        signal_quality = min(1.0, signal_quality / 5.0)
        
        has_pulse = signal_quality > 0.5 and 45 <= bpm <= 180
        
        return {
            "has_pulse": has_pulse,
            "bpm": float(bpm),
            "signal_quality": float(signal_quality),
            "flags": [] if has_pulse else ["weak_pulse_signal"]
        }
    
    def check_active_challenge(self, frames: List[np.ndarray], 
                                challenge_type: str = "blink") -> Dict:
        """
        Check if user passed an active liveness challenge.
        
        Args:
            frames: Video frames
            challenge_type: "blink", "head_turn", or "smile"
        
        Returns:
            Challenge result
        """
        if self.face_mesh is None:
            return {
                "passed": False,
                "confidence": 0.0,
                "flags": ["mediapipe_unavailable"]
            }
        
        results = []
        
        for frame in frames:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mesh_result = self.face_mesh.process(rgb_frame)
            
            if mesh_result.multi_face_landmarks is None:
                continue
            
            landmarks = mesh_result.multi_face_landmarks[0].landmark
            landmark_array = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
            
            if challenge_type == "blink":
                result = self._check_blink(landmark_array)
            elif challenge_type == "head_turn":
                result = self._check_head_turn(landmark_array)
            elif challenge_type == "smile":
                result = self._check_smile(landmark_array)
            else:
                result = {"detected": False, "score": 0.0}
            
            results.append(result)
        
        if not results:
            return {
                "passed": False,
                "confidence": 0.0,
                "flags": ["no_face_detected"]
            }
        
        # Aggregate results
        if challenge_type == "blink":
            # Blink: need at least one frame with EAR < 0.2
            passed = any(r.get("detected", False) for r in results)
            confidence = max(r.get("score", 0.0) for r in results)
        else:
            passed = any(r.get("detected", False) for r in results)
            confidence = np.mean([r.get("score", 0.0) for r in results])
        
        return {
            "passed": passed,
            "confidence": float(confidence),
            "challenge_type": challenge_type,
            "flags": [] if passed else ["challenge_not_completed"]
        }
    
    def _check_blink(self, landmarks: np.ndarray) -> Dict:
        """
        Check for blink using Eye Aspect Ratio (EAR).
        EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
        """
        # MediaPipe landmark indices for left eye
        left_eye_indices = [33, 160, 159, 158, 157, 173]
        right_eye_indices = [362, 385, 386, 387, 388, 466]
        
        def calculate_ear(eye_landmarks):
            # Vertical distances
            v1 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
            v2 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
            # Horizontal distance
            h = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
            
            ear = (v1 + v2) / (2 * h + 1e-6)
            return ear
        
        left_ear = calculate_ear(landmarks[left_eye_indices])
        right_ear = calculate_ear(landmarks[right_eye_indices])
        avg_ear = (left_ear + right_ear) / 2
        
        # Blink threshold: EAR < 0.2 indicates closed eyes
        detected = avg_ear < 0.2
        
        return {
            "detected": detected,
            "ear": float(avg_ear),
            "score": 1.0 - min(1.0, avg_ear / 0.3)  # Higher score for lower EAR
        }
    
    def _check_head_turn(self, landmarks: np.ndarray) -> Dict:
        """Check for head turn (yaw movement)."""
        # Simplified: check nose tip x-position relative to face center
        nose_tip = landmarks[1]  # Index 1 is nose tip in MediaPipe
        face_center_x = 0.5  # Normalized coordinate
        
        # Significant turn if nose is off-center by > 20%
        offset = abs(nose_tip[0] - face_center_x)
        detected = offset > 0.2
        
        return {
            "detected": detected,
            "offset": float(offset),
            "score": min(1.0, offset / 0.3)
        }
    
    def _check_smile(self, landmarks: np.ndarray) -> Dict:
        """Check for smile using mouth corner positions."""
        # Mouth corner indices
        left_corner = landmarks[61]
        right_corner = landmarks[291]
        top_lip = landmarks[0]
        bottom_lip = landmarks[17]
        
        # Mouth width vs height ratio increases when smiling
        mouth_width = np.linalg.norm(left_corner[:2] - right_corner[:2])
        mouth_height = np.linalg.norm(top_lip[:2] - bottom_lip[:2])
        
        ratio = mouth_width / (mouth_height + 1e-6)
        
        # Smile typically has higher width/height ratio
        detected = ratio > 2.5
        
        return {
            "detected": detected,
            "ratio": float(ratio),
            "score": min(1.0, ratio / 3.0)
        }
    
    def fuse_scores(self, cnn_score: float, rppg_result: Dict, 
                    challenge_result: Dict = None) -> Dict:
        """
        Fuse multiple liveness signals using late fusion.
        
        Args:
            cnn_score: CNN liveness score [0, 1]
            rppg_result: rPPG analysis result
            challenge_result: Active challenge result (optional)
        
        Returns:
            Fused liveness decision
        """
        # Weight factors
        cnn_weight = 0.5
        rppg_weight = 0.3
        challenge_weight = 0.2
        
        # Calculate weighted score
        scores = [cnn_score * cnn_weight]
        
        if rppg_result.get("has_pulse", False):
            scores.append(rppg_result["signal_quality"] * rppg_weight)
        else:
            scores.append(0.0)
        
        if challenge_result and challenge_result.get("passed", False):
            scores.append(challenge_result["confidence"] * challenge_weight)
        elif challenge_result is None:
            # No challenge performed, redistribute weights
            total_weight = cnn_weight + rppg_weight
            scores = [s / total_weight for s in scores[:2]]
        else:
            scores.append(0.0)
        
        final_score = sum(scores)
        passed = final_score >= 0.80
        
        # Collect all flags
        flags = []
        if not rppg_result.get("has_pulse", False):
            flags.extend(rppg_result.get("flags", []))
        if challenge_result and not challenge_result.get("passed", False):
            flags.extend(challenge_result.get("flags", []))
        
        return {
            "final_score": float(final_score),
            "passed": passed,
            "cnn_score": cnn_score,
            "rppg_has_pulse": rppg_result.get("has_pulse", False),
            "rppg_bpm": rppg_result.get("bpm", 0.0),
            "challenge_passed": challenge_result.get("passed", False) if challenge_result else None,
            "flags": flags
        }
    
    # Alternative: Dempster-Shafer fusion (commented implementation)
    """
    def dempster_shafer_fusion(self, scores: Dict) -> Dict:
        '''
        Alternative fusion using Dempster-Shafer theory.
        Better handles conflicting evidence than simple averaging.
        '''
        # Basic probability assignments for each source
        m_cnn_live = scores['cnn_score']
        m_cnn_unknown = 0.1  # Uncertainty
        
        m_rppg_live = scores['rppg_score'] if scores.get('has_pulse') else 0.0
        m_rppg_unknown = 0.3 if not scores.get('has_pulse') else 0.1
        
        # Combine using Dempster's rule
        conflict = (m_cnn_live * (1 - m_rppg_live)) + ((1 - m_cnn_live) * m_rppg_live)
        
        if conflict < 1.0:
            combined_live = (m_cnn_live * m_rppg_live) / (1 - conflict)
        else:
            combined_live = 0.5
        
        return {
            'belief_live': combined_live,
            'conflict': conflict
        }
    """


# Singleton instance
_liveness_instance = None

def get_liveness_detector() -> LivenessDetector:
    global _liveness_instance
    if _liveness_instance is None:
        _liveness_instance = LivenessDetector()
    return _liveness_instance
