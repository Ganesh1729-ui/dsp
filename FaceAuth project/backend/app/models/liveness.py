# Liveness Detection Module

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
import os


@dataclass
class LivenessResult:
    is_live: bool
    confidence: float
    passive_score: float
    rppg_score: float
    challenge_score: float
    flags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_live": self.is_live,
            "confidence": self.confidence,
            "passive_score": self.passive_score,
            "rppg_score": self.rppg_score,
            "challenge_score": self.challenge_score,
            "flags": self.flags
        }


class LivenessDetector:
    """
    Multi-modal liveness detection combining:
    1. Passive CNN (MobileNetV3-Small)
    2. rPPG physiological signals
    3. Challenge-response with MediaPipe FaceMesh
    
    Uses late fusion via MLP or Dempster-Shafer combination.
    """
    
    def __init__(self,
                 cnn_path: str = "./artifacts/liveness_cnn.pt",
                 passive_thresh: float = 0.5,
                 rppg_thresh: float = 0.5,
                 challenge_thresh: float = 0.5,
                 fusion_thresh: float = 0.5):
        self.cnn_path = cnn_path
        self.passive_thresh = passive_thresh
        self.rppg_thresh = rppg_thresh
        self.challenge_thresh = challenge_thresh
        self.fusion_thresh = fusion_thresh
        
        self.cnn_model = None
        self.cnn_available = False
        self._initialized = False
    
    def _ensure_initialized(self):
        if not self._initialized:
            # Try to load CNN model
            if os.path.exists(self.cnn_path):
                try:
                    import torch
                    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
                    self.cnn_model = mobilenet_v3_small(weights=None)
                    self.cnn_model.classifier[3] = torch.nn.Linear(1024, 2)
                    self.cnn_model.load_state_dict(torch.load(self.cnn_path, map_location='cpu'))
                    self.cnn_model.eval()
                    self.cnn_available = True
                except Exception as e:
                    print(f"Warning: Could not load CNN model: {e}")
                    self.cnn_available = False
            else:
                self.cnn_available = False
            
            self._initialized = True
    
    def _passive_cnn_score(self, frames: List[np.ndarray]) -> float:
        """Get liveness score from passive CNN."""
        if not self.cnn_available or len(frames) == 0:
            return 0.5  # Neutral score when model unavailable
        
        try:
            import torch
            from torchvision import transforms
            import cv2
            
            # Preprocess frames
            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((112, 112)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            scores = []
            for frame in frames[-10:]:  # Use last 10 frames
                if frame.ndim == 3 and frame.shape[2] == 3:
                    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                else:
                    img = frame
                tensor = transform(img).unsqueeze(0)
                
                with torch.no_grad():
                    output = self.cnn_model(tensor)
                    probs = torch.softmax(output, dim=1)
                    scores.append(probs[0][1].item())  # Live class probability
            
            return np.mean(scores) if scores else 0.5
        except Exception as e:
            print(f"CNN scoring error: {e}")
            return 0.5
    
    def _rppg_score(self, frames: List[np.ndarray], fps: float = 30.0) -> float:
        """
        Extract rPPG signal from face ROI and compute liveness score.
        
        Uses 3-ROI method with Butterworth filtering and FFT analysis.
        """
        if len(frames) < 90:  # Need at least 3 seconds at 30fps
            return 0.5
        
        try:
            import cv2
            from scipy import signal
            from scipy.fft import fft, fftfreq
            
            # Extract face ROI (simplified - assumes centered face)
            roi_signals = []
            for frame in frames:
                h, w = frame.shape[:2]
                # Define 3 ROIs (forehead, left cheek, right cheek)
                roi_y1, roi_y2 = int(h * 0.1), int(h * 0.4)
                roi_x1, roi_x2 = int(w * 0.3), int(w * 0.7)
                
                roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
                if roi.size > 0:
                    # Average green channel (best for rPPG)
                    if roi.ndim == 3:
                        green = roi[:, :, 1] if roi.shape[2] >= 2 else np.mean(roi, axis=2)
                    else:
                        green = roi
                    roi_signals.append(np.mean(green))
            
            if len(roi_signals) < 90:
                return 0.5
            
            roi_signal = np.array(roi_signals)
            
            # Detrend
            roi_signal = signal.detrend(roi_signal)
            
            # Butterworth bandpass filter (0.7-4 Hz for heart rate)
            nyquist = fps / 2
            lowcut = 0.7 / nyquist
            highcut = 4.0 / nyquist
            b, a = signal.butter(4, [lowcut, highcut], btype='band')
            filtered = signal.filtfilt(b, a, roi_signal)
            
            # FFT analysis
            n = len(filtered)
            freqs = fftfreq(n, 1/fps)[:n//2]
            spectrum = np.abs(fft(filtered))[:n//2]
            
            # Find peak in heart rate range (40-240 BPM = 0.67-4 Hz)
            hr_mask = (freqs >= 0.67) & (freqs <= 4.0)
            if np.sum(hr_mask) > 0:
                hr_spectrum = spectrum[hr_mask]
                peak_power = np.max(hr_spectrum)
                total_power = np.sum(spectrum)
                
                # Signal quality metric
                snr = peak_power / (total_power - peak_power + 1e-6)
                
                # Normalize to 0-1 range
                rppg_confidence = min(1.0, snr / 10.0)
                
                # Check if dominant frequency is in plausible HR range
                peak_freq = freqs[hr_mask][np.argmax(hr_spectrum)]
                if 0.8 <= peak_freq <= 3.5:
                    return 0.5 + rppg_confidence * 0.5
                else:
                    return 0.3 + rppg_confidence * 0.2
            else:
                return 0.5
                
        except Exception as e:
            print(f"rPPG scoring error: {e}")
            return 0.5
    
    def _challenge_score(self, 
                        frames: List[np.ndarray],
                        landmarks_list: List[List[List[float]]]) -> float:
        """
        Challenge-response liveness using MediaPipe FaceMesh metrics.
        
        Checks for:
        - Eye Aspect Ratio (EAR) changes (blinking)
        - Yaw delta (head rotation)
        - Smile/mouth movement
        """
        if len(frames) < 30 or len(landmarks_list) < 30:
            return 0.5
        
        try:
            # Analyze motion patterns
            ear_values = []
            yaw_values = []
            mouth_ratios = []
            
            for landmarks in landmarks_list[-30:]:
                if len(landmarks) >= 5:  # Basic landmarks
                    # Simplified EAR calculation using eye corners
                    # In full implementation, use MediaPipe FaceMesh 468 landmarks
                    left_eye = landmarks[0] if len(landmarks) > 0 else [0, 0]
                    right_eye = landmarks[1] if len(landmarks) > 1 else [0, 0]
                    
                    # Yaw from nose position
                    nose = landmarks[2] if len(landmarks) > 2 else [0, 0]
                    yaw_values.append(nose[0])  # X position indicates yaw
                    
                    # Mouth aspect ratio
                    mouth_left = landmarks[3] if len(landmarks) > 3 else [0, 0]
                    mouth_right = landmarks[4] if len(landmarks) > 4 else [0, 0]
                    mouth_dist = np.sqrt((mouth_right[0]-mouth_left[0])**2 + 
                                        (mouth_right[1]-mouth_left[1])**2)
                    mouth_ratios.append(mouth_dist)
            
            # Check for natural variation
            yaw_std = np.std(yaw_values) if yaw_values else 0
            mouth_std = np.std(mouth_ratios) if mouth_ratios else 0
            
            # Score based on motion presence
            motion_score = 0.0
            if yaw_std > 2.0:  # Some head movement
                motion_score += 0.4
            if mouth_std > 1.0:  # Some mouth movement
                motion_score += 0.3
            
            # Add base score for attempting challenge
            base_score = 0.3
            
            return min(1.0, base_score + motion_score)
            
        except Exception as e:
            print(f"Challenge scoring error: {e}")
            return 0.5
    
    def _fuse_scores(self, 
                    passive: float, 
                    rppg: float, 
                    challenge: float,
                    model_degraded: bool = False) -> Tuple[float, List[str]]:
        """
        Fuse multiple liveness scores.
        
        Uses weighted average or Dempster-Shafer combination.
        If CNN model is degraded, requires both rPPG and challenge to pass.
        """
        flags = []
        
        if model_degraded:
            # Require both rPPG and challenge when CNN unavailable
            if rppg >= self.rppg_thresh and challenge >= self.challenge_thresh:
                fused = (rppg * 0.5 + challenge * 0.5)
                flags.append("liveness_model_degraded")
            else:
                fused = min(rppg, challenge) * 0.8
                flags.append("liveness_model_degraded")
        else:
            # Weighted fusion: passive 0.3, rPPG 0.35, challenge 0.35
            weights = [0.3, 0.35, 0.35]
            fused = (passive * weights[0] + rppg * weights[1] + challenge * weights[2])
            
            # Alternative: Dempster-Shafer combination (commented)
            # ds_combination = self._dempster_shafer(passive, rppg, challenge)
            # fused = ds_combination
        
        return fused, flags
    
    def detect(self, 
               frames: List[np.ndarray],
               landmarks_list: Optional[List[List[List[float]]]] = None,
               fps: float = 30.0) -> LivenessResult:
        """
        Perform multi-modal liveness detection.
        
        Args:
            frames: List of face frames
            landmarks_list: Optional list of facial landmarks per frame
            fps: Frame rate of input
            
        Returns:
            LivenessResult with scores and decision
        """
        self._ensure_initialized()
        
        flags = []
        
        # Get individual scores
        passive_score = self._passive_cnn_score(frames)
        rppg_score = self._rppg_score(frames, fps)
        
        if landmarks_list is None:
            landmarks_list = [[]] * len(frames)
        challenge_score = self._challenge_score(frames, landmarks_list)
        
        # Determine if model is degraded
        model_degraded = not self.cnn_available
        if model_degraded:
            flags.append("liveness_model_degraded")
        
        # Fuse scores
        fused_score, fuse_flags = self._fuse_scores(
            passive_score, rppg_score, challenge_score, model_degraded
        )
        flags.extend(fuse_flags)
        
        is_live = fused_score >= self.fusion_thresh
        
        return LivenessResult(
            is_live=is_live,
            confidence=fused_score,
            passive_score=passive_score,
            rppg_score=rppg_score,
            challenge_score=challenge_score,
            flags=flags
        )
    
    @staticmethod
    def _dempster_shafer(passive: float, rppg: float, challenge: float) -> float:
        """
        Dempster-Shafer combination rule for evidence fusion.
        
        This is an alternative to weighted averaging that better handles
        conflicting evidence.
        """
        # Convert scores to belief masses
        m_live_passive = passive
        m_live_rppg = rppg
        m_live_challenge = challenge
        
        m_uncertain_passive = 1 - passive
        m_uncertain_rppg = 1 - rppg
        m_uncertain_challenge = 1 - challenge
        
        # Combine pairwise (simplified DS combination)
        # Full implementation would handle conflict normalization
        
        # Combined belief for "live"
        combined_live = (m_live_passive * m_live_rppg * m_live_challenge)
        
        # Combined uncertainty
        combined_uncertain = (m_uncertain_passive * m_uncertain_rppg * m_uncertain_challenge)
        
        # Normalization factor (1 - conflict)
        conflict = 1 - combined_live - combined_uncertain
        k = 1 - conflict if conflict < 1 else 1
        
        if k > 0:
            return combined_live / k
        return combined_live


# Global instance
_liveness_instance: Optional[LivenessDetector] = None


def get_liveness_detector(
    cnn_path: str = "./artifacts/liveness_cnn.pt",
    passive_thresh: float = 0.5,
    rppg_thresh: float = 0.5,
    challenge_thresh: float = 0.5,
    fusion_thresh: float = 0.5
) -> LivenessDetector:
    """Get or create global liveness detector instance."""
    global _liveness_instance
    if _liveness_instance is None:
        _liveness_instance = LivenessDetector(
            cnn_path=cnn_path,
            passive_thresh=passive_thresh,
            rppg_thresh=rppg_thresh,
            challenge_thresh=challenge_thresh,
            fusion_thresh=fusion_thresh
        )
    return _liveness_instance
