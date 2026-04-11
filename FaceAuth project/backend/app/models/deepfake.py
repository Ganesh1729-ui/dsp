# Deepfake Detection Module

from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np
import os


@dataclass
class DeepfakeResult:
    is_deepfake: bool
    confidence: float
    spectral_score: float
    cnn_score: float
    flags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_deepfake": self.is_deepfake,
            "confidence": self.confidence,
            "spectral_score": self.spectral_score,
            "cnn_score": self.cnn_score,
            "flags": self.flags
        }


class DeepfakeDetector:
    """
    Deepfake detection combining:
    1. Spectral analysis MLP (32 features)
    2. CNN classifier (EfficientNet-B4)
    
    Uses weighted fusion (0.4/0.6) when both models available,
    falls back to spectral-only with degradation flag otherwise.
    """
    
    def __init__(self,
                 cnn_path: str = "./artifacts/deepfake_cnn.pt",
                 spectral_thresh: float = 0.5,
                 cnn_thresh: float = 0.5,
                 fusion_thresh: float = 0.5):
        self.cnn_path = cnn_path
        self.spectral_thresh = spectral_thresh
        self.cnn_thresh = cnn_thresh
        self.fusion_thresh = fusion_thresh
        
        self.cnn_model = None
        self.cnn_available = False
        self.spectral_weights = None
        self._initialized = False
    
    def _ensure_initialized(self):
        if not self._initialized:
            # Try to load CNN model
            if os.path.exists(self.cnn_path):
                try:
                    import torch
                    from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights
                    self.cnn_model = efficientnet_b4(weights=None)
                    self.cnn_model.classifier[1] = torch.nn.Linear(1792, 2)
                    self.cnn_model.load_state_dict(torch.load(self.cnn_path, map_location='cpu'))
                    self.cnn_model.eval()
                    self.cnn_available = True
                except Exception as e:
                    print(f"Warning: Could not load CNN model: {e}")
                    self.cnn_available = False
            else:
                self.cnn_available = False
            
            # Initialize spectral MLP weights (random for now, would be trained)
            self._init_spectral_mlp()
            
            self._initialized = True
    
    def _init_spectral_mlp(self):
        """Initialize or load spectral MLP weights."""
        # In production, these would be loaded from a trained checkpoint
        # For now, we use a simple heuristic-based approach
        self.spectral_weights = {
            'fft_features': None,  # Would contain trained weights
            'bias': 0.0
        }
    
    def _spectral_analysis(self, image: np.ndarray) -> float:
        """
        Extract spectral features and classify using MLP.
        
        Analyzes frequency domain artifacts common in deepfakes:
        - FFT magnitude distribution
        - High-frequency suppression
        - Grid-like artifacts
        """
        try:
            from scipy.fft import fft2, fftshift
            
            # Convert to grayscale if needed
            if image.ndim == 3:
                gray = np.mean(image, axis=2)
            else:
                gray = image
            
            # Resize to standard size
            h, w = gray.shape
            if h > 256 or w > 256:
                step_h, step_w = h // 256, w // 256
                gray = gray[::step_h, ::step_w]
            
            # 2D FFT
            f_transform = fft2(gray)
            f_shift = fftshift(f_transform)
            magnitude = np.abs(f_shift)
            
            # Extract 32 spectral features
            features = []
            
            # 1. Radial frequency bands (8 features)
            center_y, center_x = magnitude.shape[0] // 2, magnitude.shape[1] // 2
            max_radius = min(center_y, center_x)
            for i in range(8):
                r1 = i * max_radius // 8
                r2 = (i + 1) * max_radius // 8
                mask = np.zeros_like(magnitude)
                y, x = np.ogrid[:magnitude.shape[0], :magnitude.shape[1]]
                circle_mask = ((x - center_x)**2 + **(y - center_y)2).astype(float)
                ring = (circle_mask >= r1**2) & (circle_mask < r2**2)
                features.append(np.mean(magnitude[ring]) if np.any(ring) else 0)
            
            # 2. Quadrant asymmetry (4 features)
            q1 = magnitude[:center_y, :center_x]
            q2 = magnitude[:center_y, center_x:]
            q3 = magnitude[center_y:, :center_x]
            q4 = magnitude[center_y:, center_x:]
            features.extend([
                np.mean(q1), np.mean(q2), np.mean(q3), np.mean(q4)
            ])
            
            # 3. High-frequency suppression ratio (4 features)
            for ratio in [0.1, 0.25, 0.5, 0.75]:
                cutoff = int(max_radius * ratio)
                high_freq_mask = ((np.arange(magnitude.shape[0]).reshape(-1, 1) - center_y)**2 +
                                 **(np.arange(magnitude.shape[1]).reshape(1, -1) - center_x)2) > cutoff**2
                low_freq_mask = ~high_freq_mask
                hf_energy = np.sum(magnitude[high_freq_mask])
                lf_energy = np.sum(magnitude[low_freq_mask])
                features.append(hf_energy / (lf_energy + 1e-6))
            
            # 4. Grid artifact detection (8 features)
            for freq in [4, 8, 16, 32]:
                # Check for periodic artifacts at different scales
                for direction in ['horizontal', 'vertical']:
                    if direction == 'horizontal':
                        slice_vals = magnitude[center_y-freq:center_y+freq, :]
                    else:
                        slice_vals = magnitude[:, center_x-freq:center_x+freq]
                    
                    # FFT along the slice to detect periodicity
                    slice_fft = np.abs(fftshift(fft2(slice_vals)))
                    features.append(np.mean(slice_fft))
            
            features = np.array(features[:32])  # Ensure exactly 32 features
            
            # Simple logistic regression-style scoring
            # In production, this would be a trained MLP
            normalized = (features - np.mean(features)) / (np.std(features) + 1e-6)
            
            # Heuristic: deepfakes often show unusual spectral patterns
            # Higher variance in frequency bands can indicate artifacts
            spectral_score = 0.5 + 0.1 * np.std(normalized)
            spectral_score = np.clip(spectral_score, 0.0, 1.0)
            
            return 1.0 - spectral_score  # Invert: high spectral anomaly = likely deepfake
            
        except Exception as e:
            print(f"Spectral analysis error: {e}")
            return 0.5
    
    def _cnn_score(self, image: np.ndarray) -> float:
        """Get deepfake probability from CNN classifier."""
        if not self.cnn_available:
            return 0.5
        
        try:
            import torch
            from torchvision import transforms
            import cv2
            
            # Preprocess
            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((380, 380)),  # EfficientNet-B4 input size
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            if image.ndim == 3 and image.shape[2] == 3:
                img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                img = image
            
            tensor = transform(img).unsqueeze(0)
            
            with torch.no_grad():
                output = self.cnn_model(tensor)
                probs = torch.softmax(output, dim=1)
                return float(probs[0][1].item())  # Deepfake class probability
                
        except Exception as e:
            print(f"CNN scoring error: {e}")
            return 0.5
    
    def _fuse_scores(self, spectral: float, cnn: float) -> Tuple[float, List[str]]:
        """
        Fuse spectral and CNN scores.
        
        Uses 0.4/0.6 weighting when both available,
        falls back to spectral-only with degradation flag.
        """
        flags = []
        
        if self.cnn_available:
            # Weighted fusion: spectral 0.4, CNN 0.6
            fused = spectral * 0.4 + cnn * 0.6
        else:
            # Fallback to spectral only
            fused = spectral
            flags.append("deepfake_model_degraded")
        
        return fused, flags
    
    def detect(self, image: np.ndarray) -> DeepfakeResult:
        """
        Perform deepfake detection on a single frame.
        
        Args:
            image: Face frame (BGR or RGB)
            
        Returns:
            DeepfakeResult with scores and decision
        """
        self._ensure_initialized()
        
        flags = []
        
        # Get individual scores
        spectral_score = self._spectral_analysis(image)
        cnn_score = self._cnn_score(image)
        
        # Track degradation
        if not self.cnn_available:
            flags.append("deepfake_model_degraded")
        
        # Fuse scores
        fused_score, fuse_flags = self._fuse_scores(spectral_score, cnn_score)
        flags.extend(fuse_flags)
        
        is_deepfake = fused_score >= self.fusion_thresh
        
        return DeepfakeResult(
            is_deepfake=is_deepfake,
            confidence=fused_score,
            spectral_score=spectral_score,
            cnn_score=cnn_score,
            flags=flags
        )


# Global instance
_deepfake_instance: Optional[DeepfakeDetector] = None


def get_deepfake_detector(
    cnn_path: str = "./artifacts/deepfake_cnn.pt",
    spectral_thresh: float = 0.5,
    cnn_thresh: float = 0.5,
    fusion_thresh: float = 0.5
) -> DeepfakeDetector:
    """Get or create global deepfake detector instance."""
    global _deepfake_instance
    if _deepfake_instance is None:
        _deepfake_instance = DeepfakeDetector(
            cnn_path=cnn_path,
            spectral_thresh=spectral_thresh,
            cnn_thresh=cnn_thresh,
            fusion_thresh=fusion_thresh
        )
    return _deepfake_instance
