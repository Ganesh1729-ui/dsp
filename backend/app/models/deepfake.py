"""
Layer 4: Deepfake Detection
Combines frequency-domain analysis and spatial CNN for synthetic face detection.
"""
import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple


class DeepfakeDetector:
    """
    Multi-modal deepfake detection:
    1. Frequency domain analysis (FFT-based spectral artifacts)
    2. Spatial CNN (EfficientNet-B4 based)
    3. Weighted fusion for final decision
    """
    
    def __init__(self, cnn_model_path: str = None, mlp_model_path: str = None):
        self.cnn_session = None
        self.mlp_session = None
        
        # Load models if paths provided
        if cnn_model_path:
            self._load_cnn_model(cnn_model_path)
        
        if mlp_model_path:
            self._load_mlp_model(mlp_model_path)
    
    def _load_cnn_model(self, model_path: str):
        """Load EfficientNet-B4 deepfake detection model."""
        try:
            import onnxruntime as ort
            self.cnn_session = ort.InferenceSession(
                model_path,
                providers=['CPUExecutionProvider']
            )
            print(f"Deepfake CNN loaded from {model_path}")
        except Exception as e:
            print(f"Warning: Could not load deepfake CNN: {e}")
            self.cnn_session = None
    
    def _load_mlp_model(self, model_path: str):
        """Load spectral MLP model."""
        try:
            import onnxruntime as ort
            self.mlp_session = ort.InferenceSession(
                model_path,
                providers=['CPUExecutionProvider']
            )
            print(f"Spectral MLP loaded from {model_path}")
        except Exception as e:
            print(f"Warning: Could not load spectral MLP: {e}")
            self.mlp_session = None
    
    def extract_spectral_features(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Extract spectral band energy features from FFT.
        GAN/diffusion upsampling leaves grid artifacts at specific frequencies.
        
        Args:
            face_crop: 112x112 aligned face image
        
        Returns:
            32-d spectral feature vector
        """
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        # Apply 2D FFT
        fft_result = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft_result)
        magnitude = np.log(np.abs(fft_shift) + 1)
        
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2
        
        # Extract spectral bands at common GAN artifact frequencies
        # These correspond to typical upsampling kernel strides
        features = []
        
        # Radial bands at different frequencies
        radii = [5, 10, 15, 20, 25, 30, 35, 40]
        for r in radii:
            mask = np.zeros_like(magnitude)
            cv2.circle(mask, (center_w, center_h), r, 1, -1)
            cv2.circle(mask, (center_w, center_h), max(0, r - 3), 0, -1)
            band_energy = np.sum(magnitude * mask) / (np.sum(mask) + 1e-6)
            features.append(band_energy)
        
        # Quadrant analysis (GANs often show asymmetric artifacts)
        quadrants = [
            magnitude[:center_h, :center_w],
            magnitude[:center_h, center_w:],
            magnitude[center_h:, :center_w],
            magnitude[center_h:, center_w:]
        ]
        for q in quadrants:
            features.append(np.mean(q))
        
        # High-frequency content ratio
        high_freq_region = np.concatenate([
            magnitude[:h//4, :],
            magnitude[-h//4:, :],
            magnitude[:, :w//4],
            magnitude[:, -w//4:]
        ])
        low_freq_region = magnitude[h//3:2*h//3, w//3:2*w//3]
        
        features.append(np.mean(high_freq_region) / (np.mean(low_freq_region) + 1e-6))
        features.append(np.std(magnitude))
        
        # Normalize features
        features = np.array(features, dtype=np.float32)
        features = (features - np.mean(features)) / (np.std(features) + 1e-6)
        
        # Ensure exactly 32 features
        if len(features) < 32:
            features = np.pad(features, (0, 32 - len(features)))
        else:
            features = features[:32]
        
        return features
    
    def predict_spectral_mlp(self, face_crop: np.ndarray) -> float:
        """
        Predict deepfake probability using spectral features + MLP.
        
        Args:
            face_crop: Face image
        
        Returns:
            Deepfake probability [0, 1]
        """
        if self.mlp_session is None:
            # Fallback to heuristic
            return self._heuristic_spectral_analysis(face_crop)
        
        # Extract features
        features = self.extract_spectral_features(face_crop)
        features_expanded = np.expand_dims(features, axis=0)
        
        # Inference
        outputs = self.mlp_session.run(None, {"input": features_expanded})
        score = float(outputs[0][0][0])
        
        # Sigmoid if needed
        if score < 0 or score > 1:
            score = 1 / (1 + np.exp(-score))
        
        return score
    
    def _heuristic_spectral_analysis(self, face_crop: np.ndarray) -> float:
        """
        Heuristic spectral analysis when MLP is unavailable.
        Detects common GAN artifacts in frequency domain.
        """
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        # FFT
        fft_result = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft_result)
        magnitude = np.log(np.abs(fft_shift) + 1)
        
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2
        
        # Check for grid artifacts at regular intervals
        # Common in StyleGAN and similar architectures
        artifact_positions = [
            (center_h + h // 8, center_w),
            (center_h - h // 8, center_w),
            (center_h, center_w + w // 8),
            (center_h, center_w - w // 8),
            (center_h + h // 16, center_w + w // 16),
            (center_h - h // 16, center_w - w // 16)
        ]
        
        artifact_energy = np.mean([magnitude[y, x] for y, x in artifact_positions])
        total_energy = np.mean(magnitude)
        
        # High artifact ratio suggests synthetic content
        artifact_ratio = artifact_energy / (total_energy + 1e-6)
        
        # Convert to probability (higher ratio = more likely fake)
        # Threshold tuned empirically
        probability = min(1.0, artifact_ratio / 1.5)
        
        return float(probability)
    
    def predict_cnn(self, face_crop: np.ndarray) -> float:
        """
        Predict deepfake probability using EfficientNet-B4 CNN.
        
        Args:
            face_crop: 224x224 face image (will be resized)
        
        Returns:
            Deepfake probability [0, 1]
        """
        if self.cnn_session is None:
            # Fallback to heuristic texture analysis
            return self._heuristic_texture_analysis(face_crop)
        
        # Preprocess for EfficientNet
        img_resized = cv2.resize(face_crop, (224, 224))
        img_float = img_resized.astype(np.float32) / 255.0
        
        # Normalize (ImageNet stats)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_normalized = (img_float - mean) / std
        
        # Transpose for ONNX (NCHW)
        img_transposed = np.transpose(img_normalized, (2, 0, 1))
        img_batched = np.expand_dims(img_transposed, axis=0)
        
        # Inference
        outputs = self.cnn_session.run(None, {"input": img_batched})
        score = float(outputs[0][0][1])  # Class 1 = fake
        
        return score
    
    def _heuristic_texture_analysis(self, face_crop: np.ndarray) -> float:
        """
        Heuristic texture analysis when CNN is unavailable.
        Synthetic faces often have unnatural texture smoothness.
        """
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        
        # Local Binary Pattern
        from skimage.feature import local_binary_pattern
        try:
            lbp = local_binary_pattern(gray, P=16, R=2, method='uniform')
            
            # Real faces have more varied LBP patterns
            lbp_hist, _ = np.histogram(lbp, bins=18, range=(0, 18))
            lbp_hist = lbp_hist.astype(float) / (lbp_hist.sum() + 1e-6)
            
            # Entropy of LBP histogram
            entropy = -np.sum(lbp_hist * np.log2(lbp_hist + 1e-6))
            
            # Lower entropy suggests synthetic (smoother) texture
            # Normalized to [0, 1] where higher = more likely fake
            max_entropy = np.log2(18)
            probability = 1.0 - (entropy / max_entropy)
            
        except:
            probability = 0.5
        
        return float(probability)
    
    def detect(self, face_crop: np.ndarray) -> Dict:
        """
        Run complete deepfake detection pipeline.
        
        Args:
            face_crop: Aligned face image
        
        Returns:
            Detection result with scores and decision
        """
        # Get scores from both methods
        spectral_score = self.predict_spectral_mlp(face_crop)
        spatial_score = self.predict_cnn(face_crop)
        
        # Weighted fusion (configurable weights)
        spectral_weight = 0.4
        spatial_weight = 0.6
        
        final_score = (spectral_weight * spectral_score + 
                       spatial_weight * spatial_score)
        
        # Decision threshold
        threshold = 0.30
        is_synthetic = final_score > threshold
        
        flags = []
        if is_synthetic:
            flags.append("synthetic_face_detected")
        if spectral_score > 0.5:
            flags.append("spectral_artifacts_high")
        if spatial_score > 0.5:
            flags.append("spatial_cnn_confident_fake")
        
        return {
            "is_synthetic": is_synthetic,
            "final_score": float(final_score),
            "spectral_score": float(spectral_score),
            "spatial_score": float(spatial_score),
            "confidence": max(spectral_score, spatial_score),
            "flags": flags
        }
    
    def generate_gradcam(self, face_crop: np.ndarray) -> Optional[np.ndarray]:
        """
        Generate Grad-CAM visualization for CNN prediction.
        Highlights regions that contributed most to the prediction.
        
        Note: Requires access to CNN gradients, which is limited in ONNX.
        This is a simplified approximation.
        """
        if self.cnn_session is None:
            return None
        
        # Resize for CNN input
        img_resized = cv2.resize(face_crop, (224, 224))
        
        # Simple saliency map approximation using occlusion
        # (True Grad-CAM requires gradient access)
        base_pred = self.predict_cnn(face_crop)
        
        heatmap = np.zeros((224, 224), dtype=np.float32)
        patch_size = 28
        
        for y in range(0, 224, patch_size):
            for x in range(0, 224, patch_size):
                # Create occluded image
                occluded = img_resized.copy()
                occluded[y:y+patch_size, x:x+patch_size] = 127  # Gray patch
                
                # Get prediction with occlusion
                occluded_pred = self.predict_cnn(occluded)
                
                # Importance = change in prediction
                importance = abs(base_pred - occluded_pred)
                heatmap[y:y+patch_size, x:x+patch_size] = importance
        
        # Normalize heatmap
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-6)
        
        # Upsample to original size
        heatmap_upsampled = cv2.resize(heatmap, (face_crop.shape[1], face_crop.shape[0]))
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(
            (heatmap_upsampled * 255).astype(np.uint8),
            cv2.COLORMAP_JET
        )
        
        # Blend with original
        blended = cv2.addWeighted(face_crop, 0.6, heatmap_colored, 0.4, 0)
        
        return blended


# Singleton instance
_detector_instance = None

def get_deepfake_detector() -> DeepfakeDetector:
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = DeepfakeDetector()
    return _detector_instance
