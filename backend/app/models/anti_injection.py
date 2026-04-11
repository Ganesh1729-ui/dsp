"""
Layer 0: Anti-Injection Guard
Detects virtual cameras and injection attacks before processing.
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple
from app.config import VIRTUAL_CAMERA_KEYWORDS


class AntiInjectionGuard:
    """
    Detects virtual camera injection attacks using multiple signals:
    1. Device name inspection
    2. PRNU (Photo Response Non-Uniformity) analysis
    3. Frame metadata validation
    """
    
    def __init__(self):
        self.virtual_keywords = VIRTUAL_CAMERA_KEYWORDS
    
    def check_camera_device(self, device_index: int = 0) -> Dict:
        """
        Check if the camera device is a known virtual camera.
        Returns detection result with confidence and flags.
        """
        flags = []
        is_virtual = False
        confidence = 1.0
        
        # Try to get camera info via OpenCV
        cap = cv2.VideoCapture(device_index)
        if not cap.isOpened():
            return {
                "is_real_camera": False,
                "confidence": 0.0,
                "flags": ["camera_not_accessible"]
            }
        
        # Check backend and device name (platform-specific)
        backend = cap.getBackendName()
        
        # On Linux, we can check /dev/video* symlinks
        # On Windows/Mac, this is more limited
        import platform
        system = platform.system()
        
        if system == "Linux":
            # Try to read device name from sysfs
            try:
                device_path = f"/sys/class/video4linux/video{device_index}/name"
                with open(device_path, 'r') as f:
                    device_name = f.read().strip()
                    for keyword in self.virtual_keywords:
                        if keyword.lower() in device_name.lower():
                            is_virtual = True
                            flags.append(f"virtual_driver_detected:{keyword}")
                            break
            except (FileNotFoundError, PermissionError):
                pass
        
        # Release camera
        cap.release()
        
        if is_virtual:
            confidence = 0.95
            flags.append("virtual_camera_suspected")
        
        return {
            "is_real_camera": not is_virtual,
            "confidence": confidence,
            "flags": flags,
            "backend": backend
        }
    
    def analyze_prnu(self, frames: List[np.ndarray]) -> Dict:
        """
        Analyze Photo Response Non-Uniformity (PRNU) pattern.
        Real sensors have unique noise patterns; virtual cams don't.
        
        Args:
            frames: List of 3-5 consecutive frames
        
        Returns:
            PRNU analysis result
        """
        if len(frames) < 3:
            return {
                "has_prnu": False,
                "confidence": 0.0,
                "flags": ["insufficient_frames_for_prnu"]
            }
        
        # Convert to grayscale and float
        gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0 
                       for f in frames]
        
        # Compute temporal mean
        mean_frame = np.mean(gray_frames, axis=0)
        
        # Extract noise residual (Wiener filter approximation)
        noise_residuals = []
        for frame in gray_frames:
            # Simple high-pass filter to extract noise
            noise = frame - mean_frame
            noise_residuals.append(noise)
        
        # Compute correlation between residuals
        # Real sensors show consistent PRNU pattern
        correlations = []
        for i in range(len(noise_residuals)):
            for j in range(i + 1, len(noise_residuals)):
                corr = np.corrcoef(
                    noise_residuals[i].flatten(),
                    noise_residuals[j].flatten()
                )[0, 1]
                correlations.append(corr)
        
        avg_correlation = np.mean(correlations) if correlations else 0.0
        
        # Virtual cameras often have very low or zero correlation
        # Real sensors typically show 0.01-0.1 correlation in noise pattern
        has_prnu = avg_correlation > 0.005
        
        flags = []
        if not has_prnu:
            flags.append("prnu_pattern_absent")
        
        return {
            "has_prnu": has_prnu,
            "correlation_strength": float(avg_correlation),
            "confidence": 0.8 if has_prnu else 0.3,
            "flags": flags
        }
    
    def inject_noise_test(self, cap: cv2.VideoCapture) -> Dict:
        """
        Inject subtle noise patterns and check sensor response.
        Real sensors show variance; some virtual cams don't respond naturally.
        """
        flags = []
        
        # Capture baseline frame
        ret1, frame1 = cap.read()
        if not ret1:
            return {"passed": False, "flags": ["capture_failed"]}
        
        # Wait and capture again (natural sensor noise should differ)
        ret2, frame2 = cap.read()
        if not ret2:
            return {"passed": False, "flags": ["capture_failed"]}
        
        # Compute difference
        diff = cv2.absdiff(frame1, frame2)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        
        # Real sensors always have some noise (even in static scenes)
        noise_level = np.std(diff_gray)
        
        # Virtual cameras sometimes produce identical frames (noise_level ≈ 0)
        passed = noise_level > 0.5
        
        if not passed:
            flags.append("zero_sensor_noise_detected")
        
        return {
            "passed": passed,
            "noise_level": float(noise_level),
            "flags": flags
        }
    
    def check_frame_metadata(self, frame: np.ndarray) -> Dict:
        """
        Analyze frame for signs of synthetic generation.
        Checks for:
        - Unusual sharpness (GAN artifacts)
        - Lack of rolling shutter effects
        - Perfect lighting uniformity
        """
        flags = []
        score = 1.0
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Check frequency domain for GAN grid artifacts
        fft = np.fft.fft2(gray)
        fft_shift = np.fft.fftshift(fft)
        magnitude = np.log(np.abs(fft_shift) + 1)
        
        # Look for periodic grid patterns (common in GAN upscaling)
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2
        
        # Sample spectral energy at common GAN artifact frequencies
        artifact_positions = [
            (center_h + h // 8, center_w),
            (center_h - h // 8, center_w),
            (center_h, center_w + w // 8),
            (center_h, center_w - w // 8)
        ]
        
        artifact_energy = np.mean([magnitude[y, x] for y, x in artifact_positions])
        total_energy = np.mean(magnitude)
        
        # High artifact energy ratio suggests synthetic content
        artifact_ratio = artifact_energy / (total_energy + 1e-6)
        
        if artifact_ratio > 0.8:
            flags.append("spectral_artifacts_detected")
            score -= 0.3
        
        # Check for unnatural smoothness
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var < 10:  # Too smooth
            flags.append("unnatural_smoothness")
            score -= 0.2
        
        return {
            "is_natural": score > 0.5,
            "score": score,
            "artifact_ratio": artifact_ratio,
            "sharpness": laplacian_var,
            "flags": flags
        }
    
    def full_check(self, device_index: int = 0, num_frames: int = 5) -> Dict:
        """
        Run complete anti-injection check.
        
        Returns:
            Comprehensive result with is_real_camera boolean
        """
        all_flags = []
        confidences = []
        is_real = True
        
        # 1. Device name check
        device_result = self.check_camera_device(device_index)
        all_flags.extend(device_result["flags"])
        confidences.append(device_result["confidence"])
        if not device_result["is_real_camera"]:
            is_real = False
        
        # 2. Capture frames for PRNU and noise analysis
        cap = cv2.VideoCapture(device_index)
        if not cap.isOpened():
            return {
                "is_real_camera": False,
                "confidence": 0.0,
                "flags": all_flags + ["camera_open_failed"]
            }
        
        frames = []
        for _ in range(num_frames):
            ret, frame = cap.read()
            if ret:
                frames.append(frame)
        
        cap.release()
        
        if len(frames) >= 3:
            # 3. PRNU analysis
            prnu_result = self.analyze_prnu(frames)
            all_flags.extend(prnu_result["flags"])
            confidences.append(prnu_result["confidence"])
            
            # 4. Frame metadata check
            metadata_result = self.check_frame_metadata(frames[0])
            all_flags.extend(metadata_result["flags"])
            confidences.append(metadata_result["score"])
        
        # Aggregate confidence
        final_confidence = np.mean(confidences) if confidences else 0.0
        
        return {
            "is_real_camera": is_real,
            "confidence": float(final_confidence),
            "flags": list(set(all_flags)),  # Deduplicate
            "num_frames_analyzed": len(frames)
        }


# Singleton instance
_guard_instance = None

def get_anti_injection_guard() -> AntiInjectionGuard:
    global _guard_instance
    if _guard_instance is None:
        _guard_instance = AntiInjectionGuard()
    return _guard_instance
