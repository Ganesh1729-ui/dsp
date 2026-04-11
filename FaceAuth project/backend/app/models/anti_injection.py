# Anti-Injection / Camera Attestation Module

import hashlib
import time
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
import numpy as np


@dataclass
class InjectionResult:
    is_real_camera: bool
    confidence: float
    flags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_real_camera": self.is_real_camera,
            "confidence": self.confidence,
            "flags": self.flags
        }


# Virtual camera device patterns (Windows)
VIRTUAL_CAMERA_PATTERNS = [
    "obs virtual camera",
    "manycam",
    "splitcam",
    "youcam",
    "cyberlink youcam",
    "perfectcam",
    "vcam",
    "vmix",
    "streamlabs",
    "xsplit",
    "cammio",
    "irovx",
    "altersoft"
]


def _compute_frame_hash(frame: np.ndarray) -> str:
    """Compute a perceptual hash of a frame for replay detection."""
    if frame.ndim == 3:
        gray = np.mean(frame, axis=2)
    else:
        gray = frame
    # Downsample and threshold
    h, w = gray.shape
    step_h, step_w = max(1, h // 8), max(1, w // 8)
    small = gray[::step_h, ::step_w]
    if small.shape[0] > 8:
        small = small[:8, :8]
    avg = np.mean(small)
    bits = (small > avg).astype(int)
    return ''.join(map(str, bits.flatten()))


def _analyze_fps_jitter(timestamps: List[float]) -> Tuple[float, bool]:
    """Analyze FPS jitter to detect synthetic/virtual sources."""
    if len(timestamps) < 5:
        return 0.0, False
    
    intervals = np.diff(timestamps)
    expected_interval = np.median(intervals)
    if expected_interval == 0:
        return 0.0, False
    
    jitter = np.std(intervals) / expected_interval
    # Real cameras have some jitter; perfect timing is suspicious
    is_suspicious = jitter < 0.01  # Less than 1% jitter is suspicious
    return jitter, is_suspicious


def probe_browser_capture(
    frames: List[np.ndarray],
    timestamps: List[float],
    device_label: str,
    device_id_hash: str
) -> InjectionResult:
    """
    Probe browser-captured frames for injection attacks.
    
    Checks:
    - Device label against known virtual camera patterns
    - Repeated frames (replay attack)
    - FPS jitter analysis
    - Frame variance (static image attack)
    """
    flags = []
    confidence_factors = []
    
    # Check device label
    label_lower = device_label.lower()
    for pattern in VIRTUAL_CAMERA_PATTERNS:
        if pattern in label_lower:
            flags.append(f"virtual_camera_label:{pattern}")
            confidence_factors.append(0.1)
            break
    else:
        confidence_factors.append(1.0)
    
    # Check for repeated frames
    if len(frames) >= 3:
        hashes = [_compute_frame_hash(f) for f in frames]
        unique_hashes = set(hashes)
        repeat_ratio = len(unique_hashes) / len(hashes)
        if repeat_ratio < 0.5:
            flags.append("repeated_frames_detected")
            confidence_factors.append(0.2)
        elif repeat_ratio < 0.8:
            flags.append("low_frame_variance")
            confidence_factors.append(0.6)
        else:
            confidence_factors.append(1.0)
    else:
        confidence_factors.append(0.8)  # Not enough frames to check
    
    # FPS jitter analysis
    jitter, is_suspicious = _analyze_fps_jitter(timestamps)
    if is_suspicious:
        flags.append("suspicious_fps_regularity")
        confidence_factors.append(0.3)
    else:
        confidence_factors.append(1.0)
    
    # Frame variance check (static image attack)
    if len(frames) >= 2:
        variances = [np.var(f) for f in frames]
        var_std = np.std(variances)
        if var_std < 10:  # Very low variance across frames
            flags.append("static_image_suspected")
            confidence_factors.append(0.4)
        else:
            confidence_factors.append(1.0)
    
    # Calculate final confidence
    if not confidence_factors:
        confidence = 0.5
    else:
        confidence = np.prod(confidence_factors)
    
    is_real = confidence >= 0.5 and len([f for f in flags if "virtual_camera" in f]) == 0
    
    return InjectionResult(
        is_real_camera=is_real,
        confidence=confidence,
        flags=flags
    )


def probe_native_camera(
    device_name: str,
    capture_sequence: List[Tuple[np.ndarray, float]]
) -> InjectionResult:
    """
    Probe native camera for stronger OS-level attestation.
    
    This function would be called from a native Python script that has
    direct access to the camera device, not through the browser.
    
    Checks:
    - Device enumeration against virtual camera denylist
    - Rolling shutter analysis
    - Metadata heuristics
    - PRNU-style variance from controlled perturbation
    """
    flags = []
    confidence_factors = []
    
    try:
        import cv2
    except ImportError:
        return InjectionResult(
            is_real_camera=False,
            confidence=0.0,
            flags=["opencv_unavailable"]
        )
    
    # Check device name
    device_lower = device_name.lower()
    for pattern in VIRTUAL_CAMERA_PATTERNS:
        if pattern in device_lower:
            flags.append(f"virtual_camera_device:{pattern}")
            confidence_factors.append(0.1)
            break
    else:
        confidence_factors.append(1.0)
    
    # Analyze capture sequence for rolling shutter effects
    if len(capture_sequence) >= 5:
        frames = [f[0] for f in capture_sequence]
        timestamps = [f[1] for f in capture_sequence]
        
        # Check for natural motion blur / rolling shutter
        motion_scores = []
        for i in range(1, len(frames)):
            diff = np.abs(frames[i].astype(float) - frames[i-1].astype(float))
            motion_score = np.mean(diff)
            motion_scores.append(motion_score)
        
        # Natural camera movement should have some variation
        if len(motion_scores) > 1:
            motion_var = np.var(motion_scores)
            if motion_var < 5:
                flags.append("unnatural_motion_pattern")
                confidence_factors.append(0.5)
            else:
                confidence_factors.append(1.0)
        
        # PRNU-style analysis: check sensor noise pattern consistency
        # This is a simplified version; real PRNU requires calibration
        noise_patterns = []
        for frame in frames:
            if frame.ndim == 3:
                gray = np.mean(frame, axis=2)
            else:
                gray = frame
            # High-pass filter to extract noise
            noise = gray - cv2.GaussianBlur(gray, (5, 5), 0)
            noise_patterns.append(np.var(noise))
        
        noise_consistency = np.std(noise_patterns) / np.mean(noise_patterns) if np.mean(noise_patterns) > 0 else 0
        if noise_consistency > 0.5:
            flags.append("inconsistent_sensor_noise")
            confidence_factors.append(0.6)
        else:
            confidence_factors.append(1.0)
    
    # Timestamp analysis
    jitter, is_suspicious = _analyze_fps_jitter(timestamps)
    if is_suspicious:
        flags.append("synthetic_timing")
        confidence_factors.append(0.4)
    else:
        confidence_factors.append(1.0)
    
    # Calculate final confidence
    if not confidence_factors:
        confidence = 0.5
    else:
        confidence = np.prod(confidence_factors)
    
    is_real = confidence >= 0.5 and len([f for f in flags if "virtual_camera" in f]) == 0
    
    return InjectionResult(
        is_real_camera=is_real,
        confidence=confidence,
        flags=flags
    )
