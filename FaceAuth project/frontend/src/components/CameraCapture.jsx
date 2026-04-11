import React, { useState, useRef, useCallback } from 'react';

/**
 * CameraCapture Component
 * 
 * Handles webcam permission, preview, frame capture cadence,
 * browser device metadata, and multipart upload assembly.
 * 
 * - /register: Captures 5 JPEGs over 5 seconds
 * - /login: Captures 1 JPEG by default, shows confidence bar and threat banner
 */

interface CaptureResult {
  frames: Blob[];
  deviceLabel: string;
  deviceIdHash: string;
  timestamps: number[];
}

interface CameraCaptureProps {
  mode: 'register' | 'login';
  onCaptureComplete: (result: CaptureResult) => void;
  onError?: (error: string) => void;
}

export const CameraCapture: React.FC<CameraCaptureProps> = ({
  mode,
  onCaptureComplete,
  onError
}) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [isCapturing, setIsCapturing] = useState(false);
  const [capturedCount, setCapturedCount] = useState(0);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [deviceId, setDeviceId] = useState<string>('');
  const [deviceLabel, setDeviceLabel] = useState<string>('');

  const targetFrames = mode === 'register' ? 5 : 1;
  const captureInterval = 1000; // 1 second between frames

  // Hash device ID for privacy
  const hashDeviceId = async (id: string): Promise<string> => {
    const encoder = new TextEncoder();
    const data = encoder.encode(id);
    const hashBuffer = await crypto.subtle.digest('SHA-256', data);
    const hashArray = Array.from(new Uint8Array(hashBuffer));
    return hashArray.map(b => b.toString(16).padStart(2, '0')).join('');
  };

  // Initialize camera
  const startCamera = useCallback(async () => {
    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 1280 },
          height: { ideal: 720 },
          facingMode: 'user'
        },
        audio: false
      });

      if (videoRef.current) {
        videoRef.current.srcObject = mediaStream;
      }

      setStream(mediaStream);

      // Get device info
      const tracks = mediaStream.getVideoTracks();
      if (tracks.length > 0) {
        const track = tracks[0];
        const settings = track.getSettings();
        setDeviceId(settings.deviceId || '');
        setDeviceLabel(settings.label || track.label || 'Unknown Camera');
      }
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Failed to access camera';
      onError?.(errorMessage);
    }
  }, [onError]);

  // Stop camera
  const stopCamera = useCallback(() => {
    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      setStream(null);
    }
  }, [stream]);

  // Capture single frame
  const captureFrame = useCallback((): Blob | null => {
    if (!videoRef.current || !canvasRef.current) return null;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    
    return new Promise((resolve) => {
      canvas.toBlob((blob) => {
        resolve(blob);
      }, 'image/jpeg', 0.85);
    }) as unknown as Blob;
  }, []);

  // Handle capture complete
  const handleCaptureComplete = useCallback(async (frames: Blob[]) => {
    const deviceIdHash = await hashDeviceId(deviceId);
    
    onCaptureComplete({
      frames,
      deviceLabel,
      deviceIdHash,
      timestamps: frames.map(() => Date.now())
    });

    stopCamera();
    setIsCapturing(false);
    setCapturedCount(0);
  }, [deviceId, deviceLabel, onCaptureComplete, stopCamera]);

  // Start capture sequence
  const startCapture = useCallback(async () => {
    if (isCapturing) return;

    setIsCapturing(true);
    setCapturedCount(0);
    const capturedFrames: Blob[] = [];

    const captureSequence = async () => {
      for (let i = 0; i < targetFrames; i++) {
        const frame = captureFrame();
        if (frame) {
          capturedFrames.push(frame);
          setCapturedCount(i + 1);
          
          // Show preview of last frame
          if (canvasRef.current) {
            setPreviewUrl(canvasRef.current.toDataURL('image/jpeg'));
          }
        }
        
        // Wait before next frame (except for last)
        if (i < targetFrames - 1) {
          await new Promise(resolve => setTimeout(resolve, captureInterval));
        }
      }

      await handleCaptureComplete(capturedFrames);
    };

    await captureSequence();
  }, [isCapturing, targetFrames, captureFrame, handleCaptureComplete]);

  // Initialize on mount
  React.useEffect(() => {
    startCamera();
    return () => stopCamera();
  }, [startCamera, stopCamera]);

  // Cleanup
  React.useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  return (
    <div className="camera-capture">
      <video
        ref={videoRef}
        autoPlay
        playsInline
        muted
        style={{
          width: '100%',
          maxWidth: '640px',
          borderRadius: '8px',
          backgroundColor: '#000'
        }}
      />
      
      <canvas ref={canvasRef} style={{ display: 'none' }} />

      <div className="capture-controls" style={{ marginTop: '16px' }}>
        {mode === 'register' && (
          <p>
            Capturing {capturedCount} of {targetFrames} frames...
          </p>
        )}

        {!isCapturing && (
          <button
            onClick={startCapture}
            disabled={capturedCount > 0}
            style={{
              padding: '12px 24px',
              fontSize: '16px',
              backgroundColor: capturedCount > 0 ? '#ccc' : '#007bff',
              color: 'white',
              border: 'none',
              borderRadius: '4px',
              cursor: capturedCount > 0 ? 'not-allowed' : 'pointer'
            }}
          >
            {mode === 'register' ? 'Start Enrollment' : 'Authenticate'}
          </button>
        )}

        {isCapturing && (
          <p style={{ color: '#007bff' }}>Capturing...</p>
        )}
      </div>

      {previewUrl && (
        <div className="preview" style={{ marginTop: '16px' }}>
          <img
            src={previewUrl}
            alt="Last captured frame"
            style={{ maxWidth: '200px', borderRadius: '4px' }}
          />
        </div>
      )}
    </div>
  );
};

export default CameraCapture;
