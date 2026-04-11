import { useState, useRef, useCallback } from 'react';

/**
 * Reusable camera capture component.
 * Shows live preview and captures frames on demand.
 */
export default function CameraCapture({ onCapture, numFrames = 1, captureDelay = 1000 }) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [isStreaming, setIsStreaming] = useState(false);
  const [error, setError] = useState(null);
  const [capturing, setCapturing] = useState(false);
  const [captureProgress, setCaptureProgress] = useState({ current: 0, total: 0 });

  // Start camera stream
  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user'
        }
      });
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        setIsStreaming(true);
        setError(null);
      }
    } catch (err) {
      setError('Camera access denied. Please allow camera permissions.');
      console.error('Camera error:', err);
    }
  };

  // Stop camera stream
  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const tracks = videoRef.current.srcObject.getTracks();
      tracks.forEach(track => track.stop());
      videoRef.current.srcObject = null;
      setIsStreaming(false);
    }
  };

  // Capture single frame
  const captureFrame = useCallback(() => {
    if (!videoRef.current || !canvasRef.current) return null;

    const video = videoRef.current;
    const canvas = canvasRef.current;
    
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0);
    
    return new Promise((resolve) => {
      canvas.toBlob((blob) => {
        resolve(blob);
      }, 'image/jpeg', 0.95);
    });
  }, []);

  // Capture multiple frames with delay
  const captureMultipleFrames = useCallback(async () => {
    if (!onCapture || numFrames <= 1) {
      const blob = await captureFrame();
      if (onCapture) onCapture([blob]);
      return;
    }

    setCapturing(true);
    setCaptureProgress({ current: 0, total: numFrames });
    
    const capturedBlobs = [];
    
    for (let i = 0; i < numFrames; i++) {
      // Wait for delay between captures
      await new Promise(resolve => setTimeout(resolve, captureDelay));
      
      const blob = await captureFrame();
      if (blob) {
        capturedBlobs.push(blob);
        setCaptureProgress({ current: i + 1, total: numFrames });
      }
    }
    
    setCapturing(false);
    setCaptureProgress({ current: 0, total: 0 });
    
    if (capturedBlobs.length > 0 && onCapture) {
      onCapture(capturedBlobs);
    }
  }, [captureFrame, onCapture, numFrames, captureDelay]);

  // Auto-start camera on mount
  useState(() => {
    startCamera();
    return () => stopCamera();
  });

  return (
    <div className="flex flex-col items-center space-y-4">
      {/* Video Preview */}
      <div className="relative bg-gray-900 rounded-lg overflow-hidden" style={{ width: 320, height: 240 }}>
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          className="w-full h-full object-cover"
        />
        
        {/* Capturing overlay */}
        {capturing && (
          <div className="absolute inset-0 bg-black bg-opacity-50 flex items-center justify-center">
            <div className="text-white text-center">
              <div className="text-2xl font-bold mb-2">
                Frame {captureProgress.current}/{captureProgress.total}
              </div>
              <div className="w-48 h-2 bg-gray-700 rounded-full overflow-hidden">
                <div 
                  className="h-full bg-green-500 transition-all duration-300"
                  style={{ width: `${(captureProgress.current / captureProgress.total) * 100}%` }}
                />
              </div>
            </div>
          </div>
        )}
        
        {/* Error overlay */}
        {error && (
          <div className="absolute inset-0 bg-red-900 bg-opacity-75 flex items-center justify-center p-4">
            <p className="text-white text-center text-sm">{error}</p>
          </div>
        )}
      </div>

      {/* Hidden canvas for frame capture */}
      <canvas ref={canvasRef} className="hidden" />

      {/* Controls */}
      <div className="flex space-x-3">
        {!isStreaming ? (
          <button
            onClick={startCamera}
            className="px-4 py-2 bg-blue-600 text-white rounded-lg hover:bg-blue-700 transition"
          >
            Start Camera
          </button>
        ) : (
          <>
            {numFrames > 1 ? (
              <button
                onClick={captureMultipleFrames}
                disabled={capturing}
                className={`px-4 py-2 rounded-lg transition ${
                  capturing 
                    ? 'bg-gray-400 cursor-not-allowed' 
                    : 'bg-green-600 text-white hover:bg-green-700'
                }`}
              >
                {capturing ? 'Capturing...' : `Capture ${numFrames} Frames`}
              </button>
            ) : (
              <button
                onClick={async () => {
                  const blob = await captureFrame();
                  if (onCapture) onCapture([blob]);
                }}
                className="px-4 py-2 bg-green-600 text-white rounded-lg hover:bg-green-700 transition"
              >
                Capture Photo
              </button>
            )}
            
            <button
              onClick={stopCamera}
              className="px-4 py-2 bg-red-600 text-white rounded-lg hover:bg-red-700 transition"
            >
              Stop
            </button>
          </>
        )}
      </div>
    </div>
  );
}
