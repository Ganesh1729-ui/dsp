import { useState } from 'react';
import CameraCapture from '../components/CameraCapture';
import { authenticateUser } from '../api/client';

export default function Login() {
  const [username, setUsername] = useState('');
  const [capturedFrame, setCapturedFrame] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleCapture = (blobs) => {
    if (blobs.length > 0) {
      setCapturedFrame(blobs[0]);
    }
  };

  const handleSubmit = async () => {
    if (!username) {
      setError('Please enter your username');
      return;
    }

    if (!capturedFrame) {
      setError('Please capture a face photo');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const form = new FormData();
      form.append('username', username);
      form.append('face_frame', capturedFrame, 'auth_frame.jpg');

      const response = await authenticateUser(form);
      setResult(response);
      
      // Store JWT token
      localStorage.setItem('jwt_token', response.jwt_token);
      localStorage.setItem('user_id', response.user_id);
      localStorage.setItem('username', response.username);
    } catch (err) {
      const detail = err.response?.data?.detail;
      if (typeof detail === 'object') {
        setError(`${detail.reason}: ${detail.threat_flags?.join(', ') || ''}`);
      } else {
        setError(detail || 'Authentication failed. Please try again.');
      }
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-green-50 to-teal-100 flex items-center justify-center p-4">
      <div className="max-w-md w-full bg-white rounded-xl shadow-lg p-8">
        <h1 className="text-2xl font-bold text-gray-800 mb-6 text-center">
          Facial Authentication
        </h1>

        {/* Username Field */}
        <div className="mb-6">
          <label className="block text-sm font-medium text-gray-700 mb-1">
            Username
          </label>
          <input
            type="text"
            value={username}
            onChange={(e) => setUsername(e.target.value)}
            className="w-full px-4 py-2 border border-gray-300 rounded-lg focus:ring-2 focus:ring-green-500 focus:border-transparent"
            placeholder="Enter your username"
          />
        </div>

        {/* Camera Capture */}
        <div className="mb-6">
          <label className="block text-sm font-medium text-gray-700 mb-2">
            Face Verification (capture photo)
          </label>
          <CameraCapture 
            onCapture={handleCapture} 
            numFrames={1}
          />
          {capturedFrame && (
            <p className="text-sm text-green-600 mt-2 text-center">
              ✓ Photo captured
            </p>
          )}
        </div>

        {/* Submit Button */}
        <button
          onClick={handleSubmit}
          disabled={loading}
          className={`w-full py-3 rounded-lg font-semibold transition ${
            loading
              ? 'bg-gray-400 cursor-not-allowed'
              : 'bg-green-600 text-white hover:bg-green-700'
          }`}
        >
          {loading ? (
            <span className="flex items-center justify-center">
              <svg className="animate-spin -ml-1 mr-3 h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
              </svg>
              Processing...
            </span>
          ) : (
            'Authenticate'
          )}
        </button>

        {/* Error Message */}
        {error && (
          <div className="mt-4 p-3 bg-red-100 border border-red-400 text-red-700 rounded-lg text-sm">
            ✗ {error}
          </div>
        )}

        {/* Success Message */}
        {result && (
          <div className="mt-4 space-y-3">
            <div className="p-3 bg-green-100 border border-green-400 text-green-700 rounded-lg">
              <p className="font-semibold">✓ Identity Verified</p>
              <p className="text-sm">Welcome, {result.username}!</p>
            </div>
            
            {/* Confidence Score */}
            <div className="space-y-1">
              <div className="flex justify-between text-sm">
                <span className="text-gray-600">Confidence Score</span>
                <span className="font-medium">{(result.confidence * 100).toFixed(1)}%</span>
              </div>
              <div className="w-full bg-gray-200 rounded-full h-3">
                <div 
                  className="bg-green-500 h-3 rounded-full transition-all"
                  style={{ width: `${result.confidence * 100}%` }}
                />
              </div>
            </div>

            {/* User Info */}
            <div className="p-3 bg-blue-50 rounded-lg text-sm">
              <p className="text-gray-600">User ID: {result.user_id}</p>
              <p className="text-gray-600">Token expires in: {result.expires_in}s</p>
            </div>
          </div>
        )}

        {/* Register Link */}
        <p className="mt-6 text-center text-sm text-gray-600">
          Don't have an account?{' '}
          <a href="/register" className="text-green-600 hover:underline">
            Register
          </a>
        </p>
      </div>
    </div>
  );
}
