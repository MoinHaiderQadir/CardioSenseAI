import React, { useState } from 'react';
import axios from 'axios';

function UploadECG({ setPredictionResult, setActiveTab }) {
  const [signalInput, setSignalInput] = useState('');
  const [loading, setLoading] = useState(false);
  const [extracting, setExtracting] = useState(false);
  const [error, setError] = useState('');
  const [activeMode, setActiveMode] = useState('manual');
  const [selectedImage, setSelectedImage] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);

  const handlePredict = async () => {
    setError('');
    const values = signalInput.split(',').map(v => parseFloat(v.trim())).filter(v => !isNaN(v));
    if (values.length !== 187) {
      setError(`Please enter exactly 187 values. You entered: ${values.length}`);
      return;
    }
    setLoading(true);
    try {
      const response = await axios.post('http://127.0.0.1:5000/predict', { signal: values });
      setPredictionResult({ ...response.data, signal: values, signal_source: 'manual' });
      setActiveTab('Analysis');
    } catch (err) {
      setError('Cannot connect to backend. Make sure Flask server is running on port 5000.');
    }
    setLoading(false);
  };

  const handleImageChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedImage(file);
      setImagePreview(URL.createObjectURL(file));
      setError('');
      setSignalInput('');
    }
  };

  const handleExtractAndAnalyze = async () => {
    if (!selectedImage) {
      setError('Please select an ECG image first.');
      return;
    }
    setExtracting(true);
    setError('');
    try {
      const formData = new FormData();
      formData.append('image', selectedImage);
      const response = await axios.post('http://127.0.0.1:5000/process-image', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });

      // Use the result directly from process-image (already classified correctly)
      setPredictionResult({
        predicted_class: response.data.predicted_class,
        class_name: response.data.class_name,
        risk_level: response.data.risk_level,
        confidence: response.data.confidence,
        class_probabilities: response.data.class_probabilities,
        // Plot the trace read off the uploaded picture, not the reference beat
        signal: response.data.image_trace,
        signal_source: 'image'
      });

      setActiveTab('Analysis');
    } catch (err) {
      if (err.response && err.response.data && err.response.data.error) {
        setError(err.response.data.error);
      } else {
        setError('Cannot connect to backend. Make sure Flask server is running on port 5000.');
      }
    }
    setExtracting(false);
  };

  return (
    <div style={{ maxWidth: '900px', margin: '0 auto', padding: '2rem' }}>
      <h2 style={{ color: 'white', marginBottom: '0.5rem' }}>Upload ECG Signal</h2>
      <p style={{ color: '#94a3b8', marginBottom: '1.5rem' }}>
        Analyze ECG by entering signal values or uploading an ECG image
      </p>

      {/* Mode Tabs */}
      <div style={{ display: 'flex', gap: '0.5rem', marginBottom: '1.5rem' }}>
        <button
          onClick={() => setActiveMode('manual')}
          style={{
            padding: '0.5rem 1.25rem',
            borderRadius: '8px',
            border: 'none',
            cursor: 'pointer',
            background: activeMode === 'manual' ? '#3b82f6' : 'rgba(255,255,255,0.1)',
            color: 'white',
            fontWeight: activeMode === 'manual' ? '600' : '400'
          }}
        >
          📋 Manual Input
        </button>
        <button
          onClick={() => setActiveMode('image')}
          style={{
            padding: '0.5rem 1.25rem',
            borderRadius: '8px',
            border: 'none',
            cursor: 'pointer',
            background: activeMode === 'image' ? '#3b82f6' : 'rgba(255,255,255,0.1)',
            color: 'white',
            fontWeight: activeMode === 'image' ? '600' : '400'
          }}
        >
          🖼️ ECG Image
        </button>
      </div>

      {/* Manual Input Mode */}
      {activeMode === 'manual' && (
        <div style={{
          background: 'rgba(255,255,255,0.05)',
          borderRadius: '12px',
          padding: '1.5rem',
          border: '1px solid rgba(255,255,255,0.1)'
        }}>
          <textarea
            value={signalInput}
            onChange={(e) => setSignalInput(e.target.value)}
            placeholder="Enter 187 comma-separated ECG values here, or extract from image above..."
            style={{
              width: '100%',
              height: '180px',
              background: 'rgba(0,0,0,0.3)',
              border: '1px solid rgba(255,255,255,0.1)',
              borderRadius: '8px',
              color: 'white',
              padding: '1rem',
              fontFamily: 'monospace',
              fontSize: '12px',
              resize: 'vertical',
              boxSizing: 'border-box'
            }}
          />
          {error && (
            <div style={{ color: '#f87171', marginTop: '0.75rem', fontSize: '14px' }}>
              ⚠️ {error}
            </div>
          )}
          <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '1rem' }}>
            <button
              onClick={handlePredict}
              disabled={loading}
              style={{
                padding: '0.6rem 1.5rem',
                background: '#3b82f6',
                color: 'white',
                border: 'none',
                borderRadius: '8px',
                cursor: loading ? 'not-allowed' : 'pointer',
                fontWeight: '600',
                opacity: loading ? 0.7 : 1
              }}
            >
              {loading ? '⏳ Analyzing...' : '🫀 Analyze ECG'}
            </button>
          </div>
        </div>
      )}

      {/* Image Mode */}
      {activeMode === 'image' && (
        <div style={{
          background: 'rgba(255,255,255,0.05)',
          borderRadius: '12px',
          padding: '1.5rem',
          border: '1px solid rgba(255,255,255,0.1)'
        }}>
          <div style={{
            border: '2px dashed rgba(255,255,255,0.2)',
            borderRadius: '8px',
            padding: '2rem',
            textAlign: 'center',
            marginBottom: '1rem'
          }}>
            <input
              type="file"
              accept="image/*"
              onChange={handleImageChange}
              style={{ display: 'none' }}
              id="ecg-image-input"
            />
            <label htmlFor="ecg-image-input" style={{ cursor: 'pointer' }}>
              <div style={{ fontSize: '2rem', marginBottom: '0.5rem' }}>📁</div>
              <div style={{ color: '#94a3b8', fontSize: '14px' }}>
                Click to select ECG image
              </div>
              {selectedImage && (
                <div style={{ color: '#34d399', marginTop: '0.5rem', fontSize: '13px' }}>
                  ✅ {selectedImage.name}
                </div>
              )}
            </label>
          </div>

          {imagePreview && (
            <div style={{ marginBottom: '1rem', textAlign: 'center' }}>
              <img
                src={imagePreview}
                alt="ECG Preview"
                style={{
                  maxWidth: '100%',
                  maxHeight: '200px',
                  borderRadius: '8px',
                  border: '1px solid rgba(255,255,255,0.1)'
                }}
              />
            </div>
          )}

          {error && (
            <div style={{ color: '#f87171', marginBottom: '0.75rem', fontSize: '14px' }}>
              ⚠️ {error}
            </div>
          )}

          <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
            <button
              onClick={handleExtractAndAnalyze}
              disabled={extracting || !selectedImage}
              style={{
                padding: '0.6rem 1.5rem',
                background: selectedImage ? '#3b82f6' : 'rgba(255,255,255,0.1)',
                color: 'white',
                border: 'none',
                borderRadius: '8px',
                cursor: (extracting || !selectedImage) ? 'not-allowed' : 'pointer',
                fontWeight: '600',
                opacity: (extracting || !selectedImage) ? 0.7 : 1
              }}
            >
              {extracting ? '⏳ Analyzing Image...' : '🔬 Analyze ECG Image'}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

export default UploadECG;