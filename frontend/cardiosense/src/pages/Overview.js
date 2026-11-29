import React from 'react';

function Overview({ setActiveTab }) {
  return (
    <div className="page">
      <div className="hero">
        <h2>AI-Based ECG Heart Attack Risk Detection</h2>
        <p>Using Deep Learning (CNN-LSTM) to analyze ECG signals and detect cardiac arrhythmias in real-time</p>
        <button className="btn-primary" onClick={() => setActiveTab('Upload ECG')}>
          🔬 Analyze ECG Signal
        </button>
      </div>

      <div className="cards-grid">
        <div className="card">
          <div className="card-icon">🧠</div>
          <h3>CNN-LSTM Model</h3>
          <p>Hybrid deep learning architecture combining Convolutional and LSTM layers for accurate ECG classification</p>
        </div>
        <div className="card">
          <div className="card-icon">📊</div>
          <h3>98% Accuracy</h3>
          <p>Trained on MIT-BIH Arrhythmia Database with 109,446 ECG samples across 5 cardiac classes</p>
        </div>
        <div className="card">
          <div className="card-icon">⚡</div>
          <h3>Real-Time Analysis</h3>
          <p>Instant prediction with confidence scores and risk level assessment for clinical decision support</p>
        </div>
        <div className="card">
          <div className="card-icon">🏥</div>
          <h3>5 Cardiac Classes</h3>
          <p>Detects Normal, Supraventricular, Ventricular, Fusion, and Unknown rhythm patterns</p>
        </div>
      </div>

      <div className="info-section">
        <h3>How It Works</h3>
        <div className="steps">
          <div className="step"><span>1</span><p>Upload or enter 187 ECG signal values</p></div>
          <div className="step"><span>2</span><p>CNN layers extract morphological features</p></div>
          <div className="step"><span>3</span><p>LSTM layers analyze temporal patterns</p></div>
          <div className="step"><span>4</span><p>Model predicts cardiac class with confidence</p></div>
        </div>
      </div>
    </div>
  );
}

export default Overview;