import React from 'react';

function ModelInfo() {
  const layers = [
    { name: 'Input Layer', detail: 'Shape: (187, 1) — ECG signal', color: '#0a549c' },
    { name: 'Conv1D (64 filters)', detail: 'Kernel size 5, ReLU activation', color: '#2a6c96' },
    { name: 'BatchNorm + MaxPool + Dropout', detail: 'Normalization & 20% dropout', color: '#2a6c96' },
    { name: 'Conv1D (128 filters)', detail: 'Kernel size 3, ReLU activation', color: '#2a6c96' },
    { name: 'BatchNorm + MaxPool + Dropout', detail: 'Normalization & 20% dropout', color: '#2a6c96' },
    { name: 'LSTM (64 units)', detail: 'Temporal sequence learning', color: '#0a7a8c' },
    { name: 'Dropout (30%)', detail: 'Regularization', color: '#0a7a8c' },
    { name: 'Dense (64)', detail: 'ReLU activation', color: '#11684f' },
    { name: 'Output Dense (5)', detail: 'Softmax — 5 cardiac classes', color: '#96570a' },
  ];

  return (
    <div className="page">
      <h2>Model Architecture</h2>
      <p>CNN-LSTM Hybrid Deep Learning Model for ECG Classification</p>

      <div className="model-grid">
        <div className="model-section">
          <h3>🏗️ Architecture Layers</h3>
          <div className="layers-list">
            {layers.map((layer, i) => (
              <div key={i} className="layer-item" style={{borderLeft: `4px solid ${layer.color}`}}>
                <div className="layer-name">{layer.name}</div>
                <div className="layer-detail">{layer.detail}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="model-section">
          <h3>📋 Model Specifications</h3>
          <div className="specs-table">
            {[
              ['Dataset', 'MIT-BIH Arrhythmia Database'],
              ['Training Samples', '109,446 ECG beats'],
              ['Test Samples', '21,892 ECG beats'],
              ['Input Shape', '187 signal values'],
              ['Classes', '5 cardiac categories'],
              ['Optimizer', 'Adam'],
              ['Loss Function', 'Sparse Categorical Crossentropy'],
              ['Overall Accuracy', '98%'],
              ['Training Epochs', '30 (early stopping)'],
              ['Batch Size', '128'],
            ].map(([k, v]) => (
              <div key={k} className="spec-row">
                <span className="spec-key">{k}</span>
                <span className="spec-val">{v}</span>
              </div>
            ))}
          </div>

          <h3 style={{marginTop:'2rem'}}>🎯 Per-Class Performance</h3>
          <div className="specs-table">
            {[
              ['N — Normal', '99%', '#11684f'],
              ['S — Supraventricular', '80%', '#96570a'],
              ['V — Ventricular', '95%', '#9b1c1c'],
              ['F — Fusion', '76%', '#8a5212'],
              ['Q — Unknown', '99%', '#5a6872'],
            ].map(([cls, acc, color]) => (
              <div key={cls} className="spec-row">
                <span className="spec-key">{cls}</span>
                <span className="spec-val" style={{color, fontWeight:'bold'}}>{acc} F1</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

export default ModelInfo;