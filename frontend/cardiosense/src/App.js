import React, { useState } from 'react';
import Overview from './pages/Overview';
import UploadECG from './pages/UploadECG';
import Analysis from './pages/Analysis';
import ModelInfo from './pages/ModelInfo';
import Evaluation from './pages/Evaluation';
import './App.css';

const tabs = ['Overview', 'Upload ECG', 'Analysis', 'Model', 'Evaluation'];

function App() {
  const [activeTab, setActiveTab] = useState('Overview');
  const [predictionResult, setPredictionResult] = useState(null);

  return (
    <div className="app">
      <header className="header">
        <div className="header-left">
          <span className="logo">❤️</span>
          <div>
            <h1>Cardio<span style={{ color: '#b1253a' }}>Sense AI</span></h1>
            <p>AI-Based ECG Heart Attack Risk Detection System</p>
          </div>
        </div>
        <div className="status-badge">🟢 Model Active</div>
      </header>

      <nav className="nav">
        {tabs.map(tab => (
          <button
            key={tab}
            className={`nav-btn ${activeTab === tab ? 'active' : ''}`}
            onClick={() => setActiveTab(tab)}
          >
            {tab}
          </button>
        ))}
      </nav>

      <main className="main">
        {activeTab === 'Overview' && <Overview setActiveTab={setActiveTab} />}
        {activeTab === 'Upload ECG' && <UploadECG setPredictionResult={setPredictionResult} setActiveTab={setActiveTab} />}
        {activeTab === 'Analysis' && <Analysis result={predictionResult} />}
        {activeTab === 'Model' && <ModelInfo />}
        {activeTab === 'Evaluation' && <Evaluation />}
      </main>
    </div>
  );
}

export default App;