import React from 'react';
import { RadialBarChart, RadialBar, ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Cell } from 'recharts';
import SignalChart from './SignalChart';

const CLASS_COLORS = { 0: '#22c55e', 1: '#f59e0b', 2: '#ef4444', 3: '#f97316', 4: '#6b7280' };
const RISK_COLORS = { 'Low Risk': '#22c55e', 'Moderate Risk': '#f59e0b', 'High Risk': '#ef4444', 'Unknown': '#6b7280' };

function Analysis({ result }) {
  if (!result) {
    return (
      <div className="page">
        <div className="empty-state">
          <div style={{fontSize:'4rem'}}>📊</div>
          <h3>No Analysis Yet</h3>
          <p>Go to "Upload ECG" tab and analyze a signal first</p>
        </div>
      </div>
    );
  }

  const { predicted_class, class_name, risk_level, confidence, class_probabilities, signal, signal_source } = result;
  const barData = Object.entries(class_probabilities).map(([name, value]) => ({
    name: name.split('(')[0].trim(),
    probability: parseFloat((value * 100).toFixed(1))
  }));

  return (
    <div className="page">
      <h2>ECG Analysis Results</h2>

      <div className="results-grid">
        <div className="result-card main-result" style={{borderColor: RISK_COLORS[risk_level]}}>
          <div className="result-label">Detected Condition</div>
          <div className="result-value">{class_name}</div>
          <div className="risk-badge" style={{background: RISK_COLORS[risk_level]}}>
            {risk_level}
          </div>
        </div>

        <div className="result-card">
          <div className="result-label">Confidence Score</div>
          <div className="confidence-ring">
            <ResponsiveContainer width={150} height={150}>
              <RadialBarChart innerRadius={40} outerRadius={70} data={[{value: confidence*100}]} startAngle={90} endAngle={-270}>
                <RadialBar dataKey="value" fill={RISK_COLORS[risk_level]} cornerRadius={10} />
              </RadialBarChart>
            </ResponsiveContainer>
            <div className="confidence-text">{(confidence * 100).toFixed(1)}%</div>
          </div>
        </div>

        <div className="result-card">
          <div className="result-label">Class Probabilities</div>
          <ResponsiveContainer width="100%" height={180}>
            <BarChart data={barData} margin={{top:5, right:10, left:-20, bottom:5}}>
              <XAxis dataKey="name" tick={{fontSize:10}} />
              <YAxis tick={{fontSize:10}} />
              <Tooltip formatter={(v) => `${v}%`} />
              <Bar dataKey="probability" radius={[4,4,0,0]}>
                {barData.map((_, i) => <Cell key={i} fill={Object.values(CLASS_COLORS)[i]} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {signal && signal.length > 0 && (
        <div style={{ margin: '1.5rem 0' }}>
          <SignalChart
            signal={signal}
            title={signal_source === 'image' ? 'Waveform read from your image' : 'ECG signal'}
            caption={signal_source === 'image'
              ? `${signal.length} points traced from the uploaded picture. Classification used feature matching against reference beats, not this trace directly.`
              : `${signal.length} samples analysed by the model`}
          />
        </div>
      )}

      <div className="advice-box">
        <h4>🏥 Clinical Interpretation</h4>
        {risk_level === 'Low Risk' && <p>✅ Normal sinus rhythm detected. No immediate cardiac concern. Continue regular health monitoring.</p>}
        {risk_level === 'Moderate Risk' && <p>⚠️ Abnormal rhythm pattern detected. Consult a cardiologist for further evaluation.</p>}
        {risk_level === 'High Risk' && <p>🚨 Ventricular arrhythmia detected. Seek immediate medical attention.</p>}
        {risk_level === 'Unknown' && <p>❓ Unclassified rhythm. Additional clinical assessment recommended.</p>}
      </div>
    </div>
  );
}

export default Analysis;