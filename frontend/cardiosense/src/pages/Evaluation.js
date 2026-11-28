import React, { useState, useEffect } from 'react';
import axios from 'axios';

const CARD = {
  background: 'rgba(255,255,255,0.05)',
  borderRadius: '12px',
  padding: '1.25rem',
  border: '1px solid rgba(255,255,255,0.1)'
};

function MetricCard({ label, value }) {
  return (
    <div style={{ ...CARD, textAlign: 'center' }}>
      <div style={{ color: '#94a3b8', fontSize: '13px', marginBottom: '0.5rem' }}>{label}</div>
      <div style={{ color: 'white', fontSize: '28px', fontWeight: '600' }}>{value}</div>
    </div>
  );
}

function Evaluation() {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    axios.get('http://127.0.0.1:5000/metrics')
      .then(res => { setData(res.data); setLoading(false); })
      .catch(() => {
        setError('Cannot connect to backend. Make sure Flask is running on port 5000.');
        setLoading(false);
      });
  }, []);

  const pct = v => (v * 100).toFixed(2) + '%';

  if (loading) {
    return <div style={{ padding: '2rem', color: '#94a3b8' }}>Loading evaluation results...</div>;
  }

  if (error) {
    return (
      <div style={{ padding: '2rem' }}>
        <h2 style={{ color: 'white' }}>Model Evaluation</h2>
        <div style={{ color: '#f87171', marginTop: '1rem' }}>⚠️ {error}</div>
      </div>
    );
  }

  if (!data || !data.evaluated) {
    return (
      <div style={{ padding: '2rem' }}>
        <h2 style={{ color: 'white' }}>Model Evaluation</h2>
        <p style={{ color: '#94a3b8' }}>Performance on held-out test data</p>
        <div style={{ ...CARD, marginTop: '1.5rem', color: '#fbbf24' }}>
          No evaluation results yet. Run <code>python evaluate_model.py</code> in the
          backend folder to generate them.
        </div>
      </div>
    );
  }

  const cm = data.confusion_matrix;
  const names = data.class_names;
  const rowTotals = cm.map(row => row.reduce((a, b) => a + b, 0));
  const maxOff = Math.max(
    1,
    ...cm.flatMap((row, i) => row.filter((_, j) => i !== j))
  );

  const cellStyle = (i, j, v) => {
    const base = {
      padding: '10px 6px',
      textAlign: 'center',
      fontSize: '13px',
      fontVariantNumeric: 'tabular-nums',
      borderRadius: '4px'
    };
    if (i === j) {
      const share = rowTotals[i] ? v / rowTotals[i] : 0;
      return {
        ...base,
        background: `rgba(52, 211, 153, ${0.15 + 0.5 * share})`,
        color: 'white',
        fontWeight: '600'
      };
    }
    if (v === 0) return { ...base, color: '#475569' };
    return {
      ...base,
      background: `rgba(248, 113, 113, ${0.1 + 0.45 * (v / maxOff)})`,
      color: 'white'
    };
  };

  const th = { color: '#94a3b8', fontSize: '12px', fontWeight: '500', padding: '8px 6px' };
  const td = { color: 'white', fontSize: '13px', padding: '10px 6px', fontVariantNumeric: 'tabular-nums' };

  return (
    <div style={{ maxWidth: '1100px', margin: '0 auto', padding: '2rem' }}>
      <h2 style={{ color: 'white', marginBottom: '0.25rem' }}>Model Evaluation</h2>
      <p style={{ color: '#94a3b8', marginBottom: '1.5rem' }}>
        Performance on {data.n_samples.toLocaleString()} held-out heartbeats
        {' · '}source: {data.test_source}
      </p>

      {!data.is_true_holdout && (
        <div style={{
          ...CARD,
          borderColor: 'rgba(251,191,36,0.4)',
          color: '#fbbf24',
          marginBottom: '1.5rem',
          fontSize: '14px'
        }}>
          These rows came from the training file, not a separate test set. If the model was
          trained on all of it, these scores are optimistic.
        </div>
      )}

      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))',
        gap: '1rem',
        marginBottom: '1.5rem'
      }}>
        <MetricCard label="Accuracy" value={pct(data.accuracy)} />
        <MetricCard label="Macro precision" value={pct(data.macro_precision)} />
        <MetricCard label="Macro recall" value={pct(data.macro_recall)} />
        <MetricCard label="Macro F1" value={pct(data.macro_f1)} />
      </div>

      <div style={{
        display: 'grid',
        gridTemplateColumns: 'repeat(auto-fit, minmax(380px, 1fr))',
        gap: '1.5rem'
      }}>
        <div style={CARD}>
          <h3 style={{ color: 'white', fontSize: '16px', marginTop: 0, marginBottom: '1rem' }}>
            Confusion matrix
          </h3>
          <div style={{ color: '#94a3b8', fontSize: '12px', marginBottom: '0.75rem' }}>
            Rows = true class · Columns = predicted
          </div>
          <table style={{ width: '100%', borderCollapse: 'separate', borderSpacing: '3px' }}>
            <thead>
              <tr>
                <th style={th}></th>
                {names.map(n => <th key={n} style={th}>{n}</th>)}
              </tr>
            </thead>
            <tbody>
              {cm.map((row, i) => (
                <tr key={i}>
                  <td style={{ ...th, textAlign: 'right' }}>{names[i]}</td>
                  {row.map((v, j) => (
                    <td key={j} style={cellStyle(i, j, v)}>{v.toLocaleString()}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div style={CARD}>
          <h3 style={{ color: 'white', fontSize: '16px', marginTop: 0, marginBottom: '1rem' }}>
            Per-class report
          </h3>
          <table style={{ width: '100%', borderCollapse: 'collapse' }}>
            <thead>
              <tr style={{ borderBottom: '1px solid rgba(255,255,255,0.1)' }}>
                <th style={{ ...th, textAlign: 'left' }}>Class</th>
                <th style={{ ...th, textAlign: 'right' }}>Precision</th>
                <th style={{ ...th, textAlign: 'right' }}>Recall</th>
                <th style={{ ...th, textAlign: 'right' }}>F1</th>
                <th style={{ ...th, textAlign: 'right' }}>Support</th>
              </tr>
            </thead>
            <tbody>
              {data.per_class.map(c => (
                <tr key={c.class} style={{ borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
                  <td style={{ ...td, textAlign: 'left' }}>
                    <span style={{
                      background: 'rgba(59,130,246,0.2)',
                      color: '#93c5fd',
                      padding: '2px 8px',
                      borderRadius: '4px',
                      fontSize: '12px',
                      marginRight: '8px'
                    }}>{c.class}</span>
                    <span style={{ color: '#94a3b8', fontSize: '12px' }}>{c.full_name}</span>
                  </td>
                  <td style={{ ...td, textAlign: 'right' }}>{c.precision.toFixed(3)}</td>
                  <td style={{ ...td, textAlign: 'right' }}>{c.recall.toFixed(3)}</td>
                  <td style={{ ...td, textAlign: 'right' }}>{c.f1.toFixed(3)}</td>
                  <td style={{ ...td, textAlign: 'right', color: '#94a3b8' }}>
                    {c.support.toLocaleString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div style={{ ...CARD, marginTop: '1.5rem' }}>
        <h3 style={{ color: 'white', fontSize: '16px', marginTop: 0, marginBottom: '0.75rem' }}>
          Reading these results
        </h3>
        <ul style={{ color: '#cbd5e1', fontSize: '14px', lineHeight: '1.8', paddingLeft: '1.2rem', margin: 0 }}>
          <li>
            Macro scores average all five classes equally, so the rare classes pull them
            below the overall accuracy.
          </li>
          <li>
            Fusion (F) has the fewest training examples, which is why its precision is the
            lowest of the five.
          </li>
          <li>
            Ventricular (V) beats classified as Normal are the costliest errors, since V is
            the High Risk class.
          </li>
        </ul>
      </div>

      <div style={{ color: '#64748b', fontSize: '12px', marginTop: '1.5rem' }}>
        Research use only · Not for clinical diagnosis
      </div>
    </div>
  );
}

export default Evaluation;