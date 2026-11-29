import React from 'react';

/**
 * ECG waveform preview. Plain SVG, no chart library.
 * Pass a numeric array (187 values from the model input).
 */
function SignalChart({ signal, height = 240, title = 'ECG signal', caption }) {
  if (!signal || signal.length === 0) return null;

  const values = signal.map(Number).filter(v => !isNaN(v));
  if (values.length === 0) return null;

  const W = 640;
  const H = height;
  const padL = 44;
  const padR = 16;
  const padT = 16;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const range = hi - lo || 1;

  const x = i => padL + (i / (values.length - 1)) * plotW;
  const y = v => padT + plotH - ((v - lo) / range) * plotH;

  const points = values.map((v, i) => `${x(i).toFixed(2)},${y(v).toFixed(2)}`).join(' ');

  // Highest point in the trace. This is a simple maximum, not QRS detection.
  let peakIdx = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i] > values[peakIdx]) peakIdx = i;
  }

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map(f => ({
    v: lo + f * range,
    label: (lo + f * range).toFixed(2)
  }));
  const xTicks = [0, 25, 50, 75, 100, 125, 150, 175].filter(t => t < values.length);

  return (
    <div style={{
      background: '#ffffff',
      borderRadius: '12px',
      padding: '1.25rem',
      border: '1px solid #d7dee3'
    }}>
      <h3 style={{ color: '#16222f', fontSize: '16px', marginTop: 0, marginBottom: '0.25rem' }}>
        {title}
      </h3>
      <div style={{ color: '#5a6872', fontSize: '12px', marginBottom: '0.75rem' }}>
        {caption || `${values.length} samples analysed by the model`}
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {yTicks.map((t, i) => (
          <g key={`y${i}`}>
            <line
              x1={padL} x2={W - padR}
              y1={y(t.v)} y2={y(t.v)}
              stroke="#e2e7eb" strokeWidth="1"
            />
            <text
              x={padL - 8} y={y(t.v) + 4}
              fill="#6e7d87" fontSize="11" textAnchor="end"
              fontFamily="system-ui, sans-serif"
            >
              {t.label}
            </text>
          </g>
        ))}

        {xTicks.map(t => (
          <g key={`x${t}`}>
            <line
              x1={x(t)} x2={x(t)}
              y1={padT} y2={padT + plotH}
              stroke="#ffffff" strokeWidth="1"
            />
            <text
              x={x(t)} y={H - 12}
              fill="#6e7d87" fontSize="11" textAnchor="middle"
              fontFamily="system-ui, sans-serif"
            >
              {t}
            </text>
          </g>
        ))}

        <line
          x1={padL} x2={W - padR} y1={padT + plotH} y2={padT + plotH}
          stroke="#c7d0d7" strokeWidth="1"
        />
        <line
          x1={padL} x2={padL} y1={padT} y2={padT + plotH}
          stroke="#c7d0d7" strokeWidth="1"
        />

        <polyline
          points={points}
          fill="none"
          stroke="#0a549c"
          strokeWidth="1.8"
          strokeLinejoin="round"
          strokeLinecap="round"
        />

        <circle cx={x(peakIdx)} cy={y(values[peakIdx])} r="4" fill="#9b1c1c" />
        <text
          x={x(peakIdx)}
          y={y(values[peakIdx]) - 10 < padT + 12
              ? y(values[peakIdx]) + 18
              : y(values[peakIdx]) - 10}
          fill="#9b1c1c" fontSize="11" textAnchor="middle"
          fontFamily="system-ui, sans-serif"
        >
          Peak amplitude
        </text>

        <text
          x={padL + plotW / 2} y={H - 1}
          fill="#6e7d87" fontSize="11" textAnchor="middle"
          fontFamily="system-ui, sans-serif"
        >
          Sample index
        </text>
      </svg>
    </div>
  );
}

export default SignalChart;