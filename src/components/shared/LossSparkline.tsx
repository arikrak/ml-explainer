interface LossSparklineProps {
  trainHistory: number[];
  testHistory?: number[];
  width?: number;
  height?: number;
}

export function LossSparkline({
  trainHistory,
  testHistory = [],
  width = 220,
  height = 56,
}: LossSparklineProps) {
  const pad = 6;
  const maxLen = Math.max(trainHistory.length, testHistory.length, 2);
  const allVals = [...trainHistory, ...testHistory];
  const maxVal = Math.max(0.2, ...allVals);

  const toPath = (arr: number[]) => {
    if (arr.length === 0) return '';
    return arr
      .map((v, i) => {
        const x = pad + (i / Math.max(1, maxLen - 1)) * (width - pad * 2);
        const y = height - pad - (Math.min(v, maxVal) / maxVal) * (height - pad * 2);
        return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  };

  return (
    <svg
      role="img"
      aria-label="Training and test loss over time"
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      style={{
        display: 'block',
        background: '#f8fafc',
        border: '1px solid #e2e8f0',
        borderRadius: 8,
      }}
    >
      <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke="#e2e8f0" />
      {testHistory.length > 1 && (
        <path
          d={toPath(testHistory)}
          fill="none"
          stroke="#ea580c"
          strokeWidth={1.75}
          strokeDasharray="4 3"
        />
      )}
      {trainHistory.length > 1 && (
        <path d={toPath(trainHistory)} fill="none" stroke="#2563eb" strokeWidth={2} />
      )}
      {trainHistory.length === 0 && (
        <text
          x={width / 2}
          y={height / 2 + 4}
          textAnchor="middle"
          fontSize="11"
          fill="#94a3b8"
        >
          Loss curve appears during training
        </text>
      )}
    </svg>
  );
}
