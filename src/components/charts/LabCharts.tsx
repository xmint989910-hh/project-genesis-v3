import React from 'react';

export interface BarDatum {
  label: string;
  shortLabel: string;
  mean: number;
  ciLow: number;
  ciHigh: number;
  unit: string;
  highlight?: boolean;
}

/**
 * Horizontal SVG bar chart with 95% confidence interval whiskers and tabular-nums readout.
 */
export const ConfidenceBarChart: React.FC<{
  title: string;
  subtitle?: string;
  data: BarDatum[];
  lowerIsBetter?: boolean;
}> = ({ title, subtitle, data, lowerIsBetter = false }) => {
  if (data.length === 0) return null;
  const maxVal = Math.max(
    1,
    ...data.map((d) => Math.max(Math.abs(d.mean), Math.abs(d.ciHigh)))
  ) * 1.14;

  const rowHeight = 46;
  const labelWidth = 210;
  const chartWidth = 380;
  const valueWidth = 148;
  const totalWidth = labelWidth + chartWidth + valueWidth;
  const totalHeight = data.length * rowHeight + 34;

  const scaleX = (v: number) => Math.max(0, Math.min(chartWidth, (Math.max(0, v) / maxVal) * chartWidth));

  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => ({
    x: t * chartWidth,
    val: (t * maxVal).toFixed(maxVal >= 20 ? 0 : 1),
  }));

  return (
    <div className="w-full overflow-x-auto">
      <div className="flex items-baseline justify-between gap-4 mb-3">
        <div>
          <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
          {subtitle && <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>}
        </div>
        <span className="text-xs font-mono text-slate-500 whitespace-nowrap shrink-0">
          {lowerIsBetter ? 'Lower is better · 95% CI' : 'Higher is better · 95% CI'}
        </span>
      </div>
      <svg
        viewBox={`0 0 ${totalWidth} ${totalHeight}`}
        className="w-full min-w-[540px] h-auto block"
        role="img"
        aria-label={title}
      >
        {/* Vertical gridlines */}
        {ticks.map((t, idx) => (
          <g key={idx} transform={`translate(${labelWidth + t.x}, 0)`}>
            <line
              x1={0}
              y1={8}
              x2={0}
              y2={data.length * rowHeight + 6}
              stroke="#E2E8F0"
              strokeWidth={1}
              strokeDasharray={idx === 0 ? undefined : '2 3'}
            />
            <text
              x={0}
              y={data.length * rowHeight + 24}
              textAnchor="middle"
              className="fill-slate-400 text-[10px] font-mono"
            >
              {t.val}
            </text>
          </g>
        ))}

        {/* Bars & CI whiskers */}
        {data.map((d, i) => {
          const y = 12 + i * rowHeight;
          const barW = scaleX(d.mean);
          const xLow = scaleX(d.ciLow);
          const xHigh = scaleX(d.ciHigh);
          return (
            <g key={d.label} transform={`translate(0, ${y})`}>
              <text
                x={labelWidth - 12}
                y={19}
                textAnchor="end"
                className="fill-slate-700 text-[11px] font-medium"
              >
                {d.shortLabel}
              </text>
              <rect
                x={labelWidth}
                y={6}
                width={Math.max(2, barW)}
                height={18}
                rx={2}
                fill={d.highlight ? '#0F766E' : '#64748B'}
                fillOpacity={d.highlight ? 0.92 : 0.42}
              />
              {/* 95% CI Whisker */}
              <line
                x1={labelWidth + xLow}
                y1={15}
                x2={labelWidth + xHigh}
                y2={15}
                stroke="#0F172A"
                strokeWidth={1.5}
              />
              <line
                x1={labelWidth + xLow}
                y1={11}
                x2={labelWidth + xLow}
                y2={19}
                stroke="#0F172A"
                strokeWidth={1.5}
              />
              <line
                x1={labelWidth + xHigh}
                y1={11}
                x2={labelWidth + xHigh}
                y2={19}
                stroke="#0F172A"
                strokeWidth={1.5}
              />
              <text
                x={labelWidth + chartWidth + 10}
                y={19}
                className="fill-slate-800 text-[11px] font-mono"
              >
                {d.mean} {d.unit} [{d.ciLow}, {d.ciHigh}]
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
};

export interface LineSeries {
  id: string;
  label: string;
  color: string;
  dashed?: boolean;
  points: Array<{ step: number; value: number }>;
}

/**
 * Multi-series SVG line chart for sequential retention curves & exploration learning progress.
 */
export const MultiLineChart: React.FC<{
  title: string;
  xLabel: string;
  yLabel: string;
  series: LineSeries[];
}> = ({ title, xLabel, yLabel, series }) => {
  const valid = series.filter((s) => s.points.length >= 2);
  if (valid.length === 0) return null;

  const allVals = valid.flatMap((s) => s.points.map((p) => p.value));
  const allSteps = valid.flatMap((s) => s.points.map((p) => p.step));
  const minY = Math.max(0, Math.floor((Math.min(...allVals) - 5) / 10) * 10);
  const maxY = Math.min(100, Math.ceil((Math.max(...allVals) + 5) / 10) * 10) || 100;
  const minX = Math.min(...allSteps);
  const maxX = Math.max(...allSteps);

  const w = 640;
  const h = 230;
  const padL = 48;
  const padR = 18;
  const padT = 16;
  const padB = 34;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;

  const sx = (x: number) => padL + ((x - minX) / Math.max(1, maxX - minX)) * innerW;
  const sy = (y: number) => padT + innerH - ((y - minY) / Math.max(1, maxY - minY)) * innerH;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minY + t * (maxY - minY));

  return (
    <div className="w-full overflow-x-auto">
      <div className="flex flex-wrap items-baseline justify-between gap-3 mb-2">
        <h4 className="text-sm font-semibold text-slate-900">{title}</h4>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-slate-600">
          {valid.map((s) => (
            <span key={s.id} className="inline-flex items-center gap-1.5">
              <svg width="16" height="6" aria-hidden="true">
                <line
                  x1="0"
                  y1="3"
                  x2="16"
                  y2="3"
                  stroke={s.color}
                  strokeWidth="2"
                  strokeDasharray={s.dashed ? '3 2' : undefined}
                />
              </svg>
              <span>{s.label}</span>
            </span>
          ))}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        className="w-full min-w-[460px] h-auto block"
        role="img"
        aria-label={title}
      >
        {yTicks.map((yt, i) => (
          <g key={i}>
            <line
              x1={padL}
              y1={sy(yt)}
              x2={w - padR}
              y2={sy(yt)}
              stroke="#E2E8F0"
              strokeWidth={1}
              strokeDasharray={i === 0 ? undefined : '2 3'}
            />
            <text
              x={padL - 8}
              y={sy(yt) + 3.5}
              textAnchor="end"
              className="fill-slate-400 text-[10px] font-mono"
            >
              {yt.toFixed(0)}
            </text>
          </g>
        ))}

        {/* X axis ticks */}
        {valid[0].points.map((pt) => (
          <text
            key={pt.step}
            x={sx(pt.step)}
            y={h - 14}
            textAnchor="middle"
            className="fill-slate-400 text-[10px] font-mono"
          >
            {pt.step}
          </text>
        ))}

        <text
          x={padL + innerW / 2}
          y={h - 2}
          textAnchor="middle"
          className="fill-slate-500 text-[10px]"
        >
          {xLabel}
        </text>
        <text
          x={12}
          y={padT + innerH / 2}
          textAnchor="middle"
          transform={`rotate(-90, 12, ${padT + innerH / 2})`}
          className="fill-slate-500 text-[10px]"
        >
          {yLabel}
        </text>

        {valid.map((s) => {
          const d = s.points
            .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.step).toFixed(1)} ${sy(p.value).toFixed(1)}`)
            .join(' ');
          return (
            <g key={s.id}>
              <path
                d={d}
                fill="none"
                stroke={s.color}
                strokeWidth={2}
                strokeDasharray={s.dashed ? '5 3' : undefined}
              />
              {s.points.map((p) => (
                <circle
                  key={p.step}
                  cx={sx(p.step)}
                  cy={sy(p.value)}
                  r={2.8}
                  fill={s.color}
                />
              ))}
            </g>
          );
        })}
      </svg>
    </div>
  );
};

/**
 * Dual-line plot contrasting observational P(Y | X) with interventional P(Y | do(X)).
 */
export const DualCausalPlot: React.FC<{
  xMin: number;
  xMax: number;
  xLabel: string;
  yLabel: string;
  obsCurve: Array<{ x: number; y: number }>;
  doCurve: Array<{ x: number; y: number }>;
  selectedX: number;
  samples?: Array<{ x: number; y: number }>;
}> = ({ xMin, xMax, xLabel, yLabel, obsCurve, doCurve, selectedX, samples = [] }) => {
  const allY = [
    ...obsCurve.map((p) => p.y),
    ...doCurve.map((p) => p.y),
    ...samples.map((p) => p.y),
  ];
  const minY = Math.min(...allY) - 2;
  const maxY = Math.max(...allY) + 2;
  const w = 520;
  const h = 230;
  const padL = 48;
  const padR = 16;
  const padT = 14;
  const padB = 34;
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;

  const sx = (x: number) => padL + ((x - xMin) / Math.max(0.01, xMax - xMin)) * innerW;
  const sy = (y: number) => padT + innerH - ((y - minY) / Math.max(0.01, maxY - minY)) * innerH;

  const pathOf = (pts: Array<{ x: number; y: number }>) =>
    pts.map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.x).toFixed(1)} ${sy(p.y).toFixed(1)}`).join(' ');

  const yTicks = [0, 0.33, 0.66, 1].map((t) => minY + t * (maxY - minY));

  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className="w-full h-auto block cursor-crosshair"
      role="img"
      aria-label="Observational P(Y|X) versus interventional P(Y|do(X)) curves"
    >
      {yTicks.map((yt, i) => (
        <g key={i}>
          <line x1={padL} y1={sy(yt)} x2={w - padR} y2={sy(yt)} stroke="#E2E8F0" strokeWidth={1} />
          <text x={padL - 8} y={sy(yt) + 3.5} textAnchor="end" className="fill-slate-400 text-[10px] font-mono">
            {yt.toFixed(1)}
          </text>
        </g>
      ))}

      {/* Observational scatter samples */}
      {samples.map((pt, idx) => (
        <circle
          key={idx}
          cx={sx(pt.x)}
          cy={sy(pt.y)}
          r={2.2}
          fill="#94A3B8"
          fillOpacity={0.5}
        />
      ))}

      {/* Active selected X probe hairline */}
      <line
        x1={sx(selectedX)}
        y1={padT}
        x2={sx(selectedX)}
        y2={h - padB}
        stroke="#0F172A"
        strokeWidth={1}
        strokeDasharray="3 3"
      />

      {/* Observational line P(Y|X) */}
      <path d={pathOf(obsCurve)} fill="none" stroke="#B45309" strokeWidth={2} strokeDasharray="5 3" />
      {/* Interventional line P(Y|do(X)) */}
      <path d={pathOf(doCurve)} fill="none" stroke="#0F766E" strokeWidth={2.5} />

      <text x={padL + innerW / 2} y={h - 4} textAnchor="middle" className="fill-slate-500 text-[10px]">
        {xLabel}
      </text>
      <text
        x={12}
        y={padT + innerH / 2}
        textAnchor="middle"
        transform={`rotate(-90, 12, ${padT + innerH / 2})`}
        className="fill-slate-500 text-[10px]"
      >
        {yLabel}
      </text>
    </svg>
  );
};

/**
 * Spider / Radar Calibration Chart so strong average never conceals a weak dimension.
 */
export const CapabilityRadarChart: React.FC<{
  axes: Array<{ label: string; value: number | null }>; // value normalized 0..100
}> = ({ axes }) => {
  const cx = 160;
  const cy = 128;
  const radius = 74;
  const n = axes.length;

  const point = (idx: number, pct: number) => {
    const angle = -Math.PI / 2 + (2 * Math.PI * idx) / n;
    const r = (Math.max(0, Math.min(100, pct)) / 100) * radius;
    return { x: cx + r * Math.cos(angle), y: cy + r * Math.sin(angle) };
  };

  const rings = [25, 50, 75, 100];
  const measuredCount = axes.filter((a) => a.value !== null).length;
  const polygon = axes
    .map((a, i) => {
      const p = point(i, a.value ?? 0);
      return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <div className="space-y-1">
      <svg
        viewBox="0 0 320 256"
        className="w-full max-w-[320px] h-auto block mx-auto"
        role="img"
        aria-label="Capability calibration radar"
      >
        {rings.map((ring) => {
          const pts = axes
            .map((_, i) => {
              const p = point(i, ring);
              return `${p.x.toFixed(1)},${p.y.toFixed(1)}`;
            })
            .join(' ');
          return (
            <polygon
              key={ring}
              points={pts}
              fill="none"
              stroke="#E2E8F0"
              strokeWidth={1}
            />
          );
        })}
        {axes.map((a, i) => {
          const outer = point(i, 100);
          const labelPt = point(i, 130);
          return (
            <g key={a.label}>
              <line x1={cx} y1={cy} x2={outer.x} y2={outer.y} stroke="#CBD5E1" strokeWidth={1} />
              <text
                x={labelPt.x}
                y={labelPt.y + 3}
                textAnchor="middle"
                className="fill-slate-600 text-[9.5px] font-mono"
              >
                {a.label}
              </text>
            </g>
          );
        })}
        {measuredCount >= 3 && (
          <polygon
            points={polygon}
            fill="#0F766E"
            fillOpacity={0.18}
            stroke="#0F766E"
            strokeWidth={2}
          />
        )}
        {axes.map((a, i) => {
          if (a.value === null) return null;
          const p = point(i, a.value);
          return <circle key={a.label} cx={p.x} cy={p.y} r={3.5} fill="#0F766E" />;
        })}
      </svg>
      {measuredCount < 3 && (
        <p className="text-[11px] text-center text-slate-400 font-mono">
          {measuredCount} of {n} axes measured · Run E1–E4 to populate polygon
        </p>
      )}
    </div>
  );
};
