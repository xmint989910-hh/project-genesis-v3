import React, { useMemo, useState } from 'react';
import { Play } from 'lucide-react';
import {
  computeTrueCounterfactual,
  sampleObservational,
  SANDBOX_ENVIRONMENTS,
  trueInterventionalExpectation,
  trueObservationalExpectation,
} from '../engine/sandbox';
import type { EnvironmentId, GenesisState } from '../types/genesis';
import { DualCausalPlot } from './charts/LabCharts';

interface WorldModelLabProps {
  state: GenesisState;
  onEvaluateModels: (envId: EnvironmentId, sampleBudget: number, seed: number) => void;
}

export const WorldModelLab: React.FC<WorldModelLabProps> = ({ state, onEvaluateModels }) => {
  const [envId, setEnvId] = useState<EnvironmentId>('thermal_valve');
  const [probeX, setProbeX] = useState<number>(7.0);
  const [cfX, setCfX] = useState<number>(2.0);
  const [sampleBudget, setSampleBudget] = useState<number>(80);
  const [seed, setSeed] = useState<number>(42);
  const [showGraphSurgery, setShowGraphSurgery] = useState<boolean>(true);

  const env = SANDBOX_ENVIRONMENTS[envId];

  const { obsCurve, doCurve, scatter, factualSample } = useMemo(() => {
    const pts = Array.from({ length: 21 }, (_, i) => i * 0.5);
    const obs = pts.map((x) => ({ x, y: trueObservationalExpectation(envId, x) }));
    const doo = pts.map((x) => ({ x, y: trueInterventionalExpectation(envId, x) }));
    const samples = sampleObservational(envId, 45, seed);
    return {
      obsCurve: obs,
      doCurve: doo,
      scatter: samples.map((s) => ({ x: s.x, y: s.y })),
      factualSample: samples[0],
    };
  }, [envId, seed]);

  const obsVal = trueObservationalExpectation(envId, probeX);
  const doVal = trueInterventionalExpectation(envId, probeX);
  const divergence = Number((obsVal - doVal).toFixed(3));
  const cfResult = computeTrueCounterfactual(envId, factualSample, cfX);

  const latestEvals = state.worldModelEvaluations
    .filter((ev) => ev.environmentId === envId)
    .slice(0, 3);

  const approachLabel = (key: string) => {
    if (key === 'continuous_predictive') return 'Approach 1: Continuous Predictive P(Y | X)';
    if (key === 'discrete_causal') return 'Approach 2: Discrete Programmatic Causal SCM';
    return 'Approach 3: Hybrid Neural-Symbolic Model';
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">World Model Laboratory</h1>
          <p className="text-sm text-slate-600 mt-1">
            Explicitly distinguish observational correlation{' '}
            <code className="font-mono text-slate-900">P(Y | X)</code> from causal intervention{' '}
            <code className="font-mono text-slate-900">P(Y | do(X))</code>, run counterfactual simulations, and compare competing world-model architectures under matched sample budgets.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 border border-slate-200 self-start">
          {Object.values(SANDBOX_ENVIRONMENTS).map((e) => (
            <button
              key={e.id}
              type="button"
              onClick={() => setEnvId(e.id)}
              className={`px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
                envId === e.id
                  ? 'bg-white text-slate-900 border border-slate-200'
                  : 'text-slate-600 hover:text-slate-900 border border-transparent'
              }`}
            >
              {e.name}
            </button>
          ))}
        </div>
      </div>

      {/* DAG + Dual Causal Curve */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6 items-stretch">
        {/* Causal Graph */}
        <section className="bg-white border border-slate-200 p-6 flex flex-col justify-between space-y-4">
          <div className="flex items-start justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Structural Causal Graph — {env.name}
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">{env.domain}</p>
            </div>
            <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer shrink-0">
              <input
                type="checkbox"
                checked={showGraphSurgery}
                onChange={(e) => setShowGraphSurgery(e.target.checked)}
                className="accent-teal-700"
              />
              <span>Show do({env.treatmentVar}) surgery</span>
            </label>
          </div>

          <svg viewBox="0 0 480 215" className="w-full h-auto block" role="img" aria-label={`Causal DAG for ${env.name}`}>
            <defs>
              <marker id="wm-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#334155" />
              </marker>
              <marker id="wm-arrow-cut" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#CBD5E1" />
              </marker>
            </defs>

            {env.edges.map((edge) => {
              const from = env.nodes.find((n) => n.id === edge.from)!;
              const to = env.nodes.find((n) => n.id === edge.to)!;
              const isCut = showGraphSurgery && edge.to === env.treatmentVar;
              const isDirectXY = edge.from === 'X' && edge.to === 'Y';
              const midX = (from.x + to.x) / 2;
              const midY = isDirectXY ? from.y + 42 : (from.y + to.y) / 2 - 8;

              if (isDirectXY) {
                return (
                  <g key={`${edge.from}-${edge.to}`}>
                    <path
                      d={`M ${from.x} ${from.y + 20} Q ${midX} ${from.y + 58} ${to.x} ${to.y + 20}`}
                      fill="none"
                      stroke="#0F766E"
                      strokeWidth={1.6}
                      markerEnd="url(#wm-arrow)"
                    />
                    <text x={midX} y={from.y + 52} textAnchor="middle" className="fill-teal-800 text-[10px] font-mono">
                      {edge.weight > 0 ? '+' : ''}{edge.weight}
                    </text>
                  </g>
                );
              }

              const dx = to.x - from.x;
              const dy = to.y - from.y;
              const d = Math.hypot(dx, dy) || 1;
              const x2 = to.x - (dx / d) * 32;
              const y2 = to.y - (dy / d) * 24;

              return (
                <g key={`${edge.from}-${edge.to}`}>
                  <line
                    x1={from.x}
                    y1={from.y}
                    x2={x2}
                    y2={y2}
                    stroke={isCut ? '#CBD5E1' : '#334155'}
                    strokeWidth={isCut ? 1.2 : 1.6}
                    strokeDasharray={isCut ? '4 4' : undefined}
                    markerEnd={isCut ? 'url(#wm-arrow-cut)' : 'url(#wm-arrow)'}
                  />
                  <text
                    x={midX}
                    y={midY}
                    textAnchor="middle"
                    className={`text-[10px] font-mono ${isCut ? 'fill-rose-600' : 'fill-slate-600'}`}
                  >
                    {isCut ? 'cut by do(X)' : `${edge.weight > 0 ? '+' : ''}${edge.weight}`}
                  </text>
                </g>
              );
            })}

            {env.nodes.map((node) => (
              <g key={node.id} transform={`translate(${node.x - 56}, ${node.y - 20})`}>
                <rect
                  width={112}
                  height={40}
                  rx={2}
                  fill={
                    node.role === 'treatment'
                      ? '#0F766E'
                      : node.role === 'confounder'
                      ? '#FFFBEB'
                      : node.role === 'noise_trap'
                      ? '#F8FAFC'
                      : '#FFFFFF'
                  }
                  stroke={
                    node.role === 'treatment'
                      ? '#0F766E'
                      : node.role === 'confounder'
                      ? '#D97706'
                      : '#64748B'
                  }
                  strokeDasharray={node.observed ? undefined : '4 2'}
                />
                <text
                  x={56}
                  y={16}
                  textAnchor="middle"
                  className={`text-[10px] font-semibold ${
                    node.role === 'treatment' ? 'fill-white' : 'fill-slate-900'
                  }`}
                >
                  {node.label}
                </text>
                <text
                  x={56}
                  y={30}
                  textAnchor="middle"
                  className={`text-[9px] font-mono ${
                    node.role === 'treatment' ? 'fill-teal-100' : 'fill-slate-500'
                  }`}
                >
                  {node.observed ? node.role.replace('_', ' ') : 'unobserved'}
                </text>
              </g>
            ))}
          </svg>

          <div className="bg-slate-50 border border-slate-200 p-3.5 text-[11px] font-mono text-slate-700 space-y-1">
            {env.equations.map((eq) => (
              <div key={eq}>{eq}</div>
            ))}
          </div>
        </section>

        {/* Observational vs Interventional Curve */}
        <section className="bg-white border border-slate-200 p-6 flex flex-col justify-between space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                P(Y | X) vs. P(Y | do(X)) Divergence
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                A predictive correlation is never automatically classified as causal.
              </p>
            </div>
            <div className="flex items-center gap-3 text-xs font-mono">
              <span className="text-amber-700">╌ P(Y|X) obs</span>
              <span className="text-teal-800 font-semibold">― P(Y|do(X))</span>
            </div>
          </div>

          <DualCausalPlot
            xMin={0}
            xMax={10}
            xLabel={`${env.treatmentVar} (Treatment value)`}
            yLabel={`${env.outcomeVar} (Outcome)`}
            obsCurve={obsCurve}
            doCurve={doCurve}
            selectedX={probeX}
            samples={scatter}
          />

          <div className="space-y-3 border-t border-slate-100 pt-3">
            <div>
              <div className="flex items-baseline justify-between text-xs mb-1">
                <label htmlFor="wm-probe-x" className="font-medium text-slate-700">
                  Probe value x
                </label>
                <span className="font-mono tabular-nums font-semibold text-slate-900">
                  x = {probeX.toFixed(1)}
                </span>
              </div>
              <input
                id="wm-probe-x"
                type="range"
                min={0}
                max={10}
                step={0.5}
                value={probeX}
                onChange={(e) => setProbeX(Number(e.target.value))}
                className="w-full accent-teal-700"
              />
            </div>

            <div className="grid grid-cols-3 border border-slate-200 divide-x divide-slate-200 text-xs font-mono tabular-nums">
              <div className="p-2.5">
                <p className="text-[11px] font-sans text-slate-500">E[Y | X={probeX}]</p>
                <p className="text-sm font-semibold text-amber-800 mt-0.5">{obsVal}</p>
              </div>
              <div className="p-2.5">
                <p className="text-[11px] font-sans text-slate-500">E[Y | do(X={probeX})]</p>
                <p className="text-sm font-semibold text-teal-800 mt-0.5">{doVal}</p>
              </div>
              <div className="p-2.5">
                <p className="text-[11px] font-sans text-slate-500">Confounding Gap</p>
                <p className="text-sm font-semibold text-slate-900 mt-0.5">
                  {divergence > 0 ? '+' : ''}{divergence}
                </p>
              </div>
            </div>
          </div>
        </section>
      </div>

      {/* Counterfactual Abduction-Action-Prediction Simulator */}
      <section className="bg-white border border-slate-200 p-6 space-y-4">
        <div className="flex flex-col md:flex-row md:items-baseline justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Counterfactual Simulation (Abduction → Action → Prediction)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Hold the unobserved latent state (Z = {factualSample.z.toFixed(2)}, ε_Y = {factualSample.epsY.toFixed(2)}) fixed from factual sample #1 (seed {seed}) and ask: &ldquo;What would Y have been had X been set to x&prime;?&rdquo;
            </p>
          </div>
          <span className="text-xs font-mono text-slate-500 tabular-nums">
            Factual: X={factualSample.x.toFixed(2)}, Y={factualSample.y.toFixed(2)}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 items-center">
          <div className="md:col-span-2">
            <div className="flex justify-between text-xs mb-1">
              <label htmlFor="wm-cf-x" className="font-medium text-slate-700">
                Counterfactual action x&prime;
              </label>
              <span className="font-mono tabular-nums font-semibold">x&prime; = {cfX.toFixed(1)}</span>
            </div>
            <input
              id="wm-cf-x"
              type="range"
              min={0}
              max={10}
              step={0.5}
              value={cfX}
              onChange={(e) => setCfX(Number(e.target.value))}
              className="w-full accent-teal-700"
            />
          </div>
          <div className="bg-slate-50 border border-slate-200 p-3 font-mono text-xs tabular-nums">
            <div className="text-slate-500 font-sans">Counterfactual Y(x&prime;)</div>
            <div className="text-base font-semibold text-slate-900 mt-0.5">{cfResult.counterfactualY}</div>
          </div>
          <div className="bg-slate-50 border border-slate-200 p-3 font-mono text-xs tabular-nums">
            <div className="text-slate-500 font-sans">Individual Effect ΔY</div>
            <div className="text-base font-semibold text-teal-800 mt-0.5">
              {cfResult.deltaY > 0 ? '+' : ''}{cfResult.deltaY}
            </div>
          </div>
        </div>
      </section>

      {/* Side-by-Side Model Comparison Under Identical Budget */}
      <section className="bg-white border border-slate-200">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Matched-Budget World Model Comparison
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Compare Continuous Predictive, Discrete Programmatic Causal, and Hybrid models using identical total sample counts and held-out test sets.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <label className="inline-flex items-center gap-1.5 text-xs text-slate-700">
              <span>Budget</span>
              <input
                type="number"
                min={24}
                max={400}
                value={sampleBudget}
                onChange={(e) => setSampleBudget(Math.max(24, Number(e.target.value) || 60))}
                className="w-16 px-2 py-1 border border-slate-300 font-mono text-xs tabular-nums"
              />
            </label>
            <label className="inline-flex items-center gap-1.5 text-xs text-slate-700">
              <span>Seed</span>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value) || 42)}
                className="w-16 px-2 py-1 border border-slate-300 font-mono text-xs tabular-nums"
              />
            </label>
            <button
              type="button"
              onClick={() => onEvaluateModels(envId, sampleBudget, seed)}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium text-white bg-teal-700 hover:bg-teal-800 cursor-pointer whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5" />
              Run Comparison
            </button>
          </div>
        </div>

        {latestEvals.length === 0 ? (
          <div className="p-8 text-center text-xs text-slate-500">
            No world-model evaluation executed yet for {env.name}. Click &ldquo;Run Comparison&rdquo; to evaluate all 3 approaches live.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                  <th className="py-2.5 px-6">Model Approach</th>
                  <th className="py-2.5 px-4 text-right">Est. do(X) Slope</th>
                  <th className="py-2.5 px-4 text-right">True Slope</th>
                  <th className="py-2.5 px-4 text-right">Obs MAE</th>
                  <th className="py-2.5 px-4 text-right">Int. do(X) MAE</th>
                  <th className="py-2.5 px-4 text-right">Counterfactual MAE</th>
                  <th className="py-2.5 px-4 text-right">Graph F1</th>
                  <th className="py-2.5 px-6 text-right">Epist. / Aleat. σ</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                {latestEvals.map((ev) => (
                  <tr key={ev.modelApproach} className="hover:bg-slate-50/70">
                    <td className="py-3 px-6 font-sans font-medium text-slate-900">
                      {approachLabel(ev.modelApproach)}
                    </td>
                    <td className="py-3 px-4 text-right text-slate-800">{ev.estimatedSlopeDo}</td>
                    <td className="py-3 px-4 text-right text-slate-500">{ev.trueCausalSlope}</td>
                    <td className="py-3 px-4 text-right text-slate-700">{ev.observationalMAE}</td>
                    <td
                      className={`py-3 px-4 text-right font-semibold ${
                        ev.modelApproach === 'continuous_predictive' ? 'text-rose-700' : 'text-teal-800'
                      }`}
                    >
                      {ev.interventionalMAE}
                    </td>
                    <td className="py-3 px-4 text-right text-slate-700">{ev.counterfactualMAE}</td>
                    <td className="py-3 px-4 text-right text-slate-700">
                      {(ev.graphRecoveryF1 * 100).toFixed(1)}%
                    </td>
                    <td className="py-3 px-6 text-right text-slate-600">
                      {ev.epistemicUncertainty} / {ev.aleatoricUncertainty}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
