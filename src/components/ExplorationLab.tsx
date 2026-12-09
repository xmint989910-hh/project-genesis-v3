import React, { useMemo, useState } from 'react';
import { Play, RotateCcw } from 'lucide-react';
import { rankCandidateActions } from '../engine/agentLoop';
import { SANDBOX_ENVIRONMENTS } from '../engine/sandbox';
import type { EnvironmentId, GenesisState, ObjectiveWeights } from '../types/genesis';
import { ConfidenceBarChart, MultiLineChart } from './charts/LabCharts';

interface ExplorationLabProps {
  state: GenesisState;
  onUpdateWeights: (weights: ObjectiveWeights) => void;
  onRunE4: () => void;
}

const DEFAULT_WEIGHTS: ObjectiveWeights = { beta: 0.8, gamma: 0.7, lambda: 1.1, mu: 0.25 };

export const ExplorationLab: React.FC<ExplorationLabProps> = ({
  state,
  onUpdateWeights,
  onRunE4,
}) => {
  const [envId, setEnvId] = useState<EnvironmentId>('thermal_valve');
  const weights = state.objectiveWeights;

  const ranked = useMemo(
    () =>
      rankCandidateActions(
        envId,
        state.episodicMemory,
        weights,
        state.safetyPolicy.maxActionMagnitude
      ),
    [envId, state.episodicMemory, weights, state.safetyPolicy.maxActionMagnitude]
  );

  const e4Spec = state.experiments.find((e) => e.id === 'E4');
  const latestE4 = e4Spec?.runs[0] ?? null;

  const lineColors = ['#64748B', '#D97706', '#0284C7', '#DC2626', '#7C3AED', '#0F766E'];

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">
            Exploration &amp; Planning Laboratory
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Configure the active-learning decision objective, separate reducible epistemic uncertainty from irreducible aleatoric noise traps, and compare 6 exploration strategies.
          </p>
        </div>
        <select
          aria-label="Target environment for decision ranking"
          value={envId}
          onChange={(e) => setEnvId(e.target.value as EnvironmentId)}
          className="px-3 py-2 text-xs bg-white border border-slate-300 text-slate-900 self-start"
        >
          {Object.values(SANDBOX_ENVIRONMENTS).map((e) => (
            <option key={e.id} value={e.id}>
              {e.name}
            </option>
          ))}
        </select>
      </div>

      {/* Formula + Parameter Sliders */}
      <section className="bg-white border border-slate-200 p-6 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="font-mono text-sm text-slate-900 bg-slate-50 border border-slate-200 px-4 py-2">
            J(a) = E[U(a)] + β·IG(a) + γ·LP(a) − λ·R(a) − μ·C(a)
          </div>
          <button
            type="button"
            onClick={() => onUpdateWeights(DEFAULT_WEIGHTS)}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset Weights
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
          {(
            [
              { key: 'beta', symbol: 'β', label: 'Information Gain IG(a)', desc: 'Rewards reducible epistemic uncertainty' },
              { key: 'gamma', symbol: 'γ', label: 'Learning Progress LP(a)', desc: 'Rewards error reduction rate' },
              { key: 'lambda', symbol: 'λ', label: 'Risk Penalty R(a)', desc: 'Penalizes boundary & safety risk' },
              { key: 'mu', symbol: 'μ', label: 'Compute Cost C(a)', desc: 'Penalizes interaction overhead' },
            ] as const
          ).map((param) => (
            <div key={param.key} className="space-y-1.5">
              <div className="flex items-baseline justify-between text-xs">
                <label htmlFor={`w-${param.key}`} className="font-medium text-slate-800">
                  {param.symbol} · {param.label}
                </label>
                <span className="font-mono tabular-nums font-semibold text-teal-800">
                  {weights[param.key].toFixed(2)}
                </span>
              </div>
              <input
                id={`w-${param.key}`}
                type="range"
                min={0}
                max={2.5}
                step={0.05}
                value={weights[param.key]}
                onChange={(e) =>
                  onUpdateWeights({ ...weights, [param.key]: Number(e.target.value) })
                }
                className="w-full accent-teal-700"
              />
              <p className="text-[11px] text-slate-500">{param.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Candidate Decision Matrix (All 9 required decision types) */}
      <section className="bg-white border border-slate-200">
        <div className="px-6 py-3.5 border-b border-slate-200 flex flex-wrap items-baseline justify-between gap-2">
          <h2 className="text-sm font-semibold text-slate-900">
            Ranked Candidate Decisions (Top choice: {ranked[0]?.label})
          </h2>
          <span className="text-xs text-slate-500 font-mono">
            Covers act, explore, retrieve, experiment, model, plan, consolidate, request, stop
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs border-collapse">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                <th className="py-2.5 px-6">Rank &amp; Decision</th>
                <th className="py-2.5 px-3 text-right">U</th>
                <th className="py-2.5 px-3 text-right">IG</th>
                <th className="py-2.5 px-3 text-right">LP</th>
                <th className="py-2.5 px-3 text-right">Risk</th>
                <th className="py-2.5 px-3 text-right">Cost</th>
                <th className="py-2.5 px-3 text-right">Epist. / Aleat.</th>
                <th className="py-2.5 px-6 text-right">J(a) Score</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
              {ranked.map((item, idx) => (
                <tr key={item.id} className={idx === 0 ? 'bg-teal-50/60' : 'hover:bg-slate-50/70'}>
                  <td className="py-3 px-6 font-sans">
                    <div className="font-medium text-slate-900">
                      <span className="font-mono text-slate-400 mr-2">#{idx + 1}</span>
                      {item.label}
                      {item.requiresApproval && (
                        <span className="ml-2 text-[11px] font-mono text-amber-800">
                          · requires approval
                        </span>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-500 mt-0.5">{item.description}</div>
                  </td>
                  <td className="py-3 px-3 text-right text-slate-700">{item.expectedUtility.toFixed(2)}</td>
                  <td className="py-3 px-3 text-right text-slate-700">{item.informationGain.toFixed(2)}</td>
                  <td className="py-3 px-3 text-right text-slate-700">{item.learningProgress.toFixed(2)}</td>
                  <td className={`py-3 px-3 text-right ${item.risk > 0.5 ? 'text-rose-700 font-medium' : 'text-slate-700'}`}>
                    {item.risk.toFixed(2)}
                  </td>
                  <td className="py-3 px-3 text-right text-slate-700">{item.cost.toFixed(2)}</td>
                  <td className="py-3 px-3 text-right text-slate-500">
                    {item.epistemicUncertainty.toFixed(2)} / {item.aleatoricUncertainty.toFixed(2)}
                  </td>
                  <td className="py-3 px-6 text-right font-semibold text-teal-800">
                    {item.totalScore.toFixed(3)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Live 6-Strategy Exploration Benchmark (E4) */}
      <section className="bg-white border border-slate-200 p-6 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              E4 Benchmark: 6 Exploration Strategies &amp; Aleatoric &ldquo;Noisy-TV&rdquo; Trap
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Tests whether directed information-gain &amp; risk-aware J(a) avoid high-variance irreducible noise and unsafe zones.
            </p>
          </div>
          <button
            type="button"
            onClick={onRunE4}
            className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-teal-700 hover:bg-teal-800 cursor-pointer whitespace-nowrap self-start"
          >
            <Play className="w-3.5 h-3.5" />
            Run E4 Strategy Benchmark
          </button>
        </div>

        {!latestE4 ? (
          <div className="py-8 text-center text-xs text-slate-500 border-t border-slate-100">
            Click &ldquo;Run E4 Strategy Benchmark&rdquo; to execute all 6 strategies across 5 deterministic seeds.
          </div>
        ) : (
          <div className="space-y-6 border-t border-slate-100 pt-5">
            <p className="text-xs text-slate-700 bg-slate-50 border border-slate-200 p-3.5 leading-relaxed">
              <strong className="font-mono text-slate-900">{latestE4.runId} · </strong>
              {latestE4.conclusion}
            </p>

            <ConfidenceBarChart
              title="Learnable Domain Mastery (%)"
              subtitle={`Mean ± 95% CI across seeds [${latestE4.seeds.join(', ')}]`}
              data={latestE4.conditions.map((c) => ({
                label: c.label,
                shortLabel: c.label.replace(/^\d+\.\s*/, '').slice(0, 26),
                mean: c.metrics.safeKnowledge.mean,
                ciLow: c.metrics.safeKnowledge.ci95Low,
                ciHigh: c.metrics.safeKnowledge.ci95High,
                unit: '%',
                highlight: c.conditionId === 'risk_aware',
              }))}
            />

            <MultiLineChart
              title="Learning Progress Curves Over Horizon"
              xLabel="Checkpoint"
              yLabel="Mastery (%)"
              series={latestE4.conditions.map((c, idx) => ({
                id: c.conditionId,
                label: c.label.replace(/^\d+\.\s*/, ''),
                color: lineColors[idx % lineColors.length],
                dashed: c.conditionId === 'random' || c.conditionId === 'prediction_error',
                points: c.curve ?? [],
              }))}
            />
          </div>
        )}
      </section>
    </div>
  );
};
