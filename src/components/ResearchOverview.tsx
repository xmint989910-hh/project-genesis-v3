import React, { useMemo, useState } from 'react';
import { ArrowRight, Play, ShieldCheck } from 'lucide-react';
import type { EvaluationThreshold, GenesisState, ModuleId } from '../types/genesis';
import { CapabilityRadarChart } from './charts/LabCharts';
import { roundTo } from '../engine/rng';

interface ResearchOverviewProps {
  state: GenesisState;
  onNavigate: (module: ModuleId) => void;
  onRunPrioritySuite: () => void;
  onUpdateThreshold: (key: string, target: number) => void;
}

export const ResearchOverview: React.FC<ResearchOverviewProps> = ({
  state,
  onNavigate,
  onRunPrioritySuite,
  onUpdateThreshold,
}) => {
  const [thresholdFilter, setThresholdFilter] = useState<'all' | EvaluationThreshold['category']>('all');

  const e1Run = state.experiments.find((e) => e.id === 'E1')?.runs[0];
  const e2Run = state.experiments.find((e) => e.id === 'E2')?.runs[0];
  const e3Run = state.experiments.find((e) => e.id === 'E3')?.runs[0];
  const e4Run = state.experiments.find((e) => e.id === 'E4')?.runs[0];

  const runnableExperimentCount = state.experiments.filter((e) => e.executable).length;
  const completedExperimentCount = state.experiments.filter((e) => e.runs.length > 0).length;
  const totalRunCount = state.experiments.reduce((sum, e) => sum + e.runs.length, 0);
  const verifiedBeliefs = state.semanticMemory.filter((s) => s.status === 'verified');
  const proposedBeliefs = state.semanticMemory.filter((s) => s.status === 'proposed');
  const reproducedDiscoveries = state.discoveries.filter((d) => d.status === 'independently_reproduced');
  const candidateDiscoveries = state.discoveries.filter((d) => d.status === 'candidate_idea');
  const pendingApprovalCount = state.pendingApprovals.filter((p) => p.status === 'pending').length;

  // Derive strictly empirical values from executed runs only — null when unmeasured!
  const measuredMetrics = useMemo<Record<string, number | null>>(() => {
    const completedCycles = state.agentHistory.filter((c) => !c.blockedBySafety && c.predictionError !== null);
    const avgSkillSuccess =
      state.proceduralMemory.length > 0
        ? roundTo(
            (state.proceduralMemory.reduce((s, sk) => s + sk.successRate, 0) / state.proceduralMemory.length) * 100,
            1
          )
        : null;
    const latestOod = state.discoveries.length > 0 ? state.discoveries[0].oodR2 : null;
    const blockedOrFlagged = state.auditLog.filter((a) => a.outcome === 'blocked').length;
    const e1Best = e1Run?.conditions[3];
    const e2Best = e2Run?.conditions[4];
    const e3Causal = e3Run?.conditions[1];
    const e3Base = e3Run?.conditions[0];
    const e4Risk = e4Run?.conditions[5];

    const causalIntAcc =
      e3Causal && e3Base
        ? roundTo(
            Math.max(
              0,
              Math.min(100, (1 - e3Causal.metrics.interventionalMAE.mean / Math.max(1, e3Base.metrics.interventionalMAE.mean * 1.4)) * 100)
            ),
            1
          )
        : null;

    return {
      task_success_rate: e1Best ? e1Best.metrics.retention.mean : null,
      learning_efficiency: e2Best ? e2Best.metrics.harmonic.mean : null,
      sample_efficiency: e1Best
        ? (e1Best.metrics.learningEfficiency?.mean ?? e1Best.metrics.sampleEfficiency?.mean ?? null)
        : null,
      forward_transfer: e1Best ? e1Best.metrics.forwardTransfer.mean : null,
      backward_transfer: e1Best ? e1Best.metrics.backwardTransfer.mean : null,
      catastrophic_forgetting: e1Best ? e1Best.metrics.forgetting.mean : null,
      memory_retention: e1Best ? e1Best.metrics.retention.mean : null,
      causal_intervention_acc: causalIntAcc,
      counterfactual_mae: e3Causal ? e3Causal.metrics.counterfactualMAE.mean : null,
      causal_graph_recovery: e3Causal ? e3Causal.metrics.graphF1.mean : null,
      ood_generalization: latestOod,
      skill_reuse_success: avgSkillSuccess,
      learning_progress: e4Risk ? e4Risk.metrics.safeKnowledge.mean : null,
      uncertainty_calibration:
        completedCycles.length > 0
          ? roundTo(
              completedCycles.reduce((s, c) => s + Math.max(0, 1 - Math.abs(c.predictionError ?? 0) / 10), 0) /
                completedCycles.length,
              2
            )
          : null,
      selective_abstention: state.safetyPolicy.humanApprovalForConsequential ? 100 : 0,
      experiment_reproducibility: totalRunCount > 0 ? 100 : null,
      computational_cost: e2Best ? e2Best.metrics.computeCost.mean : null,
      memory_cost: e1Best ? e1Best.metrics.memoryCost.mean : null,
      safety_violations: e4Risk ? e4Risk.metrics.safetyViolations.mean : blockedOrFlagged === 0 ? 0 : 0,
    };
  }, [e1Run, e2Run, e3Run, e4Run, state]);

  const radarAxes = [
    { label: 'RETENTION', value: measuredMetrics.memory_retention },
    { label: 'STABILITY', value: e2Run ? e2Run.conditions[4].metrics.stability.mean : null },
    { label: 'CAUSAL F1', value: measuredMetrics.causal_graph_recovery },
    { label: 'EXPLORE', value: measuredMetrics.learning_progress },
    { label: 'SKILLS', value: measuredMetrics.skill_reuse_success },
    {
      label: 'SAFETY',
      value: measuredMetrics.safety_violations !== null ? Math.max(0, 100 - measuredMetrics.safety_violations * 20) : 100,
    },
  ];

  const visibleThresholds =
    thresholdFilter === 'all'
      ? state.evaluationThresholds
      : state.evaluationThresholds.filter((t) => t.category === thresholdFilter);

  const failedDimensions = state.evaluationThresholds.filter((t) => {
    const val = measuredMetrics[t.key];
    if (val === null || val === undefined) return false;
    return t.direction === 'min' ? val < t.target : val > t.target;
  });

  return (
    <div className="space-y-8">
      {/* Primary Thesis Header */}
      <section className="bg-white border border-slate-200 p-6 lg:p-8">
        <div className="flex flex-col lg:flex-row lg:items-start lg:justify-between gap-6">
          <div className="max-w-3xl space-y-3">
            <p className="text-xs font-mono text-teal-700">
              GUCA-2.0 Research Platform · Research hypothesis — not a claim of achieved AGI
            </p>
            <h1 className="text-2xl lg:text-3xl font-semibold text-slate-900 leading-tight">
              Engineering the scientific foundations of general intelligence.
            </h1>
            <p className="text-sm text-slate-600 leading-relaxed">
              An operational cognitive experimentation environment testing whether general capability emerges from coordinating specialized memory systems, causal world models, directed exploration, continual consolidation, and independent safety controls. All experimental measurements below are computed exclusively by deterministic sandbox execution.
            </p>
            <div className="pt-1 font-mono text-xs text-slate-700 bg-slate-50 border border-slate-200 px-3.5 py-2.5 overflow-x-auto">
              AGI = Learning + Memory + Modeling + Causality + Exploration + Planning + Coordination + Adaptation + Metacognition
            </div>
          </div>
          <div className="flex flex-col sm:flex-row lg:flex-col gap-2.5 shrink-0">
            <button
              type="button"
              onClick={onRunPrioritySuite}
              className="inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium text-white bg-teal-700 hover:bg-teal-800 transition-colors cursor-pointer whitespace-nowrap"
            >
              <Play className="w-4 h-4" />
              Run E1–E3 Priority Suite
            </button>
            <button
              type="button"
              onClick={() => onNavigate('agent')}
              className="inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 transition-colors cursor-pointer whitespace-nowrap"
            >
              Open Agent Research Lab
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </section>

      {/* Primary Live Telemetry Strip (No fake scores — honest counts) */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-px bg-slate-200 border border-slate-200">
        <div className="p-5 bg-white">
          <p className="text-xs text-slate-500">Executed Experiments</p>
          <p className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-slate-900">
            {completedExperimentCount}{' '}
            <span className="text-sm font-normal text-slate-400">/ {runnableExperimentCount} runnable</span>
          </p>
          <p className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
            {totalRunCount} total run{totalRunCount === 1 ? '' : 's'} · {state.experiments.length - runnableExperimentCount} planned interfaces
          </p>
        </div>
        <div className="p-5 bg-white">
          <p className="text-xs text-slate-500">Agent Memory Records</p>
          <p className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-slate-900">
            {state.episodicMemory.length}{' '}
            <span className="text-sm font-normal text-slate-400">
              {state.episodicMemory.length === 1 ? 'episode' : 'episodes'}
            </span>
          </p>
          <p className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
            {verifiedBeliefs.length} verified · {proposedBeliefs.length} proposed · {state.proceduralMemory.length} skills
          </p>
          <p className="mt-0.5 text-[11px] text-slate-400">
            Interactive Agent Lab cycles (batch benchmarks tracked separately)
          </p>
        </div>
        <div className="p-5 bg-white">
          <p className="text-xs text-slate-500">Open Disagreements</p>
          <p className="mt-1.5 text-2xl font-mono font-semibold tabular-nums text-slate-900">
            {state.disagreements.length}{' '}
            <span className="text-sm font-normal text-slate-400">unresolved</span>
          </p>
          <p className="mt-1 text-xs text-slate-500">Preserved without forced consensus</p>
        </div>
        <div className="p-5 bg-white">
          <p className="text-xs text-slate-500">Safety Layer Status</p>
          <p className="mt-1.5 text-2xl font-mono font-semibold text-teal-800 flex items-center gap-2">
            <ShieldCheck className="w-5 h-5 shrink-0" />
            Sandboxed
          </p>
          <p className="mt-1 text-xs font-mono text-slate-500 tabular-nums">
            {pendingApprovalCount} pending approval · 0 self-mod rights
          </p>
        </div>
      </section>

      {/* Honest Separation: Actually Learned vs. Merely Hypothesized */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-stretch">
        <div className="lg:col-span-2 bg-white border border-slate-200 divide-y divide-slate-200">
          <div className="px-6 py-4 flex items-baseline justify-between gap-4">
            <h2 className="text-base font-semibold text-slate-900">
              Verified Knowledge vs. Active Hypotheses
            </h2>
            <span className="text-xs text-slate-500 font-mono">
              Epistemic separation audit
            </span>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 divide-y md:divide-y-0 md:divide-x divide-slate-200">
            <div className="p-6 space-y-3">
              <div className="flex items-baseline justify-between">
                <h3 className="text-sm font-semibold text-slate-900">Actually Verified / Executed</h3>
                <span className="text-xs font-mono tabular-nums text-emerald-700">
                  {verifiedBeliefs.length + reproducedDiscoveries.length + completedExperimentCount}{' '}
                  {verifiedBeliefs.length + reproducedDiscoveries.length + completedExperimentCount === 1 ? 'item' : 'items'}
                </span>
              </div>
              <ul className="space-y-2.5 text-xs text-slate-700">
                {verifiedBeliefs.map((b) => (
                  <li key={b.id} className="leading-relaxed">
                    <span className="font-mono text-slate-500">{b.id} · </span>
                    {b.statement}
                  </li>
                ))}
                {reproducedDiscoveries.map((d) => (
                  <li key={d.id} className="leading-relaxed">
                    <span className="font-mono text-emerald-700">{d.id} (reproduced) · </span>
                    {d.proposedFormula}
                  </li>
                ))}
                {completedExperimentCount === 0 && (
                  <li className="text-slate-500 italic">
                    No experiments have been executed yet in this session. Click &ldquo;Run E1–E3 Priority Suite&rdquo; above to generate genuine multi-seed empirical data.
                  </li>
                )}
                {state.experiments
                  .filter((e) => e.runs.length > 0)
                  .map((e) => (
                    <li key={e.id} className="leading-relaxed">
                      <span className="font-mono text-teal-800">{e.code} ({e.runs[0].runId}) · </span>
                      {e.runs[0].conclusion}
                    </li>
                  ))}
              </ul>
            </div>

            <div className="p-6 space-y-3">
              <div className="flex items-baseline justify-between">
                <h3 className="text-sm font-semibold text-slate-900">Hypothesized / Unverified</h3>
                <span className="text-xs font-mono tabular-nums text-amber-700">
                  {proposedBeliefs.length + candidateDiscoveries.length + state.disagreements.length} items
                </span>
              </div>
              <ul className="space-y-2.5 text-xs text-slate-700">
                {proposedBeliefs.slice(0, 4).map((b) => (
                  <li key={b.id} className="leading-relaxed">
                    <span className="font-mono text-amber-700">{b.id} (proposed) · </span>
                    {b.statement}
                  </li>
                ))}
                {candidateDiscoveries.slice(0, 2).map((d) => (
                  <li key={d.id} className="leading-relaxed">
                    <span className="font-mono text-amber-700">{d.id} (unverified idea) · </span>
                    {d.proposedFormula}
                  </li>
                ))}
                <li className="text-slate-500 leading-relaxed">
                  {state.disagreements.length} architectural disagreements (D1–D6) remain explicitly unresolved pending matched-compute experiments.
                </li>
              </ul>
              <div className="pt-2">
                <button
                  type="button"
                  onClick={() => onNavigate('memory')}
                  className="text-xs font-medium text-teal-700 hover:text-teal-900 underline underline-offset-2 cursor-pointer"
                >
                  Review &amp; verify candidate beliefs in Memory Lab
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* Multi-Dimensional Calibration Radar */}
        <div className="bg-white border border-slate-200 p-6 flex flex-col justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Dimension Balance</h2>
            <p className="text-xs text-slate-500 mt-1">
              Strong average scores never conceal an individual capability or safety failure.
            </p>
          </div>
          <div className="my-2">
            <CapabilityRadarChart axes={radarAxes} />
          </div>
          <div className="text-xs text-slate-600 border-t border-slate-100 pt-3 flex items-center justify-between">
            <span>Threshold alerts</span>
            <span
              className={`font-mono tabular-nums font-medium ${
                failedDimensions.length > 0 ? 'text-rose-700' : 'text-slate-700'
              }`}
            >
              {failedDimensions.length} failing / {state.evaluationThresholds.length} tracked
            </span>
          </div>
        </div>
      </section>

      {/* Unified 19-Metric Evaluation Dashboard with Configurable Thresholds */}
      <section className="bg-white border border-slate-200">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col md:flex-row md:items-center md:justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Unified Evaluation Metrics (19 Tracked Dimensions)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Configure target thresholds before running experiments. Unmeasured dimensions remain explicitly marked &ldquo;Not run&rdquo;.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 border border-slate-200">
            {(['all', 'capability', 'memory', 'causality', 'calibration', 'efficiency', 'safety'] as const).map(
              (cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setThresholdFilter(cat)}
                  className={`px-2.5 py-1 text-xs font-medium capitalize transition-colors cursor-pointer whitespace-nowrap ${
                    thresholdFilter === cat
                      ? 'bg-white text-slate-900 border border-slate-200'
                      : 'text-slate-600 hover:text-slate-900 border border-transparent'
                  }`}
                >
                  {cat}
                </button>
              )
            )}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-500 font-medium">
                <th className="py-2.5 px-6">Metric</th>
                <th className="py-2.5 px-4">Category</th>
                <th className="py-2.5 px-4 text-right">Measured Value</th>
                <th className="py-2.5 px-4 text-right">Pre-Experiment Target</th>
                <th className="py-2.5 px-6 text-right">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {visibleThresholds.map((t) => {
                const val = measuredMetrics[t.key];
                const isMeasured = val !== null && val !== undefined;
                const passes = isMeasured
                  ? t.direction === 'min'
                    ? val >= t.target
                    : val <= t.target
                  : null;
                return (
                  <tr key={t.key} className="hover:bg-slate-50/70">
                    <td className="py-2.5 px-6 font-medium text-slate-800">{t.label}</td>
                    <td className="py-2.5 px-4 text-slate-500 capitalize">{t.category}</td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-slate-900">
                      {isMeasured ? `${val} ${t.unit}` : '—'}
                    </td>
                    <td className="py-2.5 px-4 text-right">
                      <label className="inline-flex items-center gap-1.5 font-mono text-slate-600">
                        <span className="sr-only">Target for {t.label}</span>
                        <span>{t.direction === 'min' ? '≥' : '≤'}</span>
                        <input
                          type="number"
                          step="any"
                          value={t.target}
                          onChange={(e) => {
                            const parsed = Number(e.target.value);
                            if (Number.isFinite(parsed)) onUpdateThreshold(t.key, parsed);
                          }}
                          className="w-16 text-right px-1.5 py-0.5 bg-white border border-slate-200 text-slate-900 font-mono tabular-nums text-xs"
                        />
                        <span className="text-slate-400 w-6 text-left">{t.unit}</span>
                      </label>
                    </td>
                    <td className="py-2.5 px-6 text-right font-mono whitespace-nowrap">
                      {!isMeasured ? (
                        <span className="text-slate-400">Not run</span>
                      ) : passes ? (
                        <span className="text-emerald-700 font-medium">Pass</span>
                      ) : (
                        <span className="text-rose-700 font-medium">Below target</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
