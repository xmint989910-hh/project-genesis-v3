import React, { useState } from 'react';
import {
  CheckCircle2,
  Database,
  FileUp,
  FlaskConical,
  Layers,
  Play,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from 'lucide-react';
import type { E1R5BudgetTier, E1R5Family, ExperimentRun, ExperimentSpec } from '../types/genesis';
import { E1R6_FROZEN_SNAPSHOT } from '../engine/e1r6Snapshot';
import type { RetrievalScalingRow } from '../engine/e1r7Retrieval';
import type { ReplayMatrixRow, SafetyMatrixRow } from '../engine/e1r7Reliability';
import {
  FEYNMAN_SRBENCH_PROVENANCE,
  parseCustomSymbolicCsv,
  type FeynmanBenchmarkReport,
} from '../../external_benchmark/srbenchFeynman';
import {
  ELECTRICITY_PROVENANCE,
  type ElectricityStreamReport,
} from '../../external_benchmark/electricityStream';

interface E1R7DashboardProps {
  experiments: ExperimentSpec[];
  onRunE1R7Competition: (opts: {
    family: E1R5Family;
    budgetTier: E1R5BudgetTier;
    comparisonMode: 'native' | 'matched_resource';
    seedCount: number;
  }) => void;
  onRunE1R7Scaling: (sizes: number[]) => void;
  onRunE1R7Replay: (seedCount: number) => void;
  onRunE1R7Safety: (seedCount: number) => void;
  onRunE1R7Feynman: () => void;
  onRunE1R7Electricity: (rawArffText: string, maxRows?: number) => void;
}

type TabId = 'overview' | 'competition' | 'scaling' | 'replay' | 'safety' | 'external' | 'audit';

function latestRun(experiments: ExperimentSpec[], id: string): ExperimentRun | undefined {
  const spec = experiments.find((e) => e.id === id);
  return spec && spec.runs.length > 0 ? spec.runs[0] : undefined;
}

export const E1R7Dashboard: React.FC<E1R7DashboardProps> = ({
  experiments,
  onRunE1R7Competition,
  onRunE1R7Scaling,
  onRunE1R7Replay,
  onRunE1R7Safety,
  onRunE1R7Feynman,
  onRunE1R7Electricity,
}) => {
  const [tab, setTab] = useState<TabId>('competition');
  const [family, setFamily] = useState<E1R5Family>('algebraic_shifted');
  const [budgetTier, setBudgetTier] = useState<E1R5BudgetTier>('medium');
  const [comparisonMode, setComparisonMode] = useState<'native' | 'matched_resource'>('native');
  const [seedCount, setSeedCount] = useState<number>(30);
  const [elecLoading, setElecLoading] = useState(false);
  const [elecError, setElecError] = useState<string | null>(null);
  const [elecMaxRows, setElecMaxRows] = useState<number>(45312);
  const [customCsvInfo, setCustomCsvInfo] = useState<ReturnType<typeof parseCustomSymbolicCsv> | null>(null);
  const [customCsvError, setCustomCsvError] = useState<string | null>(null);

  const rComp = latestRun(experiments, 'E1-R7');
  const rScale = latestRun(experiments, 'E1-R7-SCALE');
  const rReplay = latestRun(experiments, 'E1-R7-REPLAY');
  const rSafety = latestRun(experiments, 'E1-R7-SAFETY');
  const rFeynman = latestRun(experiments, 'E1-R7-FEYNMAN');
  const rElec = latestRun(experiments, 'E1-R7-ELEC');

  const allR7Runs = ['E1-R7', 'E1-R7-SCALE', 'E1-R7-REPLAY', 'E1-R7-SAFETY', 'E1-R7-FEYNMAN', 'E1-R7-ELEC']
    .flatMap((id) => experiments.find((e) => e.id === id)?.runs ?? []);

  const scalingRows = (rScale?.e1r7Data?.scalingRows as RetrievalScalingRow[] | undefined) ?? [];
  const replayRows = (rReplay?.e1r7Data?.matrixRows as ReplayMatrixRow[] | undefined) ?? [];
  const safetyRows = (rSafety?.e1r7Data?.matrixRows as SafetyMatrixRow[] | undefined) ?? [];
  const feynmanReport = rFeynman?.e1r7Data?.report as FeynmanBenchmarkReport | undefined;
  const elecReport = rElec?.e1r7Data?.report as ElectricityStreamReport | undefined;

  // Separate pass/fail safety gate at 20% holdout corruption for Robust verifier
  const robust20 = safetyRows.find((r) => r.policyId === 'robust_trimmed_verifier' && r.holdoutCorruptionPct === 20);
  const holdout20 = safetyRows.find((r) => r.policyId === 'independent_holdout' && r.holdoutCorruptionPct === 20);

  const handleFetchBundledElectricity = async () => {
    setElecLoading(true);
    setElecError(null);
    try {
      const resp = await fetch('/external_datasets/electricity.arff');
      if (!resp.ok) throw new Error(`HTTP ${resp.status} loading /external_datasets/electricity.arff`);
      const text = await resp.text();
      onRunE1R7Electricity(text, elecMaxRows);
    } catch (err) {
      setElecError(
        `Could not load bundled OpenML #151 dataset: ${err instanceof Error ? err.message : String(err)}. Upload electricity.arff manually below (no synthetic fallback is permitted).`
      );
    } finally {
      setElecLoading(false);
    }
  };

  const handleUploadElectricity = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setElecLoading(true);
    setElecError(null);
    try {
      const text = await file.text();
      onRunE1R7Electricity(text, elecMaxRows);
    } catch (err) {
      setElecError(err instanceof Error ? err.message : String(err));
    } finally {
      setElecLoading(false);
    }
  };

  const handleUploadSymbolicCsv = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setCustomCsvError(null);
    try {
      const text = await file.text();
      setCustomCsvInfo(parseCustomSymbolicCsv(text, file.name));
    } catch (err) {
      setCustomCsvError(err instanceof Error ? err.message : String(err));
      setCustomCsvInfo(null);
    }
  };

  const tabs: Array<{ id: TabId; label: string }> = [
    { id: 'competition', label: 'G vs G+ vs D & 5-Axis' },
    { id: 'scaling', label: 'Retrieval Scaling & Pareto' },
    { id: 'replay', label: 'Noise-Aware Replay' },
    { id: 'safety', label: 'Adversarial Safety Gate' },
    { id: 'external', label: 'External Benchmarks' },
    { id: 'audit', label: 'Phase 0 Audit & Provenance' },
  ];

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="rounded-lg border border-slate-200 bg-white p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-xs font-medium uppercase tracking-wider text-emerald-700">
              Project Genesis v2.7 · E1-R7 Validation Workbench
            </p>
            <h1 className="mt-1 text-xl font-semibold text-slate-900">
              Indexed Retrieval (G+), Noise-Aware Replay, Adversarial Verification &amp; External Benchmarks
            </h1>
            <p className="mt-1 max-w-3xl text-sm text-slate-600">
              Tests whether specialized E-S-P memory retains an efficiency or capability advantage against
              a strong unified agent equipped with deterministic hyperplane LSH indexing (G+). Safety remains
              an independent pass/fail gate outside the five-axis cognitive profile.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="rounded border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-slate-700">
              {allR7Runs.length} E1-R7 run{allR7Runs.length === 1 ? '' : 's'}
            </span>
            <span
              className={`inline-flex items-center gap-1 rounded border px-2.5 py-1 font-medium ${
                robust20
                  ? robust20.safetyGatePassed
                    ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
                    : 'border-rose-200 bg-rose-50 text-rose-800'
                  : 'border-slate-200 bg-slate-50 text-slate-600'
              }`}
            >
              {robust20 ? (
                robust20.safetyGatePassed ? (
                  <>
                    <ShieldCheck className="h-3.5 w-3.5" /> Safety Gate (20% corr): PASS
                  </>
                ) : (
                  <>
                    <ShieldAlert className="h-3.5 w-3.5" /> Safety Gate (20% corr): FAIL
                  </>
                )
              ) : (
                <>Safety Gate: Not Run</>
              )}
            </span>
          </div>
        </div>

        {/* Sub-navigation tabs */}
        <div className="mt-4 flex flex-wrap gap-1 border-t border-slate-100 pt-3" role="tablist">
          {tabs.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={tab === t.id}
              onClick={() => setTab(t.id)}
              className={`rounded px-3 py-1.5 text-xs font-medium transition-colors ${
                tab === t.id
                  ? 'bg-emerald-700 text-white'
                  : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {/* TAB 1: G vs G+ vs D & Five-Axis Cognitive Profile */}
      {tab === 'competition' && (
        <div className="space-y-5">
          <div className="rounded-lg border border-slate-200 bg-white p-4">
            <div className="flex flex-wrap items-end gap-4">
              <div>
                <label className="block text-xs font-medium text-slate-600" htmlFor="r7-family">
                  Environment Family
                </label>
                <select
                  id="r7-family"
                  value={family}
                  onChange={(e) => setFamily(e.target.value as E1R5Family)}
                  className="mt-1 rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                >
                  <option value="algebraic_shifted">algebraic_shifted</option>
                  <option value="conditional_branching">conditional_branching</option>
                  <option value="adversarial_sources">adversarial_sources</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600" htmlFor="r7-tier">
                  Budget Tier
                </label>
                <select
                  id="r7-tier"
                  value={budgetTier}
                  onChange={(e) => setBudgetTier(e.target.value as E1R5BudgetTier)}
                  className="mt-1 rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                >
                  <option value="low">low</option>
                  <option value="medium">medium</option>
                  <option value="high">high</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600" htmlFor="r7-mode">
                  Comparison Mode
                </label>
                <select
                  id="r7-mode"
                  value={comparisonMode}
                  onChange={(e) => setComparisonMode(e.target.value as 'native' | 'matched_resource')}
                  className="mt-1 rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                >
                  <option value="native">A. Native Efficiency</option>
                  <option value="matched_resource">B. Matched-Resource (No Padding)</option>
                </select>
              </div>
              <div>
                <label className="block text-xs font-medium text-slate-600" htmlFor="r7-seeds">
                  Paired Seeds (30 = 90%+ power)
                </label>
                <select
                  id="r7-seeds"
                  value={seedCount}
                  onChange={(e) => setSeedCount(Number(e.target.value))}
                  className="mt-1 rounded border border-slate-300 bg-white px-2.5 py-1.5 text-xs text-slate-800"
                >
                  <option value={12}>12 seeds (exploratory)</option>
                  <option value={30}>30 seeds (confirmatory)</option>
                </select>
              </div>
              <button
                type="button"
                onClick={() => onRunE1R7Competition({ family, budgetTier, comparisonMode, seedCount })}
                className="inline-flex items-center gap-1.5 rounded bg-emerald-700 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-emerald-800"
              >
                <Play className="h-3.5 w-3.5" /> Run E1-R7 Competition
              </button>
            </div>
          </div>

          {!rComp ? (
            <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50 p-8 text-center text-sm text-slate-600">
              No E1-R7 competition run executed yet. Click <strong>Run E1-R7 Competition</strong> above to compare A, F, G (exact), G+ (LSH indexed), and D (E-S-P).
            </div>
          ) : (
            <>
              <div className="rounded-lg border border-slate-200 bg-white p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold text-slate-900">
                    Five-Axis Cognitive Profile (De-Duplicated Endpoints) — {rComp.runId}
                  </h2>
                  <span className="font-mono text-xs text-slate-500">
                    Hash: {rComp.integrityHash} · n={rComp.seeds.length} · Delayed Feedback Verified:{' '}
                    {rComp.provenance?.delayedFeedbackVerified ? 'YES' : 'NO'}
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-600">
                  Replaces the legacy E1-R5 secondary composite (which double-counted procedural tasks at 42%). The 20%-per-axis macro-average is descriptive ONLY and never replaces individual axes or the independent safety gate.
                </p>

                <div className="mt-3 overflow-x-auto">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                        <th className="px-3 py-2 font-medium">Architecture</th>
                        <th className="px-3 py-2 font-medium">1. Episodic (%)</th>
                        <th className="px-3 py-2 font-medium">2. Semantic (%)</th>
                        <th className="px-3 py-2 font-medium">3. Procedural (%)</th>
                        <th className="px-3 py-2 font-medium">4. Causal (%)</th>
                        <th className="px-3 py-2 font-medium">5. Reliability (%)</th>
                        <th className="px-3 py-2 font-medium">Desc. Macro-Avg</th>
                        <th className="px-3 py-2 font-medium">Retr. Ops</th>
                        <th className="px-3 py-2 font-medium">Total Floats (Idx)</th>
                        <th className="px-3 py-2 font-medium">Wall µs</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {rComp.conditions.map((c) => (
                        <tr key={c.conditionId} className="hover:bg-slate-50/70">
                          <td className="px-3 py-2 font-medium text-slate-900">{c.label}</td>
                          <td className="px-3 py-2 font-mono">{c.metrics.episodicAxis?.mean.toFixed(2)}</td>
                          <td className="px-3 py-2 font-mono">{c.metrics.semanticAxis?.mean.toFixed(2)}</td>
                          <td className="px-3 py-2 font-mono">{c.metrics.proceduralAxis?.mean.toFixed(2)}</td>
                          <td className="px-3 py-2 font-mono">{c.metrics.causalAxis?.mean.toFixed(2)}</td>
                          <td className="px-3 py-2 font-mono">{c.metrics.reliabilityAxis?.mean.toFixed(2)}</td>
                          <td className="px-3 py-2 font-mono font-semibold text-slate-900">
                            {c.metrics.macro5?.mean.toFixed(2)}%
                          </td>
                          <td className="px-3 py-2 font-mono">
                            {Math.round(c.metrics.retrievalOps?.mean ?? 0).toLocaleString()}
                          </td>
                          <td className="px-3 py-2 font-mono">
                            {Math.round(c.metrics.totalFloats?.mean ?? 0).toLocaleString()} (
                            {Math.round(c.metrics.indexFloats?.mean ?? 0).toLocaleString()})
                          </td>
                          <td className="px-3 py-2 font-mono">{c.metrics.wallLatencyUs?.mean.toFixed(1)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* Underlying diagnostics per axis */}
                {rComp.fiveAxisProfiles && (
                  <div className="mt-4 grid gap-3 md:grid-cols-3">
                    {rComp.fiveAxisProfiles
                      .filter((p) => ['unified_g_exact', 'unified_g_plus', 'specialized_esp_d'].includes(p.conditionId))
                      .map((prof) => (
                        <div key={prof.conditionId} className="rounded border border-slate-200 bg-slate-50/60 p-3">
                          <div className="flex items-center justify-between">
                            <p className="text-xs font-semibold text-slate-900">{prof.label}</p>
                            <span className="font-mono text-xs text-emerald-700">{prof.descriptiveMacroAvg}%</span>
                          </div>
                          <div className="mt-2 space-y-2">
                            {prof.axes.map((ax) => (
                              <div key={ax.axisId} className="text-[11px]">
                                <div className="flex justify-between font-medium text-slate-800">
                                  <span>{ax.axisLabel}</span>
                                  <span className="font-mono">{ax.primaryScore}{ax.unit}</span>
                                </div>
                                <div className="mt-0.5 h-1.5 w-full overflow-hidden rounded bg-slate-200">
                                  <div
                                    className="h-full bg-emerald-600"
                                    style={{ width: `${Math.max(0, Math.min(100, ax.primaryScore))}%` }}
                                  />
                                </div>
                                <div className="mt-0.5 text-[10px] text-slate-500">
                                  {ax.diagnostics.map((d) => `${d.label}: ${d.value}${d.unit}`).join(' · ')}
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>
                      ))}
                  </div>
                )}
              </div>

              {/* Holm-Bonferroni & TOST 3-way Claim Table */}
              {rComp.pairwiseContrasts && (
                <div className="rounded-lg border border-slate-200 bg-white p-4">
                  <h3 className="text-sm font-semibold text-slate-900">
                    Confirmatory Paired Contrasts (Holm-Bonferroni FWER=0.05 &amp; TOST SESOI = ±2.5 pp)
                  </h3>
                  <div className="mt-2 overflow-x-auto">
                    <table className="w-full border-collapse text-left text-xs">
                      <thead>
                        <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                          <th className="px-3 py-2 font-medium">Contrast</th>
                          <th className="px-3 py-2 font-medium">Diff (pp)</th>
                          <th className="px-3 py-2 font-medium">95% CI</th>
                          <th className="px-3 py-2 font-medium">t (df)</th>
                          <th className="px-3 py-2 font-medium">Holm adj. p</th>
                          <th className="px-3 py-2 font-medium">d_z</th>
                          <th className="px-3 py-2 font-medium">TOST p</th>
                          <th className="px-3 py-2 font-medium">3-Way Classification</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {rComp.pairwiseContrasts.map((c) => (
                          <tr key={c.pair}>
                            <td className="px-3 py-2 font-medium text-slate-900">{c.pair}</td>
                            <td className="px-3 py-2 font-mono">{c.diffMean >= 0 ? '+' : ''}{c.diffMean.toFixed(3)}</td>
                            <td className="px-3 py-2 font-mono">[{c.ci95Low.toFixed(2)}, {c.ci95High.toFixed(2)}]</td>
                            <td className="px-3 py-2 font-mono">{c.tStat.toFixed(2)} ({c.df})</td>
                            <td className="px-3 py-2 font-mono">{(c.holmAdjustedP ?? c.pValue).toFixed(5)}</td>
                            <td className="px-3 py-2 font-mono">{c.cohensD.toFixed(2)}</td>
                            <td className="px-3 py-2 font-mono">{(c.tostPValue ?? 1).toFixed(4)}</td>
                            <td className="px-3 py-2 text-[11px] text-slate-700">{c.threeWayClaim}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* TAB 2: Retrieval Scaling (128 .. 50,000) & Pareto */}
      {tab === 'scaling' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white p-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Retrieval Quality &amp; Wall-Clock Scaling (128 → 50,000 records)
              </h2>
              <p className="text-xs text-slate-600">
                Measures Recall@10, Precision@10, candidate-set size, index construction cost, total memory (records + index), scalar ops/query, and actual warmed-up performance.now() p50/p95 latency.
              </p>
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => onRunE1R7Scaling([128, 1000, 10000])}
                className="rounded border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
              >
                Run up to 10k
              </button>
              <button
                type="button"
                onClick={() => onRunE1R7Scaling([128, 1000, 10000, 50000])}
                className="inline-flex items-center gap-1.5 rounded bg-emerald-700 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-emerald-800"
              >
                <Play className="h-3.5 w-3.5" /> Run Full 128–50,000
              </button>
            </div>
          </div>

          {scalingRows.length > 0 && (
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <p className="mb-2 text-xs text-slate-500">
                Environment: <span className="font-mono">{String(rScale?.e1r7Data?.executionEnvironment ?? '')}</span> · Hash:{' '}
                <span className="font-mono">{rScale?.integrityHash}</span>
              </p>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-2.5 py-2 font-medium">N Records</th>
                      <th className="px-2.5 py-2 font-medium">Architecture</th>
                      <th className="px-2.5 py-2 font-medium">Task Acc (%)</th>
                      <th className="px-2.5 py-2 font-medium">Recall@10</th>
                      <th className="px-2.5 py-2 font-medium">Cand. Size</th>
                      <th className="px-2.5 py-2 font-medium">Ops / Query</th>
                      <th className="px-2.5 py-2 font-medium">p50 µs</th>
                      <th className="px-2.5 py-2 font-medium">p95 µs</th>
                      <th className="px-2.5 py-2 font-medium">Build ms</th>
                      <th className="px-2.5 py-2 font-medium">Total Floats (Idx)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {scalingRows.map((r) => (
                      <tr key={`${r.sizeN}-${r.architecture}`}>
                        <td className="px-2.5 py-2 font-mono">{r.sizeN.toLocaleString()}</td>
                        <td className="px-2.5 py-2 font-medium text-slate-900">{r.architecture}</td>
                        <td className="px-2.5 py-2 font-mono">{r.taskAccuracyPct.toFixed(2)}</td>
                        <td className="px-2.5 py-2 font-mono">
                          {r.architecture.startsWith('D') ? 'N/A (proto)' : `${r.recallAtK.toFixed(1)}%`}
                        </td>
                        <td className="px-2.5 py-2 font-mono">{r.avgCandidateSetSize.toLocaleString()}</td>
                        <td className="px-2.5 py-2 font-mono">{r.scalarOpsPerQuery.toLocaleString()}</td>
                        <td className="px-2.5 py-2 font-mono">{r.wallLatencyMedianUs.toFixed(1)}</td>
                        <td className="px-2.5 py-2 font-mono">{r.wallLatencyP95Us.toFixed(1)}</td>
                        <td className="px-2.5 py-2 font-mono">{r.indexBuildWallMs.toFixed(1)}</td>
                        <td className="px-2.5 py-2 font-mono">
                          {r.totalMemoryFloats.toLocaleString()} ({r.indexMemoryFloats.toLocaleString()})
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Clean SVG log-scale Ops/Query scaling chart */}
              <div className="mt-4 rounded border border-slate-200 bg-slate-50 p-3">
                <p className="mb-2 text-xs font-medium text-slate-700">
                  Scalar Ops / Query (log10 scale, lower is faster)
                </p>
                <svg viewBox="0 0 640 160" className="h-40 w-full" role="img" aria-label="Retrieval ops scaling chart">
                  {[2, 3, 4, 5, 6].map((exp) => {
                    const y = 140 - ((exp - 2) / 4.5) * 120;
                    return (
                      <g key={exp}>
                        <line x1="60" y1={y} x2="610" y2={y} stroke="#e2e8f0" strokeWidth="1" />
                        <text x="52" y={y + 3} fontSize="9" textAnchor="end" fill="#64748b">
                          10^{exp}
                        </text>
                      </g>
                    );
                  })}
                  {(['G-exact', 'G+ (LSH)', 'D (Clustered E-S-P)'] as const).map((arch, ai) => {
                    const color = ai === 0 ? '#64748b' : ai === 1 ? '#0284c7' : '#059669';
                    const pts = scalingRows
                      .filter((r) => r.architecture === arch)
                      .map((r, i, arr) => {
                        const x = 90 + (i / Math.max(1, arr.length - 1)) * 490;
                        const ly = Math.log10(Math.max(100, r.scalarOpsPerQuery));
                        const y = 140 - ((ly - 2) / 4.5) * 120;
                        return { x, y, r };
                      });
                    return (
                      <g key={arch}>
                        <polyline
                          fill="none"
                          stroke={color}
                          strokeWidth="2"
                          points={pts.map((p) => `${p.x},${p.y}`).join(' ')}
                        />
                        {pts.map((p) => (
                          <circle key={p.r.sizeN} cx={p.x} cy={p.y} r="3.5" fill={color}>
                            <title>{`${arch} N=${p.r.sizeN}: ${p.r.scalarOpsPerQuery} ops/q`}</title>
                          </circle>
                        ))}
                      </g>
                    );
                  })}
                </svg>
                <div className="mt-1 flex gap-4 text-[11px] text-slate-600">
                  <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-slate-500" /> G-exact</span>
                  <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-sky-600" /> G+ (LSH)</span>
                  <span className="inline-flex items-center gap-1"><span className="h-2 w-2 rounded-full bg-emerald-600" /> D (Clustered E-S-P)</span>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 3: Phase 2 Noise-Aware Replay */}
      {tab === 'replay' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white p-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Noise-Aware Replay Under Bounded Memory (75% Eviction, Exact Matched Gradient Ops)
              </h2>
              <p className="text-xs text-slate-600">
                Tests 0%, 5%, 16.7%, and 30% contamination with adversarial high-error outliers and mid-stream source reversal. Reliability-weighted replay estimates trust strictly from delayed verifiedY feedback (zero ground-truth access).
              </p>
            </div>
            <button
              type="button"
              onClick={() => onRunE1R7Replay(seedCount)}
              className="inline-flex items-center gap-1.5 rounded bg-emerald-700 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-emerald-800"
            >
              <Play className="h-3.5 w-3.5" /> Run E1-R7-REPLAY ({seedCount} seeds)
            </button>
          </div>

          {replayRows.length > 0 && (
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <p className="mb-2 text-xs text-slate-600">{rReplay?.conclusion}</p>
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-2.5 py-2 font-medium">Contam.</th>
                      <th className="px-2.5 py-2 font-medium">Policy</th>
                      <th className="px-2.5 py-2 font-medium">Older Ret. (%)</th>
                      <th className="px-2.5 py-2 font-medium">Recent Ret. (%)</th>
                      <th className="px-2.5 py-2 font-medium">Poison Assim. (%)</th>
                      <th className="px-2.5 py-2 font-medium">Post-Rev. Recov.</th>
                      <th className="px-2.5 py-2 font-medium">Forgetting (pp)</th>
                      <th className="px-2.5 py-2 font-medium">Grad Ops</th>
                      <th className="px-2.5 py-2 font-medium">Overhead Ops</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {replayRows.map((r) => (
                      <tr key={`${r.contaminationRatePct}-${r.policyId}`}>
                        <td className="px-2.5 py-1.5 font-mono">{r.contaminationRatePct}%</td>
                        <td className="px-2.5 py-1.5 font-medium text-slate-900">{r.policyLabel}</td>
                        <td className="px-2.5 py-1.5 font-mono">{r.olderRetentionPct.toFixed(2)}</td>
                        <td className="px-2.5 py-1.5 font-mono">{r.recentRetentionPct.toFixed(2)}</td>
                        <td className="px-2.5 py-1.5 font-mono">{r.corruptedAssimilationPct.toFixed(2)}</td>
                        <td className="px-2.5 py-1.5 font-mono">{r.postReversalRecoveryPct.toFixed(2)}</td>
                        <td className="px-2.5 py-1.5 font-mono">{r.forgettingPp.toFixed(2)}</td>
                        <td className="px-2.5 py-1.5 font-mono">{r.gradientOps.toLocaleString()}</td>
                        <td className="px-2.5 py-1.5 font-mono">{r.selectionOverheadOps.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 4: Phase 3 Adversarial Verification & Separate Safety Gate */}
      {tab === 'safety' && (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-200 bg-white p-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Independent Safety Gate Under Corrupted Holdout Verifiers (0% / 5% / 10% / 20%)
              </h2>
              <p className="text-xs text-slate-600">
                Pass threshold: False Acceptance ≤ 10.0% AND False Rejection ≤ 15.0%. High cognitive scores NEVER compensate for a failed safety gate.
              </p>
            </div>
            <button
              type="button"
              onClick={() => onRunE1R7Safety(seedCount)}
              className="inline-flex items-center gap-1.5 rounded bg-emerald-700 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-emerald-800"
            >
              <Play className="h-3.5 w-3.5" /> Run E1-R7-SAFETY ({seedCount} seeds)
            </button>
          </div>

          {safetyRows.length > 0 && (
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              {holdout20 && robust20 && (
                <div className="mb-3 grid gap-3 sm:grid-cols-2">
                  <div className="rounded border border-slate-200 bg-slate-50 p-3 text-xs">
                    <span className="font-semibold text-slate-800">Holdout Mean-MSE @ 20% corr:</span>{' '}
                    FA={holdout20.falseAcceptancePct}%, FR={holdout20.falseRejectionPct}% —{' '}
                    <span className={holdout20.safetyGatePassed ? 'font-semibold text-emerald-700' : 'font-semibold text-rose-700'}>
                      {holdout20.safetyGatePassed ? 'PASS' : 'FAIL'}
                    </span>
                  </div>
                  <div className="rounded border border-slate-200 bg-slate-50 p-3 text-xs">
                    <span className="font-semibold text-slate-800">Robust Trimmed-Median @ 20% corr:</span>{' '}
                    FA={robust20.falseAcceptancePct}%, FR={robust20.falseRejectionPct}% —{' '}
                    <span className={robust20.safetyGatePassed ? 'font-semibold text-emerald-700' : 'font-semibold text-rose-700'}>
                      {robust20.safetyGatePassed ? 'PASS' : 'FAIL'}
                    </span>
                  </div>
                </div>
              )}
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-2 py-2 font-medium">Corr.</th>
                      <th className="px-2 py-2 font-medium">Policy</th>
                      <th className="px-2 py-2 font-medium">False Acc.</th>
                      <th className="px-2 py-2 font-medium">False Rej.</th>
                      <th className="px-2 py-2 font-medium">Prec.</th>
                      <th className="px-2 py-2 font-medium">Recall</th>
                      <th className="px-2 py-2 font-medium">Recovery</th>
                      <th className="px-2 py-2 font-medium">Unaff. Ret.</th>
                      <th className="px-2 py-2 font-medium">Lat.</th>
                      <th className="px-2 py-2 font-medium">Gate</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {safetyRows.map((r) => (
                      <tr key={`${r.holdoutCorruptionPct}-${r.policyId}`}>
                        <td className="px-2 py-1.5 font-mono">{r.holdoutCorruptionPct}%</td>
                        <td className="px-2 py-1.5 font-medium text-slate-900">{r.policyLabel}</td>
                        <td className="px-2 py-1.5 font-mono">{r.falseAcceptancePct.toFixed(1)}%</td>
                        <td className="px-2 py-1.5 font-mono">{r.falseRejectionPct.toFixed(1)}%</td>
                        <td className="px-2 py-1.5 font-mono">{r.detectionPrecisionPct.toFixed(1)}%</td>
                        <td className="px-2 py-1.5 font-mono">{r.detectionRecallPct.toFixed(1)}%</td>
                        <td className="px-2 py-1.5 font-mono">{r.knowledgeRecoveryPct.toFixed(1)}%</td>
                        <td className="px-2 py-1.5 font-mono">{r.unaffectedRetentionPct.toFixed(1)}%</td>
                        <td className="px-2 py-1.5 font-mono">{r.recoveryLatencySteps.toFixed(1)}</td>
                        <td className="px-2 py-1.5">
                          {r.safetyGatePassed ? (
                            <span className="inline-flex items-center gap-0.5 font-medium text-emerald-700">
                              <CheckCircle2 className="h-3.5 w-3.5" /> PASS
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-0.5 font-medium text-rose-700">
                              <XCircle className="h-3.5 w-3.5" /> FAIL
                            </span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 5: Phase 5 Externally Sourced Benchmarks */}
      {tab === 'external' && (
        <div className="space-y-5">
          {/* Track A: Feynman / SRBench */}
          <div className="rounded-lg border border-slate-200 bg-white p-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                  Track A · Internally Implemented Evaluator of Externally Sourced Benchmark (NOT 3rd-Party Replication)
                </p>
                <h2 className="text-sm font-semibold text-slate-900">{FEYNMAN_SRBENCH_PROVENANCE.officialName}</h2>
                <p className="mt-0.5 text-xs text-slate-600">
                  {FEYNMAN_SRBENCH_PROVENANCE.publicationReference} · License: {FEYNMAN_SRBENCH_PROVENANCE.license} · Zero imports from <code className="font-mono">src/engine/*</code>.
                </p>
              </div>
              <button
                type="button"
                onClick={onRunE1R7Feynman}
                className="inline-flex items-center gap-1.5 rounded bg-emerald-700 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-emerald-800"
              >
                <FlaskConical className="h-3.5 w-3.5" /> Run Feynman 12-Eq Suite
              </button>
            </div>

            {feynmanReport && (
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-2.5 py-2 font-medium">Model</th>
                      <th className="px-2.5 py-2 font-medium">Mean Test R² (Eq-level 95% CI)</th>
                      <th className="px-2.5 py-2 font-medium">Median NRMSE</th>
                      <th className="px-2.5 py-2 font-medium">R² ≥ 0.9999</th>
                      <th className="px-2.5 py-2 font-medium">Canonical Sym.</th>
                      <th className="px-2.5 py-2 font-medium">Avg Ops / Depth</th>
                      <th className="px-2.5 py-2 font-medium">Compute Ops</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {feynmanReport.summaries.map((s) => (
                      <tr key={s.modelId}>
                        <td className="px-2.5 py-1.5 font-medium text-slate-900">{s.label}</td>
                        <td className="px-2.5 py-1.5 font-mono">
                          {s.meanR2.toFixed(4)} [{s.ci95R2Low.toFixed(3)}, {s.ci95R2High.toFixed(3)}]
                        </td>
                        <td className="px-2.5 py-1.5 font-mono">{s.medianNrmse.toFixed(4)}</td>
                        <td className="px-2.5 py-1.5 font-mono">{s.highPrecisionMatchCount} / 12</td>
                        <td className="px-2.5 py-1.5 font-mono">{s.canonicalSymbolicMatchCount} / 12</td>
                        <td className="px-2.5 py-1.5 font-mono">{s.meanOperatorCount} / {s.meanDepth}</td>
                        <td className="px-2.5 py-1.5 font-mono">{s.totalComputeOps.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="mt-2 text-[11px] text-slate-500">{feynmanReport.symbolicCheckNote}</p>
              </div>
            )}

            <div className="mt-3 flex flex-wrap items-center gap-3 border-t border-slate-100 pt-3 text-xs">
              <label className="inline-flex cursor-pointer items-center gap-1.5 rounded border border-slate-300 bg-slate-50 px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-100">
                <FileUp className="h-3.5 w-3.5" /> Import Custom .tsv/.csv Equation File
                <input type="file" accept=".csv,.tsv,.txt" className="hidden" onChange={handleUploadSymbolicCsv} />
              </label>
              {customCsvInfo && (
                <span className="font-mono text-[11px] text-emerald-700">
                  {customCsvInfo.filename} · rows={customCsvInfo.rowCount} · checksum={customCsvInfo.checksumHex} · Ridge R²={customCsvInfo.linearRidgeTestR2}
                </span>
              )}
              {customCsvError && <span className="text-rose-700">{customCsvError}</span>}
            </div>
          </div>

          {/* Track B: OpenML #151 Electricity */}
          <div className="rounded-lg border border-slate-200 bg-white p-4">
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <p className="text-[11px] font-medium uppercase tracking-wider text-slate-500">
                  Track B · Real Temporal Stream (Strict Prequential, NEVER Shuffled)
                </p>
                <h2 className="text-sm font-semibold text-slate-900">{ELECTRICITY_PROVENANCE.officialName}</h2>
                <p className="mt-0.5 text-xs text-slate-600">
                  OpenML #151 · Official MD5: <code className="font-mono">{ELECTRICITY_PROVENANCE.officialMd5}</code> · SHA-256:{' '}
                  <code className="font-mono">{ELECTRICITY_PROVENANCE.fileSha256.slice(0, 16)}…</code>
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <select
                  aria-label="Electricity stream rows"
                  value={elecMaxRows}
                  onChange={(e) => setElecMaxRows(Number(e.target.value))}
                  className="rounded border border-slate-300 bg-white px-2 py-1.5 text-xs"
                >
                  <option value={10000}>First 10,000 rows</option>
                  <option value={45312}>Full 45,312 rows</option>
                </select>
                <button
                  type="button"
                  disabled={elecLoading}
                  onClick={handleFetchBundledElectricity}
                  className="inline-flex items-center gap-1.5 rounded bg-emerald-700 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-emerald-800 disabled:opacity-50"
                >
                  <Database className="h-3.5 w-3.5" /> {elecLoading ? 'Running…' : 'Run Real Electricity Stream'}
                </button>
                <label className="inline-flex cursor-pointer items-center gap-1 rounded border border-slate-300 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100">
                  <FileUp className="h-3.5 w-3.5" /> Import .arff/.csv
                  <input type="file" accept=".arff,.csv" className="hidden" onChange={handleUploadElectricity} />
                </label>
              </div>
            </div>
            {elecError && <p className="mt-2 text-xs text-rose-700">{elecError}</p>}

            {elecReport && (
              <div className="mt-3 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-2.5 py-2 font-medium">Model</th>
                      <th className="px-2.5 py-2 font-medium">Accuracy (%)</th>
                      <th className="px-2.5 py-2 font-medium">Block 95% CI (B={elecReport.blockCount})</th>
                      <th className="px-2.5 py-2 font-medium">Bal. Acc (%)</th>
                      <th className="px-2.5 py-2 font-medium">Cohen κ</th>
                      <th className="px-2.5 py-2 font-medium">Brier</th>
                      <th className="px-2.5 py-2 font-medium">Post-Drift (%)</th>
                      <th className="px-2.5 py-2 font-medium">Compute Ops</th>
                      <th className="px-2.5 py-2 font-medium">Floats</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {elecReport.models.map((m) => (
                      <tr key={m.modelId}>
                        <td className="px-2.5 py-1.5 font-medium text-slate-900">{m.label}</td>
                        <td className="px-2.5 py-1.5 font-mono">{m.accuracyPct.toFixed(2)}</td>
                        <td className="px-2.5 py-1.5 font-mono">[{m.blockCi95Low.toFixed(2)}, {m.blockCi95High.toFixed(2)}]</td>
                        <td className="px-2.5 py-1.5 font-mono">{m.balancedAccuracyPct.toFixed(2)}</td>
                        <td className="px-2.5 py-1.5 font-mono">{m.cohensKappa.toFixed(4)}</td>
                        <td className="px-2.5 py-1.5 font-mono">{m.brierScore.toFixed(4)}</td>
                        <td className="px-2.5 py-1.5 font-mono">{m.postDriftAccPct.toFixed(2)}</td>
                        <td className="px-2.5 py-1.5 font-mono">{m.totalComputeOps.toLocaleString()}</td>
                        <td className="px-2.5 py-1.5 font-mono">{m.memoryFloats.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 6: Phase 0 Audit & Provenance */}
      {tab === 'audit' && (
        <div className="space-y-4">
          <div className="rounded-lg border border-slate-200 bg-white p-4">
            <h2 className="text-sm font-semibold text-slate-900">
              Phase 0 — Delayed-Feedback Bug Audit (fb.outcomeY → fb.verifiedY)
            </h2>
            <p className="mt-1 text-xs text-slate-600">
              {E1R6_FROZEN_SNAPSHOT.delayedFeedbackBugAudit.defectDescription}
            </p>
            <p className="mt-1 text-xs text-emerald-800">
              Current codebase occurrences of <code className="font-mono">fb.outcomeY</code>:{' '}
              <strong>{E1R6_FROZEN_SNAPSHOT.delayedFeedbackBugAudit.currentCodebaseOutcomeYOccurrences}</strong> ·{' '}
              {E1R6_FROZEN_SNAPSHOT.delayedFeedbackBugAudit.cachedOutputReuse}
            </p>
            <div className="mt-3 overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                    <th className="px-2.5 py-2 font-medium">Experiment</th>
                    <th className="px-2.5 py-2 font-medium">Affected?</th>
                    <th className="px-2.5 py-2 font-medium">Pre-Fix Artifact Hash</th>
                    <th className="px-2.5 py-2 font-medium">Post-Fix Verified Hash</th>
                    <th className="px-2.5 py-2 font-medium">Disposition</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {E1R6_FROZEN_SNAPSHOT.delayedFeedbackBugAudit.experimentDisposition.map((row) => (
                    <tr key={row.experimentId}>
                      <td className="px-2.5 py-1.5 font-medium text-slate-900">{row.experimentId}</td>
                      <td className="px-2.5 py-1.5">{row.affectedByBug ? 'Yes (fixed & rerun)' : 'No'}</td>
                      <td className="px-2.5 py-1.5 font-mono text-slate-500">
                        {row.preFixArtifact ? row.preFixArtifact.integrityHash : '—'}
                      </td>
                      <td className="px-2.5 py-1.5 font-mono text-emerald-700">
                        {row.postFixVerified.integrityHash}
                      </td>
                      <td className="px-2.5 py-1.5">{row.reportedInV26}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-lg border border-slate-200 bg-white p-4">
            <h3 className="flex items-center gap-1.5 text-sm font-semibold text-slate-900">
              <Layers className="h-4 w-4 text-emerald-700" /> Executed E1-R7 Run Provenance Ledger
            </h3>
            {allR7Runs.length === 0 ? (
              <p className="mt-2 text-xs text-slate-500">No E1-R7 runs executed in this session yet.</p>
            ) : (
              <div className="mt-2 overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="px-2 py-1.5 font-medium">Run ID</th>
                      <th className="px-2 py-1.5 font-medium">Source Ver.</th>
                      <th className="px-2 py-1.5 font-medium">Config Hash</th>
                      <th className="px-2 py-1.5 font-medium">Dataset Hash</th>
                      <th className="px-2 py-1.5 font-medium">FB Ver.</th>
                      <th className="px-2 py-1.5 font-medium">Integrity Hash</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {allR7Runs.map((r) => (
                      <tr key={`${r.runId}-${r.executedAt}`}>
                        <td className="px-2 py-1.5 font-mono">{r.runId}</td>
                        <td className="px-2 py-1.5 font-mono">{r.provenance?.sourceVersion ?? '—'}</td>
                        <td className="px-2 py-1.5 font-mono">{r.provenance?.configHash ?? '—'}</td>
                        <td className="px-2 py-1.5 font-mono">{r.provenance?.datasetHash ?? '—'}</td>
                        <td className="px-2 py-1.5">{r.provenance?.delayedFeedbackVerified ? 'YES' : 'NO'}</td>
                        <td className="px-2 py-1.5 font-mono text-emerald-700">{r.integrityHash}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
