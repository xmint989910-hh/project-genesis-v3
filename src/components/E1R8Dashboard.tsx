import React, { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  FileWarning,
  FlaskConical,
  Layers,
  Play,
  ShieldAlert,
  Sparkles,
  Upload,
} from 'lucide-react';
import type { E1R5BudgetTier, E1R5Family, ExperimentRun, ExperimentSpec } from '../types/genesis';
import type {
  CorrectedContrastAuditRow,
  E1R7BaselineAuditReport,
} from '../engine/e1r8Audit';
import type { HybridScalingRow } from '../engine/e1r8Hybrid';
import type { InductionModelRow } from '../engine/e1r8Induction';
import type { ElectricityR8Report } from '../../external_benchmark/electricityStreamR8';
import {
  ELECTRICITY_R8_FEATURE_AUDIT,
  ELECTRICITY_R8_PROVENANCE,
} from '../../external_benchmark/electricityStreamR8';
import type {
  FeynmanManifest,
  FeynmanR8Report,
  NoiseConditionId,
} from '../../external_benchmark/feynmanFullR8';
import {
  FEYNMAN_R8_NOISE_LEVELS,
  FROZEN_R8_GRAMMAR_CHECKSUM,
} from '../../external_benchmark/feynmanFullR8';

type TabId = 'audit' | 'competition' | 'hybrid' | 'electricity' | 'feynman' | 'induction';

interface E1R8DashboardProps {
  experiments: ExperimentSpec[];
  onRunAudit: (seed: number) => void;
  onRunCompetition: (opts: {
    family: E1R5Family;
    budgetTier: E1R5BudgetTier;
    comparisonMode: 'native' | 'matched_resource';
    seedCount: number;
  }) => void;
  onRunHybridScaling: (opts: {
    sizes: number[];
    regime: 'batch' | 'stream';
    budgetMode: 'native' | 'matched_resource';
  }) => void;
  onRunElectricity: (rawArffText: string, maxRows?: number) => void;
  onRunFeynman: (
    manifest: FeynmanManifest,
    opts: { maxEquations?: number; noiseLevels: NoiseConditionId[] }
  ) => void;
  onRunInduction: (seedCount: number) => void;
}

function getLatestRun(experiments: ExperimentSpec[], id: string): ExperimentRun | undefined {
  return experiments.find((e) => e.id === id)?.runs[0];
}

function formatNum(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return 'N/A';
  return v.toFixed(digits);
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

function SplitHashBar({ run }: { run?: ExperimentRun }) {
  if (!run?.splitHashes) return null;
  const h = run.splitHashes;
  return (
    <div className="mt-3 grid grid-cols-1 gap-2 rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs sm:grid-cols-4">
      <div>
        <span className="font-semibold text-slate-600">Algorithmic Hash</span>
        <div className="font-mono text-slate-900">{h.algorithmicHash}</div>
        <span className="text-[10px] text-emerald-700">Zero wall-clock dependence</span>
      </div>
      <div>
        <span className="font-semibold text-slate-600">Runtime Profile Hash</span>
        <div className="font-mono text-slate-700">{h.runtimeProfileHash}</div>
        <span className="text-[10px] text-slate-500">Hardware timing / env</span>
      </div>
      <div>
        <span className="font-semibold text-slate-600">Dataset Provenance</span>
        <div className="font-mono text-slate-700">{h.datasetProvenanceHash}</div>
      </div>
      <div>
        <span className="font-semibold text-slate-600">Config Hash</span>
        <div className="font-mono text-slate-700">{h.configHash}</div>
      </div>
    </div>
  );
}

export const E1R8Dashboard: React.FC<E1R8DashboardProps> = ({
  experiments,
  onRunAudit,
  onRunCompetition,
  onRunHybridScaling,
  onRunElectricity,
  onRunFeynman,
  onRunInduction,
}) => {
  const [activeTab, setActiveTab] = useState<TabId>('audit');

  // Competition controls
  const [family, setFamily] = useState<E1R5Family>('algebraic_shifted');
  const [budgetTier, setBudgetTier] = useState<E1R5BudgetTier>('medium');
  const [compMode, setCompMode] = useState<'native' | 'matched_resource'>('native');
  const [compSeeds, setCompSeeds] = useState<number>(30);

  // Hybrid scaling controls
  const [scaleRegime, setScaleRegime] = useState<'batch' | 'stream'>('batch');
  const [scaleBudget, setScaleBudget] = useState<'native' | 'matched_resource'>('native');
  const [scalePreset, setScalePreset] = useState<'fast' | 'full'>('full');

  // Electricity controls
  const [elecMaxRows, setElecMaxRows] = useState<number>(0); // 0 = all 45,312
  const [elecLoading, setElecLoading] = useState(false);
  const [elecError, setElecError] = useState<string | null>(null);

  // Feynman controls
  const [feynMaxEq, setFeynMaxEq] = useState<number>(99);
  const [feynNoise, setFeynNoise] = useState<NoiseConditionId>('clean_0pct');
  const [feynAllNoise, setFeynAllNoise] = useState<boolean>(true);
  const [feynLoading, setFeynLoading] = useState(false);
  const [feynError, setFeynError] = useState<string | null>(null);
  const [feynSearch, setFeynSearch] = useState('');

  // Induction controls
  const [inductSeeds, setInductSeeds] = useState<number>(12);

  const auditRun = getLatestRun(experiments, 'E1-R8-AUDIT');
  const compRun = getLatestRun(experiments, 'E1-R8');
  const hybridRun = getLatestRun(experiments, 'E1-R8-HYBRID');
  const elecRun = getLatestRun(experiments, 'E1-R8-ELEC');
  const feynRun = getLatestRun(experiments, 'E1-R8-FEYNMAN');
  const inductRun = getLatestRun(experiments, 'E1-R8-INDUCT');

  const auditData = auditRun?.e1r8Data as
    | { baselineAudit?: E1R7BaselineAuditReport; sesoiAudit?: CorrectedContrastAuditRow[] }
    | undefined;
  const compData = compRun?.e1r8Data as
    | {
        family?: string;
        mode?: string;
        fDistinctFromA?: boolean;
        baselineVerification?: Record<
          string,
          { initHash: string; postHash: string; updates: number; toolCalls: number }
        >;
      }
    | undefined;
  const scalingRows = ((hybridRun?.e1r8Data as { scalingRows?: HybridScalingRow[] } | undefined)
    ?.scalingRows ?? []) as HybridScalingRow[];
  const elecReport = (elecRun?.e1r8Data as { report?: ElectricityR8Report } | undefined)?.report;
  const feynReport = (feynRun?.e1r8Data as { report?: FeynmanR8Report } | undefined)?.report;
  const inductData = inductRun?.e1r8Data as
    | { exploratoryOnly?: boolean; disclosure?: string; rows?: InductionModelRow[] }
    | undefined;

  const filteredFeynEqs = useMemo(() => {
    if (!feynReport) return [];
    const list = feynReport.cleanPerEquation ?? [];
    if (!feynSearch.trim()) return list.slice(0, 60);
    const q = feynSearch.toLowerCase();
    return list
      .filter((r) => r.equationId.toLowerCase().includes(q) || r.modelId.toLowerCase().includes(q))
      .slice(0, 80);
  }, [feynReport, feynSearch]);

  const handleLoadBundledElectricity = async () => {
    setElecLoading(true);
    setElecError(null);
    try {
      const res = await fetch('/external_datasets/electricity.arff');
      if (!res.ok) throw new Error(`HTTP ${res.status} loading electricity.arff`);
      const text = await res.text();
      onRunElectricity(text, elecMaxRows > 0 ? elecMaxRows : undefined);
    } catch (err) {
      setElecError(err instanceof Error ? err.message : String(err));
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
      onRunElectricity(text, elecMaxRows > 0 ? elecMaxRows : undefined);
    } catch (err) {
      setElecError(err instanceof Error ? err.message : String(err));
    } finally {
      setElecLoading(false);
      e.target.value = '';
    }
  };

  const handleRunFeynmanManifest = async () => {
    setFeynLoading(true);
    setFeynError(null);
    try {
      const res = await fetch('/external_datasets/pmlb_feynman_manifest.json');
      if (!res.ok) throw new Error(`HTTP ${res.status} loading pmlb_feynman_manifest.json`);
      const manifest = (await res.json()) as FeynmanManifest;
      const levels: NoiseConditionId[] = feynAllNoise
        ? ['clean_0pct', 'low_1pct', 'moderate_5pct', 'high_15pct']
        : ['clean_0pct'];
      onRunFeynman(manifest, {
        maxEquations: feynMaxEq < 99 ? feynMaxEq : undefined,
        noiseLevels: levels,
      });
    } catch (err) {
      setFeynError(err instanceof Error ? err.message : String(err));
    } finally {
      setFeynLoading(false);
    }
  };

  const tabs: Array<{ id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
    { id: 'audit', label: 'Phase 0 Audit & SESOI', icon: ShieldAlert },
    { id: 'competition', label: 'Competition (A..D+)', icon: Cpu },
    { id: 'hybrid', label: 'Hybrid D+ Scaling', icon: Layers },
    { id: 'electricity', label: 'Leak-Free Electricity', icon: Activity },
    { id: 'feynman', label: 'Full 99-Eq Feynman', icon: FlaskConical },
    { id: 'induction', label: 'Blind Induction [EXP]', icon: Sparkles },
  ];

  return (
    <div className="space-y-5">
      {/* Header banner */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wide text-indigo-700">
              <Database className="h-3.5 w-3.5" />
              Project Genesis v2.8 · E1-R8 Validation Suite
            </div>
            <h2 className="mt-1 text-xl font-bold text-slate-900">
              Blind Generalization, Baseline Integrity &amp; Hybrid Cognitive Memory
            </h2>
            <p className="mt-1 max-w-3xl text-sm text-slate-600">
              Resolves E1-R7 A/F baseline duplication and matched-resource SESOI boundary errors,
              eliminates the 100.00% exact target leak in OpenML #151 Electricity, evaluates all 99
              standard PMLB Feynman equations across 4 noise levels, and benchmarks Hybrid{' '}
              <span className="font-mono font-semibold">D+</span> retrieval. All prior{' '}
              <span className="font-mono">E1–E1-R7</span> records remain frozen and unmodified.
            </p>
          </div>
          <div className="flex flex-col items-end gap-1 text-right text-xs text-slate-500">
            <span className="rounded border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-slate-700">
              SESOI: ±2.50 pp (4-way)
            </span>
            <span className="font-mono">Fresh seeds: 18101..21088 (n=30)</span>
            <span className="text-[11px] text-amber-700">Research platform — not AGI</span>
          </div>
        </div>

        {/* Navigation tabs */}
        <div className="mt-4 flex flex-wrap gap-1.5 border-t border-slate-100 pt-3">
          {tabs.map((t) => {
            const Icon = t.icon;
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setActiveTab(t.id)}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                  active
                    ? 'bg-slate-900 text-white shadow-xs'
                    : 'border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                {t.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* TAB 1 — PHASE 0 AUDIT & SESOI */}
      {activeTab === 'audit' && (
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-base font-bold text-slate-900">
                  Phase 0: E1-R7 Baseline Duplication &amp; 4-Way SESOI Re-Audit
                </h3>
                <p className="mt-0.5 text-xs text-slate-600">
                  Non-destructive forensic audit of frozen E1-R7 without altering any historical run or hash.
                </p>
              </div>
              <button
                type="button"
                onClick={() => onRunAudit(12101)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-700"
              >
                <Play className="h-3.5 w-3.5" />
                Run Phase 0 Audit
              </button>
            </div>

            {auditData?.baselineAudit && (
              <div className="mt-4 space-y-4">
                <div className="rounded-lg border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-950">
                  <div className="flex items-center gap-1.5 font-semibold">
                    <AlertTriangle className="h-4 w-4 text-amber-700" />
                    Confirmed Defect in Frozen E1-R7 (`A` vs `F` Duplication)
                  </div>
                  <p className="mt-1">{auditData.baselineAudit.rootCauseSummary}</p>
                  <p className="mt-1 text-amber-900">
                    <strong>Remediation in E1-R8:</strong> {auditData.baselineAudit.remediationInE1R8}
                  </p>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                        <th className="p-2 font-semibold">Baseline</th>
                        <th className="p-2 font-semibold">Params</th>
                        <th className="p-2 font-semibold">Init Checksum</th>
                        <th className="p-2 font-semibold">Post-Train Checksum</th>
                        <th className="p-2 font-semibold">Updates</th>
                        <th className="p-2 font-semibold">Tool Calls</th>
                        <th className="p-2 font-semibold">Retrieved</th>
                        <th className="p-2 font-semibold">Optimizer Ops</th>
                        <th className="p-2 font-semibold">Distinct Primary?</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {auditData.baselineAudit.profiles.map((p) => (
                        <tr key={p.baselineId}>
                          <td className="p-2 font-medium text-slate-900">{p.label}</td>
                          <td className="p-2 font-mono">{p.trainableParams}</td>
                          <td className="p-2 font-mono text-rose-700">{p.initParamChecksum}</td>
                          <td className="p-2 font-mono text-rose-700">{p.postTrainParamChecksum}</td>
                          <td className="p-2 font-mono">{p.parameterUpdates}</td>
                          <td className="p-2 font-mono">{p.toolInvocations}</td>
                          <td className="p-2 font-mono">{p.retrievedRecords}</td>
                          <td className="p-2 font-mono">{p.optimizerOps.toLocaleString()}</td>
                          <td className="p-2">
                            {p.distinctFromAOnPrimaryAxes ? (
                              <span className="font-semibold text-emerald-700">Yes</span>
                            ) : (
                              <span className="font-semibold text-rose-700">No (identical)</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="text-xs text-slate-600">
                  Primary prediction trace overlap:{' '}
                  <span className="font-mono font-bold text-rose-700">
                    {auditData.baselineAudit.identicalPrimaryPredictionsCount} /{' '}
                    {auditData.baselineAudit.totalSampleQueries} identical
                  </span>
                </div>

                {/* 4-Way SESOI Re-Audit Table */}
                {auditData.sesoiAudit && (
                  <div>
                    <h4 className="mb-2 text-sm font-bold text-slate-900">
                      Phase 0.2 — Corrected 4-Way SESOI Classification (Frozen E1-R7 Matched-Resource)
                    </h4>
                    <div className="overflow-x-auto">
                      <table className="w-full border-collapse text-left text-xs">
                        <thead>
                          <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                            <th className="p-2 font-semibold">Contrast</th>
                            <th className="p-2 font-semibold">Diff (pp)</th>
                            <th className="p-2 font-semibold">95% CI</th>
                            <th className="p-2 font-semibold">Holm p</th>
                            <th className="p-2 font-semibold">Min-Eff p</th>
                            <th className="p-2 font-semibold">Exceeds ±2.5?</th>
                            <th className="p-2 font-semibold">Corrected 4-Way Label</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {auditData.sesoiAudit.map((row) => (
                            <tr
                              key={row.pair}
                              className={
                                row.correctedCode === 'different_overlaps_sesoi'
                                  ? 'bg-amber-50/70'
                                  : ''
                              }
                            >
                              <td className="p-2 font-medium text-slate-900">{row.pair}</td>
                              <td className="p-2 font-mono">{row.diffMean.toFixed(3)}</td>
                              <td className="p-2 font-mono">
                                [{row.ci95[0].toFixed(3)}, {row.ci95[1].toFixed(3)}]
                              </td>
                              <td className="p-2 font-mono">{row.holmAdjustedP.toExponential(2)}</td>
                              <td className="p-2 font-mono">{row.minEffectPValue.toFixed(4)}</td>
                              <td className="p-2 font-mono">
                                {row.exceedsSesoi ? (
                                  <span className="font-semibold text-emerald-700">TRUE</span>
                                ) : (
                                  <span className="font-semibold text-amber-800">FALSE</span>
                                )}
                              </td>
                              <td className="p-2 text-slate-800">{row.correctedLabel}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}

                <SplitHashBar run={auditRun} />
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 2 — COMPETITION (A, FIXED F, G, G+, D, D+) */}
      {activeTab === 'competition' && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <h3 className="text-base font-bold text-slate-900">
                E1-R8 6-Architecture Competition (Fixed Baseline F + Hybrid D+)
              </h3>
              <p className="mt-0.5 text-xs text-slate-600">
                Williams 4×4 counterbalanced streams on fresh seeds (18101..21088) with 4-way SESOI
                tests and separate algorithmic vs runtime hashes.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                value={family}
                onChange={(e) => setFamily(e.target.value as E1R5Family)}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
              >
                <option value="algebraic_shifted">algebraic_shifted</option>
                <option value="conditional_branching">conditional_branching</option>
                <option value="adversarial_sources">adversarial_sources</option>
              </select>
              <select
                value={budgetTier}
                onChange={(e) => setBudgetTier(e.target.value as E1R5BudgetTier)}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
              >
                <option value="low">low tier</option>
                <option value="medium">medium tier</option>
                <option value="high">high tier</option>
              </select>
              <select
                value={compMode}
                onChange={(e) => setCompMode(e.target.value as 'native' | 'matched_resource')}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
              >
                <option value="native">Native</option>
                <option value="matched_resource">Matched-Resource</option>
              </select>
              <select
                value={compSeeds}
                onChange={(e) => setCompSeeds(Number(e.target.value))}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
              >
                <option value={8}>n=8 (fast)</option>
                <option value={16}>n=16</option>
                <option value={30}>n=30 (confirmatory)</option>
              </select>
              <button
                type="button"
                onClick={() =>
                  onRunCompetition({
                    family,
                    budgetTier,
                    comparisonMode: compMode,
                    seedCount: compSeeds,
                  })
                }
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 font-semibold text-white hover:bg-indigo-700"
              >
                <Play className="h-3.5 w-3.5" />
                Run E1-R8
              </button>
            </div>
          </div>

          {compRun && (
            <div className="mt-4 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-200 bg-emerald-50 px-3.5 py-2.5 text-xs text-emerald-950">
                <span className="flex items-center gap-1.5 font-semibold">
                  <CheckCircle2 className="h-4 w-4 text-emerald-700" />
                  Baseline F Integrity Check:{' '}
                  {compData?.fDistinctFromA
                    ? 'VERIFIED DISTINCT from A (separate seed, wider controller, dedicated OpMLP + stateless tools)'
                    : 'WARNING: F not distinct from A'}
                </span>
                <span className="font-mono text-emerald-800">{compRun.runId}</span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="p-2 font-semibold">Architecture</th>
                      <th className="p-2 font-semibold">Macro-5 (%)</th>
                      <th className="p-2 font-semibold">Episodic</th>
                      <th className="p-2 font-semibold">Semantic</th>
                      <th className="p-2 font-semibold">Procedural</th>
                      <th className="p-2 font-semibold">Causal</th>
                      <th className="p-2 font-semibold">Reliability</th>
                      <th className="p-2 font-semibold">FLOPs</th>
                      <th className="p-2 font-semibold">Floats</th>
                      <th className="p-2 font-semibold">Tool Calls</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {compRun.conditions.map((c) => {
                      const m = c.metrics;
                      return (
                        <tr key={c.conditionId}>
                          <td className="p-2 font-medium text-slate-900">{c.label}</td>
                          <td className="p-2 font-mono font-bold">
                            {formatNum(m.macro5?.mean)}
                          </td>
                          <td className="p-2 font-mono">{formatNum(m.episodicAxis?.mean)}</td>
                          <td className="p-2 font-mono">{formatNum(m.semanticAxis?.mean)}</td>
                          <td className="p-2 font-mono">{formatNum(m.proceduralAxis?.mean)}</td>
                          <td className="p-2 font-mono">{formatNum(m.causalAxis?.mean)}</td>
                          <td className="p-2 font-mono">{formatNum(m.reliabilityAxis?.mean)}</td>
                          <td className="p-2 font-mono">
                            {Math.round(m.totalFlops?.mean ?? 0).toLocaleString()}
                          </td>
                          <td className="p-2 font-mono">
                            {Math.round(m.totalFloats?.mean ?? 0).toLocaleString()}
                          </td>
                          <td className="p-2 font-mono">
                            {Math.round(m.toolInvocations?.mean ?? 0).toLocaleString()}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {compRun.pairwiseContrasts && compRun.pairwiseContrasts.length > 0 && (
                <div>
                  <h4 className="mb-2 text-sm font-bold text-slate-900">
                    Paired 4-Way SESOI Contrasts (Holm-Bonferroni + TOST + Min-Effect vs ±2.5 pp)
                  </h4>
                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-left text-xs">
                      <thead>
                        <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                          <th className="p-2 font-semibold">Pair</th>
                          <th className="p-2 font-semibold">Diff (pp)</th>
                          <th className="p-2 font-semibold">95% CI</th>
                          <th className="p-2 font-semibold">Holm p</th>
                          <th className="p-2 font-semibold">Min-Eff p</th>
                          <th className="p-2 font-semibold">4-Way Classification</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {compRun.pairwiseContrasts.map((pc) => (
                          <tr key={pc.pair}>
                            <td className="p-2 font-medium text-slate-900">{pc.pair}</td>
                            <td className="p-2 font-mono">{pc.diffMean.toFixed(3)}</td>
                            <td className="p-2 font-mono">
                              [{pc.ci95Low.toFixed(3)}, {pc.ci95High.toFixed(3)}]
                            </td>
                            <td className="p-2 font-mono">
                              {(pc.holmAdjustedP ?? pc.pValue).toExponential(2)}
                            </td>
                            <td className="p-2 font-mono">
                              {pc.minEffectPValue !== undefined ? pc.minEffectPValue.toFixed(4) : '—'}
                            </td>
                            <td className="p-2 text-slate-800">
                              {pc.fourWayClaim ?? pc.threeWayClaim ?? '—'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <SplitHashBar run={compRun} />
            </div>
          )}
        </div>
      )}

      {/* TAB 3 — HYBRID D+ SCALING */}
      {activeTab === 'hybrid' && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <h3 className="text-base font-bold text-slate-900">
                Phase 3: Hybrid Cognitive Retrieval Scaling (D vs G vs G+ vs D+)
              </h3>
              <p className="mt-0.5 text-xs text-slate-600">
                Level 1 centroid routing + Level 2 uncertainty-triggered bounded episodic fallback
                (agent-observable cosine uncertainty only). <span className="font-mono">D</span>{' '}
                reports <span className="font-mono font-semibold">Recall@10 = N/A</span> (never 0).
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                value={scaleRegime}
                onChange={(e) => setScaleRegime(e.target.value as 'batch' | 'stream')}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
              >
                <option value="batch">Batch Index</option>
                <option value="stream">Online Stream</option>
              </select>
              <select
                value={scaleBudget}
                onChange={(e) => setScaleBudget(e.target.value as 'native' | 'matched_resource')}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
              >
                <option value="native">Native</option>
                <option value="matched_resource">Matched-Resource</option>
              </select>
              <select
                value={scalePreset}
                onChange={(e) => setScalePreset(e.target.value as 'fast' | 'full')}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
              >
                <option value="fast">N = 128..10,000</option>
                <option value="full">N = 128..50,000</option>
              </select>
              <button
                type="button"
                onClick={() =>
                  onRunHybridScaling({
                    sizes: scalePreset === 'full' ? [128, 1000, 10000, 50000] : [128, 1000, 10000],
                    regime: scaleRegime,
                    budgetMode: scaleBudget,
                  })
                }
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 font-semibold text-white hover:bg-indigo-700"
              >
                <Play className="h-3.5 w-3.5" />
                Run Scaling
              </button>
            </div>
          </div>

          {scalingRows.length > 0 && (
            <div className="mt-4 space-y-3">
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="p-2 font-semibold">N</th>
                      <th className="p-2 font-semibold">Architecture</th>
                      <th className="p-2 font-semibold">Task Acc (%)</th>
                      <th className="p-2 font-semibold">Recall@10 (%)</th>
                      <th className="p-2 font-semibold">Fallback %</th>
                      <th className="p-2 font-semibold">Avg Cands</th>
                      <th className="p-2 font-semibold">Query Ops</th>
                      <th className="p-2 font-semibold">Lifecycle Ops</th>
                      <th className="p-2 font-semibold">Memory (Floats / Bytes)</th>
                      <th className="p-2 font-semibold">Med / p95 (µs)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {scalingRows.map((r) => (
                      <tr
                        key={`${r.sizeN}-${r.architecture}`}
                        className={r.architecture === 'D+ (Hybrid)' ? 'bg-indigo-50/40' : ''}
                      >
                        <td className="p-2 font-mono">{r.sizeN.toLocaleString()}</td>
                        <td className="p-2 font-medium text-slate-900">{r.architecture}</td>
                        <td className="p-2 font-mono font-semibold">{r.taskAccuracyPct.toFixed(2)}</td>
                        <td className="p-2 font-mono">
                          {r.recallAt10Pct === null ? (
                            <span className="text-slate-500">N/A</span>
                          ) : (
                            r.recallAt10Pct.toFixed(2)
                          )}
                        </td>
                        <td className="p-2 font-mono">
                          {r.fallbackTriggerRatePct === null
                            ? '—'
                            : `${r.fallbackTriggerRatePct.toFixed(1)}%`}
                        </td>
                        <td className="p-2 font-mono">{r.avgCandidateSetSize.toLocaleString()}</td>
                        <td className="p-2 font-mono">{r.queryOps.toLocaleString()}</td>
                        <td className="p-2 font-mono">{r.totalLifecycleOps.toLocaleString()}</td>
                        <td className="p-2 font-mono">
                          {r.memoryFloats.toLocaleString()} ({formatBytes(r.memoryBytes)})
                        </td>
                        <td className="p-2 font-mono">
                          {r.medianLatencyUs.toFixed(1)} / {r.p95LatencyUs.toFixed(1)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <SplitHashBar run={hybridRun} />
            </div>
          )}
        </div>
      )}

      {/* TAB 4 — LEAK-FREE ELECTRICITY */}
      {activeTab === 'electricity' && (
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="flex flex-wrap items-end justify-between gap-3">
              <div>
                <h3 className="text-base font-bold text-slate-900">
                  Phase 1: OpenML #151 Electricity — Feature-Time Leakage Audit &amp; Strict Lagged Stream
                </h3>
                <p className="mt-0.5 text-xs text-slate-600">
                  Official OpenML #151 (MD5 <span className="font-mono">{ELECTRICITY_R8_PROVENANCE.officialMd5}</span>).
                  Upstream Weka global [0, 1] min-max normalization is explicitly disclosed.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <select
                  value={elecMaxRows}
                  onChange={(e) => setElecMaxRows(Number(e.target.value))}
                  className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
                >
                  <option value={5000}>5,000 rows (fast)</option>
                  <option value={0}>All 45,312 rows (confirmatory)</option>
                </select>
                <button
                  type="button"
                  disabled={elecLoading}
                  onClick={handleLoadBundledElectricity}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" />
                  {elecLoading ? 'Running…' : 'Run Bundled .arff'}
                </button>
                <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-slate-300 bg-slate-50 px-3 py-1.5 font-medium text-slate-700 hover:bg-slate-100">
                  <Upload className="h-3.5 w-3.5" />
                  Upload .arff
                  <input type="file" accept=".arff,.txt" className="hidden" onChange={handleUploadElectricity} />
                </label>
              </div>
            </div>

            {elecError && (
              <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
                {elecError}
              </div>
            )}

            <div className="mt-4 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-950">
              <div className="flex items-center gap-1.5 font-semibold">
                <FileWarning className="h-4 w-4 text-rose-700" />
                Exact Target Leak Detected &amp; Excluded
              </div>
              <p className="mt-1">
                Same-period <span className="font-mono font-semibold">nswprice[t]</span> directly
                determines <span className="font-mono">class[t] = 1(nswprice[t] &gt; MA48(nswprice[t-48..t-1]))</span>{' '}
                on <strong>45,264 / 45,264 (100.00%)</strong> rows. All contemporaneous market features
                at time <span className="font-mono">t</span> are excluded in strict leak-free mode; only
                calendar <span className="font-mono">(date, day, period)</span> at <span className="font-mono">t</span>{' '}
                and strictly lagged market observations at <span className="font-mono">t−1, t−2, t−48</span> are allowed.
              </p>
            </div>

            {/* Feature audit table */}
            <div className="mt-4 overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                    <th className="p-2 font-semibold">Feature</th>
                    <th className="p-2 font-semibold">Decision-Time Status</th>
                    <th className="p-2 font-semibold">Allowed in Strict Mode?</th>
                    <th className="p-2 font-semibold">Leakage Rationale</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {ELECTRICITY_R8_FEATURE_AUDIT.map((f) => (
                    <tr key={f.name}>
                      <td className="p-2 font-mono font-semibold text-slate-900">{f.name}</td>
                      <td className="p-2 font-mono text-slate-700">{f.observableTime}</td>
                      <td className="p-2">
                        {f.permissibleForForecast ? (
                          <span className="font-semibold text-emerald-700">Yes (time t)</span>
                        ) : (
                          <span className="font-semibold text-rose-700">Excluded at t (lagged only)</span>
                        )}
                      </td>
                      <td className="p-2 text-slate-600">{f.actionTakenInR8}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {elecReport && (
              <div className="mt-5 space-y-4">
                <div className="text-xs text-slate-700">
                  Evaluated <strong>{elecReport.evaluatedRows.toLocaleString()}</strong> sequential rows
                  (B={elecReport.blockCount} contiguous time blocks). Empirical leak check:{' '}
                  <span className="font-mono font-bold text-rose-700">
                    {elecReport.exactLeakCheck.samePeriodPriceGtMa48MatchPct.toFixed(2)}%
                  </span>{' '}
                  same-period match vs{' '}
                  <span className="font-mono">
                    {elecReport.exactLeakCheck.lag1PriceGtMa48MatchPct.toFixed(2)}%
                  </span>{' '}
                  lag-1 match.
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                        <th className="p-2 font-semibold">Model (9 Baselines)</th>
                        <th className="p-2 font-semibold">Acc (%)</th>
                        <th className="p-2 font-semibold">Bal Acc</th>
                        <th className="p-2 font-semibold">Macro F1</th>
                        <th className="p-2 font-semibold">κ</th>
                        <th className="p-2 font-semibold">Brier</th>
                        <th className="p-2 font-semibold">LogLoss</th>
                        <th className="p-2 font-semibold">Rel (Cal)</th>
                        <th className="p-2 font-semibold">Res</th>
                        <th className="p-2 font-semibold">ECE</th>
                        <th className="p-2 font-semibold">Post-Drift</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {elecReport.models.map((m) => (
                        <tr key={m.modelId}>
                          <td className="p-2 font-medium text-slate-900">{m.label}</td>
                          <td className="p-2 font-mono font-semibold">{m.accuracyPct.toFixed(2)}</td>
                          <td className="p-2 font-mono">{m.balancedAccuracyPct.toFixed(2)}</td>
                          <td className="p-2 font-mono">{m.macroF1Pct.toFixed(2)}</td>
                          <td className="p-2 font-mono">{m.cohensKappa.toFixed(3)}</td>
                          <td className="p-2 font-mono">{m.brierScore.toFixed(4)}</td>
                          <td className="p-2 font-mono">{m.logLoss.toFixed(4)}</td>
                          <td className="p-2 font-mono">{m.murphy.reliability.toFixed(4)}</td>
                          <td className="p-2 font-mono">{m.murphy.resolution.toFixed(4)}</td>
                          <td className="p-2 font-mono">{m.murphy.ece.toFixed(4)}</td>
                          <td className="p-2 font-mono">{m.postDriftAccPct.toFixed(2)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div>
                  <h4 className="mb-2 text-sm font-bold text-slate-900">
                    Paired Contiguous Time-Block Contrasts vs Persistence (B={elecReport.blockCount})
                  </h4>
                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-left text-xs">
                      <thead>
                        <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                          <th className="p-2 font-semibold">Model vs Persistence</th>
                          <th className="p-2 font-semibold">Metric</th>
                          <th className="p-2 font-semibold">Mean Diff</th>
                          <th className="p-2 font-semibold">95% CI</th>
                          <th className="p-2 font-semibold">t-stat (df)</th>
                          <th className="p-2 font-semibold">Beats Persistence?</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {elecReport.blockContrastsVsPersistence.map((c) => (
                          <tr key={`${c.pair}-${c.metric}`}>
                            <td className="p-2 font-mono text-slate-900">{c.pair}</td>
                            <td className="p-2 font-mono text-slate-600">{c.metric}</td>
                            <td className="p-2 font-mono">
                              {c.diffMean.toFixed(c.metric === 'accuracyPp' ? 2 : 4)}
                            </td>
                            <td className="p-2 font-mono">
                              [{c.ci95Low.toFixed(c.metric === 'accuracyPp' ? 2 : 4)},{' '}
                              {c.ci95High.toFixed(c.metric === 'accuracyPp' ? 2 : 4)}]
                            </td>
                            <td className="p-2 font-mono">
                              {c.tStat.toFixed(2)} ({c.df})
                            </td>
                            <td className="p-2 font-semibold">
                              {c.betterThanPersistence ? (
                                <span className="text-emerald-700">YES</span>
                              ) : (
                                <span className="text-slate-500">NO</span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <SplitHashBar run={elecRun} />
              </div>
            )}
          </div>
        </div>
      )}

      {/* TAB 5 — FULL 99-EQ FEYNMAN */}
      {activeTab === 'feynman' && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <h3 className="text-base font-bold text-slate-900">
                Phase 2: Official PMLB SRBench / Feynman (99 Standard Equations)
              </h3>
              <p className="mt-0.5 text-xs text-slate-600">
                MIT-licensed equations from <span className="font-mono">EpistasisLab/pmlb</span>.
                Frozen grammar checksum:{' '}
                <span className="font-mono font-semibold">{FROZEN_R8_GRAMMAR_CHECKSUM}</span>.
                Interpolation + Extrapolation + 4 noise levels (0%, 1%, 5%, 15%).
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                value={feynMaxEq}
                onChange={(e) => setFeynMaxEq(Number(e.target.value))}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
              >
                <option value={20}>20 eqs (fast)</option>
                <option value={99}>All 99 eqs (full suite)</option>
              </select>
              <label className="inline-flex items-center gap-1.5 text-slate-700">
                <input
                  type="checkbox"
                  checked={feynAllNoise}
                  onChange={(e) => setFeynAllNoise(e.target.checked)}
                />
                All 4 noise levels
              </label>
              <button
                type="button"
                disabled={feynLoading}
                onClick={handleRunFeynmanManifest}
                className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 font-semibold text-white hover:bg-indigo-700 disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                {feynLoading ? 'Evaluating…' : 'Run Feynman Suite'}
              </button>
            </div>
          </div>

          {feynError && (
            <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 p-3 text-xs text-rose-800">
              {feynError}
            </div>
          )}

          {feynReport && (
            <div className="mt-4 space-y-4">
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="font-semibold text-slate-700">Noise condition:</span>
                {FEYNMAN_R8_NOISE_LEVELS.filter((n) => feynReport.summariesByNoise[n.id]).map((n) => (
                  <button
                    key={n.id}
                    type="button"
                    onClick={() => setFeynNoise(n.id)}
                    className={`rounded-md px-2.5 py-1 font-medium ${
                      feynNoise === n.id
                        ? 'bg-slate-900 text-white'
                        : 'border border-slate-200 bg-slate-50 text-slate-700'
                    }`}
                  >
                    {n.label}
                  </button>
                ))}
              </div>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="p-2 font-semibold">Baseline (8 Models)</th>
                      <th className="p-2 font-semibold">Exact Equiv</th>
                      <th className="p-2 font-semibold">Mean Interp R²</th>
                      <th className="p-2 font-semibold">Med Interp R²</th>
                      <th className="p-2 font-semibold">Worst R²</th>
                      <th className="p-2 font-semibold">Med Extrap R²</th>
                      <th className="p-2 font-semibold">Med NRMSE</th>
                      <th className="p-2 font-semibold">Total Ops</th>
                      <th className="p-2 font-semibold">Floats</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {(feynReport.summariesByNoise[feynNoise] ?? []).map((s) => (
                      <tr key={s.modelId}>
                        <td className="p-2 font-medium text-slate-900">{s.label}</td>
                        <td className="p-2 font-mono font-bold">
                          {s.exactEquivCount}/{feynReport.evaluatedEquationCount} ({s.exactEquivPct.toFixed(1)}%)
                        </td>
                        <td className="p-2 font-mono">{s.meanInterpR2.toFixed(4)}</td>
                        <td className="p-2 font-mono">{s.medianInterpR2.toFixed(4)}</td>
                        <td className="p-2 font-mono">{s.worstInterpR2.toFixed(3)}</td>
                        <td className="p-2 font-mono">{s.medianExtrapR2.toFixed(4)}</td>
                        <td className="p-2 font-mono">{s.medianInterpNrmse.toFixed(4)}</td>
                        <td className="p-2 font-mono">{s.totalComputeOps.toLocaleString()}</td>
                        <td className="p-2 font-mono">{s.memoryFloats.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div>
                <div className="mb-2 flex items-center justify-between gap-2">
                  <h4 className="text-sm font-bold text-slate-900">Per-Equation Inspector</h4>
                  <input
                    type="text"
                    value={feynSearch}
                    onChange={(e) => setFeynSearch(e.target.value)}
                    placeholder="Filter equation ID or model…"
                    className="rounded-lg border border-slate-300 px-2.5 py-1 text-xs"
                  />
                </div>
                <div className="max-h-64 overflow-y-auto rounded-lg border border-slate-200">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead className="sticky top-0 bg-slate-50 text-slate-600">
                      <tr className="border-b border-slate-200">
                        <th className="p-2 font-semibold">Equation</th>
                        <th className="p-2 font-semibold">Model</th>
                        <th className="p-2 font-semibold">Interp R²</th>
                        <th className="p-2 font-semibold">Extrap R²</th>
                        <th className="p-2 font-semibold">Equiv?</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {filteredFeynEqs.map((r, idx) => (
                        <tr key={`${r.equationId}-${r.modelId}-${idx}`}>
                          <td className="p-2 font-mono text-slate-900">{r.equationId}</td>
                          <td className="p-2 text-slate-700">{r.modelId}</td>
                          <td className="p-2 font-mono">{r.interpR2.toFixed(4)}</td>
                          <td className="p-2 font-mono">{r.extrapR2.toFixed(4)}</td>
                          <td className="p-2 font-mono">
                            {r.algebraicallyEquivalent ? (
                              <span className="font-semibold text-emerald-700">YES</span>
                            ) : (
                              'no'
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <SplitHashBar run={feynRun} />
            </div>
          )}
        </div>
      )}

      {/* TAB 6 — BLIND INDUCTION (EXPLORATORY) */}
      {activeTab === 'induction' && (
        <div className="rounded-xl border border-amber-300 bg-white p-5 shadow-xs">
          <div className="mb-3 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2 text-xs font-semibold text-amber-950">
            EXPLORATORY MODULE — Strictly Outside Primary 5-Axis Evaluation Profile. Tests induction
            of unseen compositions from a known low-level scalar primitive basis; does NOT claim
            open-ended primitive invention.
          </div>
          <div className="flex flex-wrap items-end justify-between gap-3">
            <div>
              <h3 className="text-base font-bold text-slate-900">
                Phase 4: Blind Compositional Procedure Induction (10 Sealed Tasks)
              </h3>
              <p className="mt-0.5 text-xs text-slate-600">
                Tests base, depth-3 composition, renamed variables, shifted OOD numeric ranges
                [3.0, 6.5], transfer family, and 20% contradictory demos across 6 baselines.
              </p>
            </div>
            <div className="flex items-center gap-2 text-xs">
              <select
                value={inductSeeds}
                onChange={(e) => setInductSeeds(Number(e.target.value))}
                className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5"
              >
                <option value={6}>n=6 (fast)</option>
                <option value={12}>n=12</option>
                <option value={30}>n=30</option>
              </select>
              <button
                type="button"
                onClick={() => onRunInduction(inductSeeds)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-amber-600 px-3.5 py-1.5 font-semibold text-white hover:bg-amber-700"
              >
                <Play className="h-3.5 w-3.5" />
                Run Exploratory Induction
              </button>
            </div>
          </div>

          {inductData?.rows && (
            <div className="mt-4 space-y-3">
              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-xs">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                      <th className="p-2 font-semibold">Baseline (6 Models)</th>
                      <th className="p-2 font-semibold">Exact OOD (%)</th>
                      <th className="p-2 font-semibold">In-Range</th>
                      <th className="p-2 font-semibold">Depth-3</th>
                      <th className="p-2 font-semibold">Renamed</th>
                      <th className="p-2 font-semibold">Shifted [3..6.5]</th>
                      <th className="p-2 font-semibold">20% Contra</th>
                      <th className="p-2 font-semibold">Transfer</th>
                      <th className="p-2 font-semibold">Queries</th>
                      <th className="p-2 font-semibold">Search Ops</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {inductData.rows.map((r) => (
                      <tr key={r.modelId}>
                        <td className="p-2 font-medium text-slate-900">{r.label}</td>
                        <td className="p-2 font-mono font-bold">{r.correctInductionPct.toFixed(2)}</td>
                        <td className="p-2 font-mono">{r.inRangeAccPct.toFixed(1)}%</td>
                        <td className="p-2 font-mono">{r.deepCompositionAccPct.toFixed(1)}%</td>
                        <td className="p-2 font-mono">{r.renamedVarAccPct.toFixed(1)}%</td>
                        <td className="p-2 font-mono">{r.shiftedRangeAccPct.toFixed(1)}%</td>
                        <td className="p-2 font-mono">{r.contradictoryRobustAccPct.toFixed(1)}%</td>
                        <td className="p-2 font-mono">{r.transferFamilyAccPct.toFixed(1)}%</td>
                        <td className="p-2 font-mono">{r.avgQueriesUsed.toFixed(2)}</td>
                        <td className="p-2 font-mono">{Math.round(r.avgSearchOps).toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <SplitHashBar run={inductRun} />
            </div>
          )}
        </div>
      )}
    </div>
  );
};
