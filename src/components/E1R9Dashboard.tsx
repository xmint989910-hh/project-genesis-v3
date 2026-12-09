import React, { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Database,
  FileUp,
  FlaskConical,
  Layers,
  Play,
  Scale,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import type { ExperimentSpec } from '../types/genesis';
import type { E1R9AuditPayload } from '../engine/e1r9Audit';
import type { E1R9InductionReport } from '../engine/e1r9Induction';
import type { E1R9ScalingReport } from '../engine/e1r9Scaling';
import type { PowerCalculationRow } from '../engine/e1r9Power';
import type {
  ElectricityClosureR9Report,
  PreprocessingRegime,
} from '../../external_benchmark/electricityClosureR9';
import {
  ROBUST_NOISE_SPECS,
  UNAVAILABLE_EXTERNAL_SR_BASELINES,
  type FeynmanRobustR9Report,
  type RobustNoiseId,
} from '../../external_benchmark/feynmanRobustR9';
import type { FeynmanManifest } from '../../external_benchmark/feynmanFullR8';

type TabId = 'audit' | 'induction' | 'feynman' | 'scaling' | 'electricity' | 'power';

interface Props {
  experiments: ExperimentSpec[];
  onRunAudit: (opts: { rawArffText?: string; manifest?: FeynmanManifest; seed?: number }) => void;
  onRunInduction: (opts: { maxQueryBudget: number; candidateBudget: number; seed: number }) => void;
  onRunFeynman: (
    manifest: FeynmanManifest,
    opts: { maxEquations?: number; noiseConditions?: readonly RobustNoiseId[] }
  ) => void;
  onRunScaling: (opts: {
    sizes: number[];
    budgetMode: 'native' | 'matched_resource';
    queryCount: number;
  }) => void;
  onRunElectricity: (
    rawArffText: string,
    opts: { regime: PreprocessingRegime; maxRows?: number }
  ) => void;
  onRunPower: () => void;
}

const REGIME_LABELS: Record<PreprocessingRegime, string> = {
  upstream_global: '1. Upstream Global (OpenML Weka)',
  causal_expanding: '2. Causal Expanding Min-Max',
  causal_no_vic_imputation: '3. Strictly Causal (No VIC Mean Imputation)',
};

export const E1R9Dashboard: React.FC<Props> = ({
  experiments,
  onRunAudit,
  onRunInduction,
  onRunFeynman,
  onRunScaling,
  onRunElectricity,
  onRunPower,
}) => {
  const [activeTab, setActiveTab] = useState<TabId>('audit');
  const [busyMsg, setBusyMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Induction controls
  const [inductBudget, setInductBudget] = useState<number>(4);
  const [inductCandBudget, setInductCandBudget] = useState<number>(420);
  const [inductCatFilter, setInductCatFilter] = useState<string>('all');

  // Feynman controls
  const [feynLimit, setFeynLimit] = useState<'subset20' | 'all99'>('all99');
  const [feynNoiseMode, setFeynNoiseMode] = useState<'all7' | 'core3'>('all7');

  // Scaling controls
  const [scaleMode, setScaleMode] = useState<'native' | 'matched_resource'>('native');
  const [scaleMaxN, setScaleMaxN] = useState<10000 | 50000>(50000);

  // Electricity controls
  const [elecRegime, setElecRegime] = useState<PreprocessingRegime>('causal_no_vic_imputation');
  const [elecLimit, setElecLimit] = useState<'fast8k' | 'full45k'>('full45k');

  const getLatest = (id: string) => experiments.find((e) => e.id === id)?.runs[0] ?? null;

  const auditRun = getLatest('E1-R9-AUDIT');
  const inductRun = getLatest('E1-R9-INDUCT');
  const feynRun = getLatest('E1-R9-FEYNMAN');
  const scaleRun = getLatest('E1-R9-SCALE');
  const elecRun = getLatest('E1-R9-ELEC');
  const powerRun = getLatest('E1-R9-POWER');

  const auditData = (auditRun?.e1r9Data as E1R9AuditPayload | undefined) ?? null;
  const inductData = (inductRun?.e1r9Data as E1R9InductionReport | undefined) ?? null;
  const feynData =
    ((feynRun?.e1r9Data as { report?: FeynmanRobustR9Report } | undefined)?.report) ?? null;
  const scaleData = (scaleRun?.e1r9Data as E1R9ScalingReport | undefined) ?? null;
  const elecData =
    ((elecRun?.e1r9Data as { report?: ElectricityClosureR9Report } | undefined)?.report) ?? null;
  const powerData =
    (powerRun?.e1r9Data as
      | {
          rows?: PowerCalculationRow[];
          sesoiPp?: number;
          generalizationUnits?: Array<{ benchmark: string; unit: string }>;
        }
      | undefined) ?? null;

  const r9Runs = useMemo(
    () =>
      experiments
        .filter((e) => e.id.startsWith('E1-R9'))
        .flatMap((e) => e.runs.map((r) => ({ code: e.code, run: r }))),
    [experiments]
  );

  const handleRunAuditWithBundled = async (includeExternal: boolean) => {
    setErrorMsg(null);
    if (!includeExternal) {
      onRunAudit({ seed: 25101 });
      return;
    }
    setBusyMsg('Loading bundled electricity.arff & PMLB Feynman manifest for full audit…');
    try {
      const [arffResp, manResp] = await Promise.all([
        fetch('/external_datasets/electricity.arff'),
        fetch('/external_datasets/pmlb_feynman_manifest.json'),
      ]);
      if (!arffResp.ok || !manResp.ok) {
        throw new Error('Could not fetch bundled external datasets from /external_datasets/.');
      }
      const [rawArffText, manifest] = await Promise.all([
        arffResp.text(),
        manResp.json() as Promise<FeynmanManifest>,
      ]);
      onRunAudit({ rawArffText, manifest, seed: 25101 });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load audit datasets.');
    } finally {
      setBusyMsg(null);
    }
  };

  const handleRunFeynmanBundled = async () => {
    setErrorMsg(null);
    setBusyMsg(
      `Fetching PMLB Feynman manifest (${feynLimit === 'all99' ? '99 + II.11.17' : '20 + II.11.17'})…`
    );
    try {
      const resp = await fetch('/external_datasets/pmlb_feynman_manifest.json');
      if (!resp.ok) throw new Error('Failed to fetch /external_datasets/pmlb_feynman_manifest.json');
      const manifest = (await resp.json()) as FeynmanManifest;
      const noiseConditions: RobustNoiseId[] =
        feynNoiseMode === 'all7'
          ? ROBUST_NOISE_SPECS.map((s) => s.id)
          : ['clean', 'gauss_5pct', 'outlier_15pct'];
      setTimeout(() => {
        try {
          onRunFeynman(manifest, {
            maxEquations: feynLimit === 'all99' ? undefined : 20,
            noiseConditions,
          });
        } finally {
          setBusyMsg(null);
        }
      }, 20);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to run Feynman benchmark.');
      setBusyMsg(null);
    }
  };

  const handleRunElecBundled = async () => {
    setErrorMsg(null);
    setBusyMsg(`Loading bundled OpenML #151 electricity.arff [${elecRegime}]…`);
    try {
      const resp = await fetch('/external_datasets/electricity.arff');
      if (!resp.ok) throw new Error('Failed to fetch /external_datasets/electricity.arff');
      const rawArffText = await resp.text();
      setTimeout(() => {
        try {
          onRunElectricity(rawArffText, {
            regime: elecRegime,
            maxRows: elecLimit === 'full45k' ? undefined : 8000,
          });
        } finally {
          setBusyMsg(null);
        }
      }, 20);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to run Electricity closure.');
      setBusyMsg(null);
    }
  };

  const handleUploadArff = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);
    const reader = new FileReader();
    reader.onload = () => {
      const text = String(reader.result ?? '');
      onRunElectricity(text, {
        regime: elecRegime,
        maxRows: elecLimit === 'full45k' ? undefined : 8000,
      });
    };
    reader.readAsText(file);
  };

  const filteredTasks = useMemo(() => {
    if (!inductData) return [];
    if (inductCatFilter === 'all') return inductData.perTaskSample;
    return inductData.perTaskSample.filter((t) => t.category === inductCatFilter);
  }, [inductData, inductCatFilter]);

  const tabs: Array<{ id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
    { id: 'audit', label: 'Audit & Brier', icon: ShieldCheck },
    { id: 'induction', label: 'Blind Induction (52)', icon: Sparkles },
    { id: 'feynman', label: 'Noise-Robust SR', icon: FlaskConical },
    { id: 'scaling', label: 'Nested D+ Scaling', icon: Layers },
    { id: 'electricity', label: 'Electricity Closure', icon: Activity },
    { id: 'power', label: 'Power & Registry', icon: Scale },
  ];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-white border border-slate-200 p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <p className="text-[11px] font-mono uppercase tracking-wider text-teal-700 font-semibold">
              Project Genesis v2.9 · E1-R9 Validation Workbench
            </p>
            <h1 className="text-xl font-bold text-slate-900 mt-0.5">
              Blind Transfer, Active Procedure Induction &amp; Noise-Robust Scientific Discovery
            </h1>
            <p className="text-xs text-slate-600 mt-1 max-w-3xl">
              Preserves all frozen E1–E1-R8 records unmodified. Separates engineering verification
              from scientific validation. Does not claim general intelligence, autonomous discovery,
              or open-ended primitive invention.
            </p>
          </div>
          <div className="text-right font-mono text-[11px] text-slate-500">
            <div>Completed E1-R9 runs: <span className="text-slate-900 font-semibold">{r9Runs.length}</span></div>
            <div>SESOI: <span className="text-slate-900 font-semibold">±2.50 pp</span></div>
            <div>Disjoint seeds: <span className="text-slate-900 font-semibold">25101–31414 (n=60)</span></div>
          </div>
        </div>

        {/* Tabs */}
        <div className="mt-4 pt-3 border-t border-slate-200 flex flex-wrap gap-1.5">
          {tabs.map((t) => {
            const Icon = t.icon;
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => setActiveTab(t.id)}
                className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs border transition-colors cursor-pointer ${
                  active
                    ? 'bg-teal-700 text-white border-teal-700 font-semibold'
                    : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                {t.label}
              </button>
            );
          })}
        </div>
      </div>

      {busyMsg && (
        <div className="bg-teal-50 border border-teal-200 px-4 py-2.5 text-xs text-teal-900 font-mono">
          {busyMsg}
        </div>
      )}
      {errorMsg && (
        <div className="bg-rose-50 border border-rose-200 px-4 py-2.5 text-xs text-rose-900 flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* TAB 1: AUDIT & BRIER */}
      {activeTab === 'audit' && (
        <div className="space-y-4">
          <div className="bg-white border border-slate-200 p-5 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Phase 0 — Exact Murphy Brier Reconciliation, Affine Proof &amp; Inventory Audit
              </h2>
              <p className="text-xs text-slate-600 mt-0.5">
                Verifies |Brier_binned − (REL − RES + UNC)| &lt; 1e-8 and |Brier_raw − (REL − RES + UNC + WBV − 2·WBCov)| &lt; 1e-8,
                checks OpenML #151 Weka preprocessing, identifies omitted feynman_II_11_17, and audits Baseline F telemetry.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                onClick={() => handleRunAuditWithBundled(false)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium border border-slate-300 text-slate-800 hover:bg-slate-50 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" /> Quick Audit
              </button>
              <button
                type="button"
                onClick={() => handleRunAuditWithBundled(true)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-teal-700 text-white hover:bg-teal-800 cursor-pointer"
              >
                <Database className="w-3.5 h-3.5" /> Full Audit (Real ARFF + 99 Eqs)
              </button>
            </div>
          </div>

          {auditData ? (
            <>
              <div className="bg-white border border-slate-200 p-4 text-xs text-slate-700 space-y-1.5">
                <div className="flex flex-wrap justify-between gap-2">
                  <span className="font-semibold text-slate-900">Run {auditRun?.runId}</span>
                  <span className="font-mono text-slate-500">
                    algoHash: {auditRun?.splitHashes?.algorithmicHash}
                  </span>
                </div>
                <p>{auditData.brierRootCause}</p>
              </div>

              {/* Exact Murphy Table */}
              <div className="bg-white border border-slate-200 overflow-x-auto">
                <div className="px-4 py-2.5 border-b border-slate-200 text-xs font-semibold text-slate-900">
                  Exact Brier / Murphy Decomposition Check (Tolerance &lt; 1e-8)
                </div>
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="text-left px-3 py-2 font-medium">Model</th>
                      <th className="text-right px-3 py-2 font-medium">n</th>
                      <th className="text-right px-3 py-2 font-medium">Brier Raw</th>
                      <th className="text-right px-3 py-2 font-medium">Brier Binned</th>
                      <th className="text-right px-3 py-2 font-medium">REL</th>
                      <th className="text-right px-3 py-2 font-medium">RES</th>
                      <th className="text-right px-3 py-2 font-medium">UNC</th>
                      <th className="text-right px-3 py-2 font-medium">WBV−2·WBCov</th>
                      <th className="text-right px-3 py-2 font-medium">|Err Binned|</th>
                      <th className="text-right px-3 py-2 font-medium">|Err Raw|</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {auditData.brierRows.map((r) => (
                      <tr key={r.modelId}>
                        <td className="px-3 py-2 font-sans text-slate-800">{r.label}</td>
                        <td className="px-3 py-2 text-right">{r.scoredCount.toLocaleString()}</td>
                        <td className="px-3 py-2 text-right">{r.directBrierRaw.toFixed(6)}</td>
                        <td className="px-3 py-2 text-right">{r.directBrierBinned.toFixed(6)}</td>
                        <td className="px-3 py-2 text-right">{r.reliability.toFixed(6)}</td>
                        <td className="px-3 py-2 text-right">{r.resolution.toFixed(6)}</td>
                        <td className="px-3 py-2 text-right">{r.uncertainty.toFixed(6)}</td>
                        <td className="px-3 py-2 text-right">{r.withinBinResidual.toFixed(6)}</td>
                        <td className="px-3 py-2 text-right text-emerald-700">
                          {r.binnedAbsError.toExponential(1)}
                        </td>
                        <td className="px-3 py-2 text-right text-emerald-700">
                          {r.rawExactAbsError.toExponential(1)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* 3 Audit Summary Cards */}
              <div className="grid md:grid-cols-3 gap-4">
                <div className="bg-white border border-slate-200 p-4 text-xs space-y-1.5">
                  <div className="font-semibold text-slate-900">0.2 Affine Cancellation Proof</div>
                  <div className="font-mono text-slate-700">
                    Exact float err: {auditData.affineProof.maxAbsErrorExactFloat.toExponential(2)}
                  </div>
                  <div className="font-mono text-slate-700">
                    6-dec rounded err: {auditData.affineProof.maxAbsError6DecRounded.toExponential(2)}
                  </div>
                  <p className="text-slate-600">{auditData.affineProof.note}</p>
                </div>

                <div className="bg-white border border-slate-200 p-4 text-xs space-y-1.5">
                  <div className="font-semibold text-slate-900">0.3 Canonical 100-Eq Feynman Map</div>
                  <div className="font-mono text-slate-700">
                    PMLB present: {auditData.feynmanInventory.pmlbPresentCount} / {auditData.feynmanInventory.canonicalCount}
                  </div>
                  <div className="font-mono text-amber-800">
                    Omitted: {auditData.feynmanInventory.omittedIds.join(', ') || 'none'}
                  </div>
                  <div className="font-mono text-[11px] bg-slate-50 p-1.5 border border-slate-200">
                    {auditData.feynmanInventory.recoveredEquation.target} ={' '}
                    {auditData.feynmanInventory.recoveredEquation.formula}
                  </div>
                  <p className="text-slate-600">
                    In frozen grammar:{' '}
                    <span className="font-semibold text-emerald-700">
                      {String(auditData.feynmanInventory.operatorsInFrozenGrammar)}
                    </span>{' '}
                    ({auditData.feynmanInventory.requiredOperators.join(', ')})
                  </p>
                </div>

                <div className="bg-white border border-slate-200 p-4 text-xs space-y-1.5">
                  <div className="font-semibold text-slate-900">0.4 Corrected Baseline F Telemetry</div>
                  <div className="font-mono text-slate-700">
                    A macro5: {auditData.baselineFTelemetry.architectureA.macro5Pct}% (tools:{' '}
                    {auditData.baselineFTelemetry.architectureA.actualToolCalls})
                  </div>
                  <div className="font-mono text-slate-700">
                    F macro5: {auditData.baselineFTelemetry.architectureFFixed.macro5Pct}% (tools:{' '}
                    {auditData.baselineFTelemetry.architectureFFixed.actualToolCalls} /{' '}
                    {auditData.baselineFTelemetry.architectureFFixed.maxPermittedToolCalls})
                  </div>
                  <div className="text-slate-600">
                    Distinct init/post checksums:{' '}
                    <span className="font-semibold text-emerald-700">
                      {auditData.baselineFTelemetry.architectureFFixed.distinctInitChecksum &&
                      auditData.baselineFTelemetry.architectureFFixed.distinctPostChecksum
                        ? 'VERIFIED'
                        : 'CHECK'}
                    </span>
                  </div>
                </div>
              </div>
            </>
          ) : (
            <div className="bg-white border border-dashed border-slate-300 p-8 text-center text-xs text-slate-500">
              Click <strong>Quick Audit</strong> or <strong>Full Audit</strong> to run E1-R9 Phase 0 checks.
            </div>
          )}
        </div>
      )}

      {/* TAB 2: BLIND INDUCTION (52 STRUCTURES) */}
      {activeTab === 'induction' && (
        <div className="space-y-4">
          <div className="bg-white border border-slate-200 p-5 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Phase 1 (Primary) — Blind Active Procedure Induction (52 Distinct Structures)
              </h2>
              <p className="text-xs text-slate-600 mt-0.5">
                Opaque primitive aliases, strict black-box numeric oracle with canary guard, 8 held-out
                transfer structures, depths 1–7, nonlinear, conditional, state-reuse, 3D/4D, noisy &amp;
                20% contradictory demos.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <label className="flex items-center gap-1.5 text-slate-600">
                Max queries:
                <select
                  value={inductBudget}
                  onChange={(e) => setInductBudget(Number(e.target.value))}
                  className="border border-slate-300 px-2 py-1 bg-white font-mono"
                >
                  {[0, 1, 2, 4].map((b) => (
                    <option key={b} value={b}>
                      {b}
                    </option>
                  ))}
                </select>
              </label>
              <label className="flex items-center gap-1.5 text-slate-600">
                Cand. budget:
                <select
                  value={inductCandBudget}
                  onChange={(e) => setInductCandBudget(Number(e.target.value))}
                  className="border border-slate-300 px-2 py-1 bg-white font-mono"
                >
                  {[160, 320, 420].map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </label>
              <button
                type="button"
                onClick={() =>
                  onRunInduction({
                    maxQueryBudget: inductBudget,
                    candidateBudget: inductCandBudget,
                    seed: 25101,
                  })
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-teal-700 text-white font-medium hover:bg-teal-800 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" /> Run 52-Task Suite
              </button>
            </div>
          </div>

          {inductData ? (
            <>
              <div className="bg-amber-50 border border-amber-200 px-4 py-2.5 text-xs text-amber-950">
                <strong>Scope disclosure:</strong> {inductData.scopeDisclosure}
              </div>

              <div className="bg-white border border-slate-200 overflow-x-auto">
                <div className="px-4 py-2.5 border-b border-slate-200 flex justify-between text-xs">
                  <span className="font-semibold text-slate-900">
                    6 Architectures Across 52 Sealed Structures (Run {inductRun?.runId})
                  </span>
                  <span className="font-mono text-slate-500">
                    Canary breaches: {inductData.canaryTriggeredCount} · algoHash:{' '}
                    {inductRun?.splitHashes?.algorithmicHash}
                  </span>
                </div>
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="text-left px-3 py-2 font-medium">Architecture</th>
                      <th className="text-right px-3 py-2 font-medium">Exact OOD %</th>
                      <th className="text-right px-3 py-2 font-medium">In-Range %</th>
                      <th className="text-right px-3 py-2 font-medium">Shifted %</th>
                      <th className="text-right px-3 py-2 font-medium">D1–2 %</th>
                      <th className="text-right px-3 py-2 font-medium">D4–5 %</th>
                      <th className="text-right px-3 py-2 font-medium">D6–7 %</th>
                      <th className="text-right px-3 py-2 font-medium">Transfer (8)</th>
                      <th className="text-right px-3 py-2 font-medium">Contra %</th>
                      <th className="text-right px-3 py-2 font-medium">Avg Q</th>
                      <th className="text-right px-3 py-2 font-medium">Ops/Task</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {inductData.architectureSummaries.map((s) => (
                      <tr key={s.modelId}>
                        <td className="px-3 py-2 font-sans text-slate-900 font-medium">{s.label}</td>
                        <td className="px-3 py-2 text-right font-semibold">{s.exactInductionPct.toFixed(1)}%</td>
                        <td className="px-3 py-2 text-right">{s.inRangeAccPct.toFixed(1)}%</td>
                        <td className="px-3 py-2 text-right">{s.oodShiftedAccPct.toFixed(1)}%</td>
                        <td className="px-3 py-2 text-right">{s.simpleD1D2Pct.toFixed(0)}%</td>
                        <td className="px-3 py-2 text-right">{s.depth45Pct.toFixed(0)}%</td>
                        <td className="px-3 py-2 text-right">{s.depth67Pct.toFixed(0)}%</td>
                        <td className="px-3 py-2 text-right">{s.transferHoldoutPct.toFixed(1)}%</td>
                        <td className="px-3 py-2 text-right">{s.contradictoryPct.toFixed(1)}%</td>
                        <td className="px-3 py-2 text-right">{s.avgQueriesUsed.toFixed(2)}</td>
                        <td className="px-3 py-2 text-right">{s.avgSearchOps.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Query strategy sweep + Falsification */}
              <div className="grid lg:grid-cols-2 gap-4">
                <div className="bg-white border border-slate-200 overflow-x-auto">
                  <div className="px-4 py-2.5 border-b border-slate-200 text-xs font-semibold text-slate-900">
                    D+ Query Strategy × Budget Sweep (0 / 1 / 2 / 4)
                  </div>
                  <table className="w-full text-xs">
                    <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                      <tr>
                        <th className="text-left px-3 py-1.5 font-medium">Strategy</th>
                        <th className="text-right px-3 py-1.5 font-medium">Budget</th>
                        <th className="text-right px-3 py-1.5 font-medium">Exact %</th>
                        <th className="text-right px-3 py-1.5 font-medium">Shifted %</th>
                        <th className="text-right px-3 py-1.5 font-medium">Transfer %</th>
                        <th className="text-right px-3 py-1.5 font-medium">Avg Q</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      {inductData.strategySweepDPlus.map((row, idx) => (
                        <tr key={`${row.strategy}-${row.budget}-${idx}`}>
                          <td className="px-3 py-1.5 font-sans text-slate-800">{row.strategy}</td>
                          <td className="px-3 py-1.5 text-right">{row.budget}</td>
                          <td className="px-3 py-1.5 text-right">{row.exactInductionPct.toFixed(1)}%</td>
                          <td className="px-3 py-1.5 text-right">{row.oodShiftedAccPct.toFixed(1)}%</td>
                          <td className="px-3 py-1.5 text-right">{row.transferHoldoutPct.toFixed(1)}%</td>
                          <td className="px-3 py-1.5 text-right">{row.avgQueriesUsed.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="bg-white border border-slate-200 overflow-x-auto">
                  <div className="px-4 py-2.5 border-b border-slate-200 text-xs font-semibold text-slate-900">
                    Leakage &amp; Perturbation Falsification Checks
                  </div>
                  <table className="w-full text-xs">
                    <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                      <tr>
                        <th className="text-left px-3 py-1.5 font-medium">Check</th>
                        <th className="text-right px-3 py-1.5 font-medium">Base</th>
                        <th className="text-right px-3 py-1.5 font-medium">Perturbed</th>
                        <th className="text-right px-3 py-1.5 font-medium">Δ</th>
                        <th className="text-center px-3 py-1.5 font-medium">Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {inductData.falsificationChecks.map((fc) => (
                        <tr key={fc.testName}>
                          <td className="px-3 py-2 text-slate-800">
                            <div className="font-medium">{fc.testName}</div>
                            <div className="text-[11px] text-slate-500">{fc.note}</div>
                          </td>
                          <td className="px-3 py-2 text-right font-mono">{fc.baselineExactPct}</td>
                          <td className="px-3 py-2 text-right font-mono">{fc.perturbedExactPct}</td>
                          <td className="px-3 py-2 text-right font-mono">{fc.deltaPp}</td>
                          <td className="px-3 py-2 text-center">
                            {fc.passed ? (
                              <span className="inline-flex items-center gap-1 text-emerald-700 font-semibold">
                                <CheckCircle2 className="w-3.5 h-3.5" /> PASS
                              </span>
                            ) : (
                              <span className="text-rose-700 font-semibold">FAIL</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* Per-task inspector */}
              <div className="bg-white border border-slate-200 overflow-x-auto">
                <div className="px-4 py-2.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-slate-900">
                    Per-Task D+ Outcomes ({filteredTasks.length} / {inductData.perTaskSample.length})
                  </span>
                  <select
                    value={inductCatFilter}
                    onChange={(e) => setInductCatFilter(e.target.value)}
                    className="border border-slate-300 px-2 py-1 bg-white text-xs"
                  >
                    <option value="all">All categories</option>
                    <option value="simple_d1_d2">simple_d1_d2</option>
                    <option value="depth_3">depth_3</option>
                    <option value="depth_4_5">depth_4_5</option>
                    <option value="depth_6_7">depth_6_7</option>
                    <option value="nonlinear">nonlinear</option>
                    <option value="conditional">conditional</option>
                    <option value="state_reuse">state_reuse</option>
                    <option value="high_dim_3d_4d">high_dim_3d_4d</option>
                    <option value="heldout_transfer">heldout_transfer</option>
                  </select>
                </div>
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="text-left px-3 py-1.5 font-medium">ID</th>
                      <th className="text-left px-3 py-1.5 font-medium">Category</th>
                      <th className="text-right px-3 py-1.5 font-medium">Depth</th>
                      <th className="text-right px-3 py-1.5 font-medium">Dim</th>
                      <th className="text-center px-3 py-1.5 font-medium">Exact OOD</th>
                      <th className="text-right px-3 py-1.5 font-medium">Shifted %</th>
                      <th className="text-right px-3 py-1.5 font-medium">Q Used</th>
                      <th className="text-left px-3 py-1.5 font-medium">Inferred Opaque Desc</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                    {filteredTasks.slice(0, 26).map((t) => (
                      <tr key={t.structureId}>
                        <td className="px-3 py-1.5 text-slate-900 font-semibold">{t.structureId}</td>
                        <td className="px-3 py-1.5 font-sans text-slate-600">{t.category}</td>
                        <td className="px-3 py-1.5 text-right">{t.depth}</td>
                        <td className="px-3 py-1.5 text-right">{t.dim}</td>
                        <td className="px-3 py-1.5 text-center">
                          <span className={t.exactOodInducted ? 'text-emerald-700 font-semibold' : 'text-slate-400'}>
                            {t.exactOodInducted ? 'YES' : 'NO'}
                          </span>
                        </td>
                        <td className="px-3 py-1.5 text-right">{t.oodShiftedAccPct.toFixed(1)}%</td>
                        <td className="px-3 py-1.5 text-right">{t.queriesUsed}</td>
                        <td className="px-3 py-1.5 text-slate-600 truncate max-w-[260px]">{t.inferredExprDesc}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <div className="bg-white border border-dashed border-slate-300 p-8 text-center text-xs text-slate-500">
              Click <strong>Run 52-Task Suite</strong> to evaluate all 6 architectures, query strategy sweep, and leakage falsification checks.
            </div>
          )}
        </div>
      )}

      {/* TAB 3: NOISE-ROBUST FEYNMAN SR */}
      {activeTab === 'feynman' && (
        <div className="space-y-4">
          <div className="bg-white border border-slate-200 p-5 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Phase 2 — Noise-Robust Scientific Symbolic Discovery (99 PMLB + Recovered II.11.17)
              </h2>
              <p className="text-xs text-slate-600 mt-0.5">
                Tests 6 scoring strategies (Beam-SR, Genesis OLS, Huber, Tukey, RANSAC, Consensus) across 7 mathematically registered noise conditions. Zero src/engine/* imports in evaluator.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                value={feynLimit}
                onChange={(e) => setFeynLimit(e.target.value as 'subset20' | 'all99')}
                className="border border-slate-300 px-2 py-1 bg-white"
              >
                <option value="all99">All 99 + II.11.17</option>
                <option value="subset20">Fast 20 + II.11.17</option>
              </select>
              <select
                value={feynNoiseMode}
                onChange={(e) => setFeynNoiseMode(e.target.value as 'all7' | 'core3')}
                className="border border-slate-300 px-2 py-1 bg-white"
              >
                <option value="all7">All 7 noise levels</option>
                <option value="core3">Core 3 (clean, 5% G, 15% out)</option>
              </select>
              <button
                type="button"
                onClick={handleRunFeynmanBundled}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-teal-700 text-white font-medium hover:bg-teal-800 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" /> Run Feynman R9
              </button>
            </div>
          </div>

          {feynData ? (
            <>
              <div className="bg-white border border-slate-200 overflow-x-auto">
                <div className="px-4 py-2.5 border-b border-slate-200 flex justify-between text-xs">
                  <span className="font-semibold text-slate-900">
                    Exact Symbolic Equivalence (%) — Strategy × Noise Matrix ({feynData.evaluatedPmlbCount} PMLB eqs)
                  </span>
                  <span className="font-mono text-slate-500">
                    H3: {feynData.h3Supported ? 'SUPPORTED' : 'FALSIFIED'} · grammar {feynData.grammarChecksum}
                  </span>
                </div>
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="text-left px-3 py-2 font-medium">Strategy</th>
                      {feynData.noiseConditions.map((nid) => (
                        <th key={nid} className="text-right px-3 py-2 font-medium font-mono">
                          {nid}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {feynData.matrixRows.map((row) => (
                      <tr key={row.strategyId}>
                        <td className="px-3 py-2 font-sans text-slate-900 font-medium">{row.label}</td>
                        {feynData.noiseConditions.map((nid) => (
                          <td key={nid} className="px-3 py-2 text-right">
                            {(row.equivByNoise[nid] ?? 0).toFixed(1)}%
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="bg-white border border-slate-200 p-4 text-xs space-y-1">
                <div className="font-semibold text-slate-900">
                  Separately Reported Recovered Equation: feynman_II_11_17
                </div>
                <p className="text-slate-600 font-mono">
                  n = n_0*(1 + p_d*Ef*cos(theta)/(kb*T)) — clean exact equiv hits:{' '}
                  {feynData.recoveredII1117Results.filter((r) => r.noiseId === 'clean' && r.exactEquiv).length} /{' '}
                  {feynData.recoveredII1117Results.filter((r) => r.noiseId === 'clean').length} strategies
                </p>
                <p className="text-slate-600">{feynData.h3Summary}</p>
              </div>
            </>
          ) : (
            <div className="bg-white border border-dashed border-slate-300 p-8 text-center text-xs text-slate-500">
              Click <strong>Run Feynman R9</strong> to load the bundled 99-equation PMLB manifest and evaluate all robust scorers.
            </div>
          )}

          {/* Unavailable external SR baselines */}
          <div className="bg-slate-50 border border-slate-200 p-4 text-xs space-y-2">
            <div className="font-semibold text-slate-900">
              Explicitly Unavailable External Baselines (Zero Synthetic Substitutes)
            </div>
            <div className="grid sm:grid-cols-2 gap-3">
              {UNAVAILABLE_EXTERNAL_SR_BASELINES.map((b) => (
                <div key={b.name} className="bg-white border border-slate-200 p-3">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-slate-900">{b.name}</span>
                    <span className="font-mono text-[10px] uppercase text-amber-800 font-semibold">
                      {b.status}
                    </span>
                  </div>
                  <p className="text-slate-600 mt-1">{b.reason}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* TAB 4: NESTED D+ SCALING */}
      {activeTab === 'scaling' && (
        <div className="space-y-4">
          <div className="bg-white border border-slate-200 p-5 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Phase 3 — Strictly Nested D+ Hybrid Memory Scaling (M₁₂₈ ⊂ M₁ₖ ⊂ M₁₀ₖ ⊂ M₅₀ₖ)
              </h2>
              <p className="text-xs text-slate-600 mt-0.5">
                Fixed target rules &amp; fixed query set. Includes HNSW-Lite, Recall@10 = N/A for D, 4 frozen-threshold fallback triggers, and N=10,000 dip diagnosis ablation.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                value={scaleMode}
                onChange={(e) => setScaleMode(e.target.value as 'native' | 'matched_resource')}
                className="border border-slate-300 px-2 py-1 bg-white"
              >
                <option value="native">Native Mode</option>
                <option value="matched_resource">Matched-Resource Mode</option>
              </select>
              <select
                value={scaleMaxN}
                onChange={(e) => setScaleMaxN(Number(e.target.value) as 10000 | 50000)}
                className="border border-slate-300 px-2 py-1 bg-white font-mono"
              >
                <option value={50000}>128 → 50,000</option>
                <option value={10000}>128 → 10,000 (fast)</option>
              </select>
              <button
                type="button"
                onClick={() =>
                  onRunScaling({
                    sizes: scaleMaxN === 50000 ? [128, 1000, 10000, 50000] : [128, 1000, 10000],
                    budgetMode: scaleMode,
                    queryCount: 40,
                  })
                }
                className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-teal-700 text-white font-medium hover:bg-teal-800 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" /> Run Nested Scaling
              </button>
            </div>
          </div>

          {scaleData ? (
            <>
              <div className="bg-emerald-50 border border-emerald-200 px-4 py-2 text-xs text-emerald-900 flex flex-wrap justify-between gap-2">
                <span>
                  Prefix nesting check:{' '}
                  <strong>{scaleData.allPrefixesStrictlyNested ? 'ALL STRICTLY NESTED (PASS)' : 'FAIL'}</strong>{' '}
                  ({scaleData.nestedPrefixHashes.map((h) => `N=${h.sizeN}:${h.prefix128Hash.slice(0, 6)}`).join(' · ')})
                </span>
                <span className="font-mono">H4: {scaleData.h4Supported ? 'SUPPORTED' : 'FALSIFIED'}</span>
              </div>

              <div className="bg-white border border-slate-200 overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="text-right px-3 py-2 font-medium">N</th>
                      <th className="text-left px-3 py-2 font-medium">Architecture</th>
                      <th className="text-right px-3 py-2 font-medium">Acc %</th>
                      <th className="text-right px-3 py-2 font-medium">Recall@10</th>
                      <th className="text-right px-3 py-2 font-medium">FB Rate</th>
                      <th className="text-right px-3 py-2 font-medium">Cands</th>
                      <th className="text-right px-3 py-2 font-medium">Query Ops</th>
                      <th className="text-right px-3 py-2 font-medium">Lifecycle Ops</th>
                      <th className="text-right px-3 py-2 font-medium">Warm p50 µs</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {scaleData.rows.map((r) => (
                      <tr key={`${r.sizeN}-${r.architecture}`}>
                        <td className="px-3 py-1.5 text-right">{r.sizeN.toLocaleString()}</td>
                        <td className="px-3 py-1.5 font-sans text-slate-900 font-medium">{r.architecture}</td>
                        <td className="px-3 py-1.5 text-right">{r.taskAccuracyPct.toFixed(2)}%</td>
                        <td className="px-3 py-1.5 text-right">
                          {r.recallAt10Pct === null ? (
                            <span className="text-slate-400">N/A</span>
                          ) : (
                            `${r.recallAt10Pct.toFixed(1)}%`
                          )}
                        </td>
                        <td className="px-3 py-1.5 text-right">
                          {r.fallbackTriggerRatePct === null ? '—' : `${r.fallbackTriggerRatePct.toFixed(1)}%`}
                        </td>
                        <td className="px-3 py-1.5 text-right">{r.avgCandidateCount.toLocaleString()}</td>
                        <td className="px-3 py-1.5 text-right">{r.queryOps.toLocaleString()}</td>
                        <td className="px-3 py-1.5 text-right">{r.totalLifecycleOps.toLocaleString()}</td>
                        <td className="px-3 py-1.5 text-right">{r.warmMedianLatencyUs.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="grid lg:grid-cols-2 gap-4">
                <div className="bg-white border border-slate-200 overflow-x-auto">
                  <div className="px-4 py-2.5 border-b border-slate-200 text-xs font-semibold text-slate-900">
                    N = 10,000 Dip Diagnosis Single-Factor Ablation
                  </div>
                  <table className="w-full text-xs">
                    <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                      <tr>
                        <th className="text-left px-3 py-1.5 font-medium">Factor</th>
                        <th className="text-right px-3 py-1.5 font-medium">Acc@1k</th>
                        <th className="text-right px-3 py-1.5 font-medium">Acc@10k</th>
                        <th className="text-right px-3 py-1.5 font-medium">Δ (pp)</th>
                        <th className="text-center px-3 py-1.5 font-medium">Explains Dip?</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {scaleData.dipAblations.map((d) => (
                        <tr key={d.factorId}>
                          <td className="px-3 py-2 text-slate-800">
                            <div className="font-medium">{d.label}</div>
                            <div className="text-[11px] text-slate-500">{d.mechanismNote}</div>
                          </td>
                          <td className="px-3 py-2 text-right font-mono">{d.accAt1kPct.toFixed(2)}%</td>
                          <td className="px-3 py-2 text-right font-mono">{d.accAt10kPct.toFixed(2)}%</td>
                          <td className="px-3 py-2 text-right font-mono">{d.delta10kMinus1kPp >= 0 ? `+${d.delta10kMinus1kPp.toFixed(2)}` : d.delta10kMinus1kPp.toFixed(2)}</td>
                          <td className="px-3 py-2 text-center font-mono text-[11px]">
                            {d.explainsE1R8Dip ? (
                              <span className="text-amber-800 font-semibold">YES</span>
                            ) : (
                              <span className="text-slate-400">no</span>
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <div className="bg-white border border-slate-200 overflow-x-auto">
                  <div className="px-4 py-2.5 border-b border-slate-200 text-xs font-semibold text-slate-900">
                    4 Frozen-Threshold D+ Fallback Triggers (Largest N)
                  </div>
                  <table className="w-full text-xs">
                    <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                      <tr>
                        <th className="text-left px-3 py-1.5 font-medium">Trigger Mode</th>
                        <th className="text-right px-3 py-1.5 font-medium">τ</th>
                        <th className="text-right px-3 py-1.5 font-medium">Acc %</th>
                        <th className="text-right px-3 py-1.5 font-medium">FB %</th>
                        <th className="text-right px-3 py-1.5 font-medium">FB Prec %</th>
                        <th className="text-right px-3 py-1.5 font-medium">Q Ops</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      {scaleData.triggerComparison
                        .filter((t) => t.sizeN === Math.max(...scaleData.sizes))
                        .map((t) => (
                          <tr key={`${t.triggerMode}-${t.sizeN}`}>
                            <td className="px-3 py-1.5 font-sans text-slate-800">{t.triggerMode}</td>
                            <td className="px-3 py-1.5 text-right">{t.frozenThreshold.toFixed(3)}</td>
                            <td className="px-3 py-1.5 text-right">{t.taskAccuracyPct.toFixed(2)}%</td>
                            <td className="px-3 py-1.5 text-right">{t.fallbackTriggerRatePct.toFixed(1)}%</td>
                            <td className="px-3 py-1.5 text-right">{t.fallbackPrecisionPct.toFixed(1)}%</td>
                            <td className="px-3 py-1.5 text-right">{t.queryOps.toLocaleString()}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </>
          ) : (
            <div className="bg-white border border-dashed border-slate-300 p-8 text-center text-xs text-slate-500">
              Click <strong>Run Nested Scaling</strong> to run strictly nested M₁₂₈ ⊂ M₁ₖ ⊂ M₁₀ₖ ⊂ M₅₀ₖ scaling and dip ablations.
            </div>
          )}
        </div>
      )}

      {/* TAB 5: ELECTRICITY CLOSURE */}
      {activeTab === 'electricity' && (
        <div className="space-y-4">
          <div className="bg-white border border-slate-200 p-5 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Phase 4 — OpenML #151 Electricity Benchmark Closure (3 Preprocessing Regimes)
              </h2>
              <p className="text-xs text-slate-600 mt-0.5">
                9 online models on identical common rows, exact Murphy Brier decomposition (&lt; 1e-12), and paired B=20 block 95% CIs vs Persistence &amp; Online Logistic.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <select
                value={elecRegime}
                onChange={(e) => setElecRegime(e.target.value as PreprocessingRegime)}
                className="border border-slate-300 px-2 py-1 bg-white"
              >
                {(Object.keys(REGIME_LABELS) as PreprocessingRegime[]).map((r) => (
                  <option key={r} value={r}>
                    {REGIME_LABELS[r]}
                  </option>
                ))}
              </select>
              <select
                value={elecLimit}
                onChange={(e) => setElecLimit(e.target.value as 'fast8k' | 'full45k')}
                className="border border-slate-300 px-2 py-1 bg-white"
              >
                <option value="full45k">Full 45,312 rows</option>
                <option value="fast8k">Fast 8,000 rows</option>
              </select>
              <button
                type="button"
                onClick={handleRunElecBundled}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-teal-700 text-white font-medium hover:bg-teal-800 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" /> Run Bundled ARFF
              </button>
              <label className="inline-flex items-center gap-1.5 px-3 py-1.5 border border-slate-300 text-slate-700 hover:bg-slate-50 cursor-pointer">
                <FileUp className="w-3.5 h-3.5" /> Upload .arff
                <input type="file" accept=".arff,.txt" onChange={handleUploadArff} className="hidden" />
              </label>
            </div>
          </div>

          {elecData ? (
            <>
              <div className="bg-white border border-slate-200 p-4 text-xs text-slate-700 space-y-1">
                <div className="flex flex-wrap justify-between gap-2">
                  <span className="font-semibold text-slate-900">
                    Regime: {REGIME_LABELS[elecData.regime]} · Common rows: {elecData.commonEvaluatedRows.toLocaleString()}
                  </span>
                  <span className="font-mono text-emerald-700">
                    Max Murphy err: binned={elecData.maxBinnedMurphyError.toExponential(1)}, raw={elecData.maxRawExactMurphyError.toExponential(1)}
                  </span>
                </div>
                <p>{elecData.causalityDisclosure}</p>
              </div>

              <div className="bg-white border border-slate-200 overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="text-left px-3 py-2 font-medium">Model</th>
                      <th className="text-right px-3 py-2 font-medium">Acc %</th>
                      <th className="text-right px-3 py-2 font-medium">BalAcc %</th>
                      <th className="text-right px-3 py-2 font-medium">MacroF1 %</th>
                      <th className="text-right px-3 py-2 font-medium">Brier Raw</th>
                      <th className="text-right px-3 py-2 font-medium">LogLoss</th>
                      <th className="text-right px-3 py-2 font-medium">REL</th>
                      <th className="text-right px-3 py-2 font-medium">RES</th>
                      <th className="text-right px-3 py-2 font-medium">ECE</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {elecData.models.map((m) => (
                      <tr key={m.modelId}>
                        <td className="px-3 py-1.5 font-sans text-slate-900 font-medium">{m.label}</td>
                        <td className="px-3 py-1.5 text-right">{m.accuracyPct.toFixed(2)}%</td>
                        <td className="px-3 py-1.5 text-right">{m.balancedAccuracyPct.toFixed(2)}%</td>
                        <td className="px-3 py-1.5 text-right">{m.macroF1Pct.toFixed(2)}%</td>
                        <td className="px-3 py-1.5 text-right">{m.brierRaw.toFixed(5)}</td>
                        <td className="px-3 py-1.5 text-right">{m.logLoss.toFixed(5)}</td>
                        <td className="px-3 py-1.5 text-right">{m.murphy.reliability.toFixed(5)}</td>
                        <td className="px-3 py-1.5 text-right">{m.murphy.resolution.toFixed(5)}</td>
                        <td className="px-3 py-1.5 text-right">{m.murphy.ece.toFixed(4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="bg-white border border-slate-200 overflow-x-auto">
                <div className="px-4 py-2.5 border-b border-slate-200 text-xs font-semibold text-slate-900">
                  Paired Block Contrasts (B = {elecData.blockCount}) — Genesis Models vs Persistence
                </div>
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                    <tr>
                      <th className="text-left px-3 py-1.5 font-medium">Pair</th>
                      <th className="text-left px-3 py-1.5 font-medium">Metric</th>
                      <th className="text-right px-3 py-1.5 font-medium">Mean Δ</th>
                      <th className="text-right px-3 py-1.5 font-medium">95% CI</th>
                      <th className="text-center px-3 py-1.5 font-medium">Better?</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {elecData.contrastsVsPersistence
                      .filter(
                        (c) =>
                          c.pair.startsWith('specialized_esp_d') ||
                          c.pair.startsWith('unified_g') ||
                          c.pair.startsWith('online_logistic')
                      )
                      .map((c, idx) => (
                        <tr key={`${c.pair}-${c.metric}-${idx}`}>
                          <td className="px-3 py-1.5 font-sans text-slate-800">{c.pair}</td>
                          <td className="px-3 py-1.5">{c.metric}</td>
                          <td className="px-3 py-1.5 text-right">{c.diffMean.toFixed(4)}</td>
                          <td className="px-3 py-1.5 text-right">
                            [{c.ci95Low.toFixed(4)}, {c.ci95High.toFixed(4)}]
                          </td>
                          <td className="px-3 py-1.5 text-center">
                            {c.betterThanBaseline ? (
                              <span className="text-emerald-700 font-semibold">YES</span>
                            ) : (
                              <span className="text-slate-400">no</span>
                            )}
                          </td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <div className="bg-white border border-dashed border-slate-300 p-8 text-center text-xs text-slate-500">
              Select a preprocessing regime and click <strong>Run Bundled ARFF</strong> (or upload a local <code>.arff</code> file).
            </div>
          )}
        </div>
      )}

      {/* TAB 6: POWER & REGISTRY */}
      {activeTab === 'power' && (
        <div className="space-y-4">
          <div className="bg-white border border-slate-200 p-5 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Phase 5 — Prospective Power Analysis &amp; Split Hash Registry
              </h2>
              <p className="text-xs text-slate-600 mt-0.5">
                Computes exact paired sample sizes for 80% / 90% power at SESOI = ±2.50 pp (unadjusted α=0.05 &amp; Holm α/6=0.0083) using executed E1-R8 pilot SD_diff.
              </p>
            </div>
            <button
              type="button"
              onClick={onRunPower}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-teal-700 text-white text-xs font-medium hover:bg-teal-800 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" /> Compute Power Table
            </button>
          </div>

          {powerData?.rows ? (
            <div className="bg-white border border-slate-200 overflow-x-auto">
              <table className="w-full text-xs">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                  <tr>
                    <th className="text-left px-3 py-2 font-medium">Contrast</th>
                    <th className="text-left px-3 py-2 font-medium">Correction</th>
                    <th className="text-right px-3 py-2 font-medium">Pilot SD (pp)</th>
                    <th className="text-right px-3 py-2 font-medium">Cohen d_z</th>
                    <th className="text-right px-3 py-2 font-medium">Power @ n=30</th>
                    <th className="text-right px-3 py-2 font-medium">Power @ n=60</th>
                    <th className="text-right px-3 py-2 font-medium">n (80%)</th>
                    <th className="text-right px-3 py-2 font-medium">n (90%)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {powerData.rows.map((r, i) => (
                    <tr key={`${r.contrastLabel}-${i}`}>
                      <td className="px-3 py-1.5 font-sans text-slate-900">{r.contrastLabel}</td>
                      <td className="px-3 py-1.5 font-sans text-slate-600">{r.correctionLabel}</td>
                      <td className="px-3 py-1.5 text-right">{r.pilotSdDiffPp.toFixed(2)}</td>
                      <td className="px-3 py-1.5 text-right">{r.cohensDzAtSesoi.toFixed(3)}</td>
                      <td className="px-3 py-1.5 text-right text-amber-800">{r.powerAtN30Pct.toFixed(1)}%</td>
                      <td className="px-3 py-1.5 text-right">{r.powerAtN60Pct.toFixed(1)}%</td>
                      <td className="px-3 py-1.5 text-right font-semibold">{r.nFor80Power}</td>
                      <td className="px-3 py-1.5 text-right">{r.nFor90Power}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="bg-white border border-dashed border-slate-300 p-6 text-center text-xs text-slate-500">
              Click <strong>Compute Power Table</strong> to calculate E1-R9 prospective power requirements.
            </div>
          )}

          {/* Split Hash Registry */}
          <div className="bg-white border border-slate-200 overflow-x-auto">
            <div className="px-4 py-2.5 border-b border-slate-200 text-xs font-semibold text-slate-900">
              E1-R9 Split Hash Registry ({r9Runs.length} completed runs)
            </div>
            {r9Runs.length > 0 ? (
              <table className="w-full text-xs">
                <thead className="bg-slate-50 text-slate-600 border-b border-slate-200">
                  <tr>
                    <th className="text-left px-3 py-1.5 font-medium">Code</th>
                    <th className="text-left px-3 py-1.5 font-medium">Run ID</th>
                    <th className="text-left px-3 py-1.5 font-medium">Algorithmic Hash</th>
                    <th className="text-left px-3 py-1.5 font-medium">Runtime Hash</th>
                    <th className="text-left px-3 py-1.5 font-medium">Summary</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono text-[11px]">
                  {r9Runs.map(({ code, run }) => (
                    <tr key={run.runId}>
                      <td className="px-3 py-1.5 text-slate-900 font-semibold">{code}</td>
                      <td className="px-3 py-1.5">{run.runId}</td>
                      <td className="px-3 py-1.5 text-teal-800">{run.splitHashes?.algorithmicHash ?? '—'}</td>
                      <td className="px-3 py-1.5 text-slate-500">{run.splitHashes?.runtimeProfileHash ?? '—'}</td>
                      <td className="px-3 py-1.5 font-sans text-slate-600 max-w-md truncate">{run.conclusion}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <div className="p-6 text-center text-xs text-slate-500">
                No E1-R9 runs executed in this browser session yet.
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
