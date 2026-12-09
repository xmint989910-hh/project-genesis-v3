import React, { useMemo, useState } from 'react';
import { CheckCircle2, Play } from 'lucide-react';
import {
  buildStructuredPerspectivePrompt,
  INVESTIGATIVE_LENSES,
  RESEARCH_DISCIPLINES,
} from '../data/referenceData';
import { SANDBOX_ENVIRONMENTS } from '../engine/sandbox';
import type { EnvironmentId, GenesisState } from '../types/genesis';

interface DiscoveryLabProps {
  state: GenesisState;
  onRunDiscovery: (envId: EnvironmentId, seed: number) => void;
  onVerifyDiscovery: (id: string) => void;
  onLogPerspectiveToLedger: (title: string, summary: string) => void;
}

export const DiscoveryLab: React.FC<DiscoveryLabProps> = ({
  state,
  onRunDiscovery,
  onVerifyDiscovery,
  onLogPerspectiveToLedger,
}) => {
  const [envId, setEnvId] = useState<EnvironmentId>('thermal_valve');
  const [seed, setSeed] = useState<number>(314);
  const [disciplineIdx, setDisciplineIdx] = useState<number>(15); // Causality, world models, planning
  const [lensIdx, setLensIdx] = useState<number>(8); // Red-team falsification
  const [topic, setTopic] = useState<string>('separating observational correlation from causal intervention under hidden confounding');
  const [loggedNote, setLoggedNote] = useState<string | null>(null);

  const perspective = useMemo(
    () => buildStructuredPerspectivePrompt(disciplineIdx, lensIdx, topic),
    [disciplineIdx, lensIdx, topic]
  );

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-semibold text-slate-900">
          Scientific Discovery &amp; 20-Discipline Framework
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          Test whether the agent can formulate competing hypotheses, fit causal laws on held-out OOD intervals, and reproduce findings on independent random seeds. Generated ideas are never labeled discoveries until independently reproduced.
        </p>
      </div>

      {/* Autonomous Discovery Trial Runner */}
      <section className="bg-white border border-slate-200">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Autonomous Causal Law Discovery Trial (Stages 1–10)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Fits candidate equations on x ∈ [1, 7] and tests OOD extrapolation on x ∈ [7.5, 10].
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <select
              aria-label="Discovery target environment"
              value={envId}
              onChange={(e) => setEnvId(e.target.value as EnvironmentId)}
              className="px-3 py-1.5 text-xs border border-slate-300 bg-white"
            >
              {Object.values(SANDBOX_ENVIRONMENTS).map((e) => (
                <option key={e.id} value={e.id}>
                  {e.name}
                </option>
              ))}
            </select>
            <label className="inline-flex items-center gap-1.5 text-xs text-slate-700">
              <span>Seed</span>
              <input
                type="number"
                value={seed}
                onChange={(e) => setSeed(Number(e.target.value) || 314)}
                className="w-16 px-2 py-1.5 text-xs font-mono border border-slate-300 tabular-nums"
              />
            </label>
            <button
              type="button"
              onClick={() => {
                onRunDiscovery(envId, seed);
                setSeed((s) => s + 17);
              }}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium text-white bg-teal-700 hover:bg-teal-800 cursor-pointer whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5" />
              Run Discovery Trial
            </button>
          </div>
        </div>

        {state.discoveries.length === 0 ? (
          <div className="p-8 text-center text-xs text-slate-500">
            No discovery candidates generated yet. Click &ldquo;Run Discovery Trial&rdquo; to detect an anomaly and propose competing hypotheses.
          </div>
        ) : (
          <div className="divide-y divide-slate-200">
            {state.discoveries.map((d) => (
              <article key={d.id} className="p-6 space-y-3">
                <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
                  <div className="space-y-1">
                    <p className="text-xs font-mono text-slate-500">
                      {d.id} · {SANDBOX_ENVIRONMENTS[d.environmentId].name} · seed {d.seed} ·{' '}
                      <span
                        className={
                          d.status === 'independently_reproduced'
                            ? 'text-emerald-700 font-semibold'
                            : d.status === 'rejected'
                            ? 'text-rose-700 font-semibold'
                            : 'text-amber-700 font-semibold'
                        }
                      >
                        {d.status.replace(/_/g, ' ')}
                      </span>
                    </p>
                    <p className="text-sm font-mono font-semibold text-slate-900">
                      {d.proposedFormula}
                    </p>
                    <p className="text-xs text-slate-600">{d.anomalyDescription}</p>
                  </div>
                  <button
                    type="button"
                    onClick={() => onVerifyDiscovery(d.id)}
                    disabled={d.status === 'independently_reproduced'}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-40 cursor-pointer whitespace-nowrap shrink-0"
                  >
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    {d.status === 'independently_reproduced'
                      ? `Reproduced (${d.reproductionRuns} seeds)`
                      : 'Run Independent Reproduction (3 seeds)'}
                  </button>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs font-mono tabular-nums bg-slate-50 border border-slate-200 p-3">
                  <div>
                    <span className="text-slate-500 font-sans">Train R²: </span>
                    <strong className="text-slate-900">{d.trainR2}</strong>
                  </div>
                  <div>
                    <span className="text-slate-500 font-sans">OOD Extrapolation R²: </span>
                    <strong className="text-slate-900">{d.oodR2}</strong>
                  </div>
                  <div>
                    <span className="text-slate-500 font-sans">Reproduction checks: </span>
                    <strong className="text-slate-900">{d.reproductionRuns} fresh seeds</strong>
                  </div>
                </div>

                {d.reproductionRuns > 0 && (
                  <p className="text-xs font-mono text-teal-800">
                    Ground-truth reveal (post-verification): {d.trueFormulaHidden}
                  </p>
                )}

                <ul className="text-xs text-slate-600 space-y-0.5 pl-4 list-disc">
                  {d.competingHypotheses.map((h) => (
                    <li key={h}>{h}</li>
                  ))}
                </ul>
              </article>
            ))}
          </div>
        )}
      </section>

      {/* 20-Discipline x 10-Lens Analytical Framework (200 Perspectives) */}
      <section className="bg-white border border-slate-200 p-6 space-y-5">
        <div className="flex flex-col md:flex-row md:items-baseline justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              20-Discipline × 10-Lens Analytical Matrix (200 Perspectives)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Simulated analytical framework — clearly labeled as a single local structured prompt generator, never misrepresented as 200 independent researchers or agents.
            </p>
          </div>
          <span className="text-xs font-mono text-slate-500">
            Perspective {(disciplineIdx * 10 + lensIdx + 1)} / 200
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <div>
            <label htmlFor="disc-select" className="block text-xs font-medium text-slate-700 mb-1">
              Research Division (1–20)
            </label>
            <select
              id="disc-select"
              value={disciplineIdx}
              onChange={(e) => setDisciplineIdx(Number(e.target.value))}
              className="w-full px-3 py-2 text-xs border border-slate-300 bg-white"
            >
              {RESEARCH_DISCIPLINES.map((d, i) => (
                <option key={d} value={i}>
                  {String(i + 1).padStart(2, '0')}. {d}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="lens-select" className="block text-xs font-medium text-slate-700 mb-1">
              Investigative Lens (1–10)
            </label>
            <select
              id="lens-select"
              value={lensIdx}
              onChange={(e) => setLensIdx(Number(e.target.value))}
              className="w-full px-3 py-2 text-xs border border-slate-300 bg-white"
            >
              {INVESTIGATIVE_LENSES.map((l, i) => (
                <option key={l} value={i}>
                  {String(i + 1).padStart(2, '0')}. {l}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="topic-input" className="block text-xs font-medium text-slate-700 mb-1">
              Problem / Hypothesis Under Audit
            </label>
            <input
              id="topic-input"
              type="text"
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              className="w-full px-3 py-2 text-xs border border-slate-300 bg-white"
            />
          </div>
        </div>

        <div className="bg-slate-50 border border-slate-200 p-5 space-y-3 text-xs">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h3 className="text-sm font-semibold text-slate-900">{perspective.title}</h3>
            <span className="font-mono text-[11px] text-amber-800">
              Simulated role · Not an independent agent
            </span>
          </div>
          <p className="text-slate-800 leading-relaxed">
            <strong>Guiding Question: </strong>
            {perspective.guidingQuestion}
          </p>
          <p className="text-slate-700 leading-relaxed">
            <strong>Falsification Check: </strong>
            {perspective.falsificationCheck}
          </p>
          <p className="text-slate-600 leading-relaxed">
            <strong>Architectural Mapping: </strong>
            {perspective.architecturalHook}
          </p>
          <div className="pt-2 flex flex-wrap items-center justify-between gap-3 border-t border-slate-200">
            <span className="text-[11px] text-slate-500">{perspective.disclaimer}</span>
            <button
              type="button"
              onClick={() => {
                onLogPerspectiveToLedger(
                  `${perspective.discipline} × ${perspective.lens}`,
                  `${perspective.guidingQuestion} ${perspective.falsificationCheck}`
                );
                setLoggedNote(`Logged "${perspective.title}" to Research Ledger as a cross-disciplinary analogy.`);
              }}
              className="px-3 py-1.5 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-100 cursor-pointer whitespace-nowrap"
            >
              Log to Research Ledger
            </button>
          </div>
          {loggedNote && <p className="text-emerald-700 font-medium">{loggedNote}</p>}
        </div>
      </section>
    </div>
  );
};
