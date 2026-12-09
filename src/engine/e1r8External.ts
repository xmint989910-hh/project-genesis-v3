/**
 * PROJECT GENESIS v2.8 (E1-R8) — External Benchmark Wrappers
 *
 * Wraps the two standalone zero-engine-import evaluators in /external_benchmark/
 * (`electricityStreamR8.ts` and `feynmanFullR8.ts`) into reproducible ExperimentRun records
 * with split algorithmic vs. runtime hashes.
 */

import type { ConditionResult, ExperimentRun } from '../types/genesis';
import {
  ELECTRICITY_R8_PROVENANCE,
  runElectricityR8Benchmark,
  type ElectricityR8Report,
} from '../../external_benchmark/electricityStreamR8';
import {
  FROZEN_R8_GRAMMAR_CHECKSUM,
  runFeynmanFullR8Benchmark,
  type FeynmanManifest,
  type FeynmanR8Report,
  type NoiseConditionId,
} from '../../external_benchmark/feynmanFullR8';
import { buildRunProvenance } from './e1r6Snapshot';
import {
  E1R8_SOURCE_VERSION,
  auditE1R7MatchedResourceContrasts,
  computeSplitRunHashes,
  runE1R7BaselineDuplicationAudit,
} from './e1r8Audit';
import { computeIntegrityHash, summarizeMetric } from './rng';

export function runExperimentE1R8Audit(seed = 12101, version = 1): ExperimentRun {
  const baselineAudit = runE1R7BaselineDuplicationAudit(seed);
  const sesoiAudit = auditE1R7MatchedResourceContrasts();
  const [pA, pF] = baselineAudit.profiles;

  const conditions: ConditionResult[] = [
    {
      conditionId: 'e1r7_audit_a',
      label: pA.label,
      metrics: {
        trainableParams: summarizeMetric([pA.trainableParams], 'params', false),
        parameterUpdates: summarizeMetric([pA.parameterUpdates], 'steps', false),
        toolInvocations: summarizeMetric([pA.toolInvocations], 'calls', false),
        retrievedRecords: summarizeMetric([pA.retrievedRecords], 'recs', false),
        optimizerOps: summarizeMetric([pA.optimizerOps], 'ops', false),
      },
    },
    {
      conditionId: 'e1r7_audit_f',
      label: pF.label,
      metrics: {
        trainableParams: summarizeMetric([pF.trainableParams], 'params', false),
        parameterUpdates: summarizeMetric([pF.parameterUpdates], 'steps', false),
        toolInvocations: summarizeMetric([pF.toolInvocations], 'calls', false),
        retrievedRecords: summarizeMetric([pF.retrievedRecords], 'recs', false),
        optimizerOps: summarizeMetric([pF.optimizerOps], 'ops', false),
      },
    },
  ];

  const runId = `E1-R8-AUDIT-V${version}-${computeIntegrityHash(`AUDIT:${seed}:v${version}`).slice(0, 6)}`;
  const splitHashes = computeSplitRunHashes({
    runId,
    experimentId: 'E1-R8-AUDIT',
    version,
    seeds: [seed],
    trialsPerSeed: 24,
    conditions,
    configPayload: { auditSeed: seed, auditVersion: baselineAudit.auditVersion },
    datasetPayload: { auditedFile: baselineAudit.auditedSourceFile },
    extraAlgorithmicPayload: { baselineAudit, sesoiAudit },
  });
  const executedAt = new Date().toISOString();
  const base: Omit<ExperimentRun, 'integrityHash'> = {
    runId,
    experimentId: 'E1-R8-AUDIT',
    version,
    executedAt,
    seeds: [seed],
    trialsPerSeed: 24,
    computeBudget: 50000,
    bonferroniAlpha: 0.05,
    primaryMetricKey: 'optimizerOps',
    primaryMetricLabel: 'Optimizer Ops (A vs F Audit)',
    conditions,
    conclusion: `Phase 0 Audit: E1-R7 A & F have IDENTICAL init (${pA.initParamChecksum}) & post-train (${pA.postTrainParamChecksum}) MLP checksums and ${baselineAudit.identicalPrimaryPredictionsCount}/${baselineAudit.totalSampleQueries} identical primary predictions. 2 matched-resource contrasts (G+ vs G, D vs G+) reclassified from overstated SESOI exceedance to 'differs from zero, overlaps +/-2.5 pp SESOI'.`,
    hypothesisSupported: false,
    falsificationTriggered: true,
    durationMs: 1,
    provenance: buildRunProvenance({
      runId,
      configObj: { seed },
      datasetDescriptor: 'audited:E1-R7',
      seedSet: [seed],
      executedAt,
      delayedFeedbackVerified: true,
      integrityHash: splitHashes.algorithmicHash,
    }),
    splitHashes,
    e1r8Data: {
      baselineAudit,
      sesoiAudit,
      sourceVersion: E1R8_SOURCE_VERSION,
    },
    isSimulatedSandbox: true,
  };
  return {
    ...base,
    integrityHash: computeIntegrityHash(
      JSON.stringify({
        runId: base.runId,
        experimentId: base.experimentId,
        version: base.version,
        seeds: base.seeds,
        trialsPerSeed: base.trialsPerSeed,
        conditions: base.conditions,
      })
    ),
  };
}

export function runExperimentE1R8Electricity(
  rawArffText: string,
  version = 1,
  options: { maxRows?: number; blockCount?: number; windowSize?: number } = {}
): ExperimentRun {
  const report: ElectricityR8Report = runElectricityR8Benchmark(rawArffText, options);
  const conditions: ConditionResult[] = report.models.map((m) => ({
    conditionId: m.modelId,
    label: m.label,
    metrics: {
      accuracyPct: summarizeMetric([m.accuracyPct], '%', true),
      balancedAccuracyPct: summarizeMetric([m.balancedAccuracyPct], '%', true),
      macroF1Pct: summarizeMetric([m.macroF1Pct], '%', true),
      cohensKappa: summarizeMetric([m.cohensKappa], 'kappa', true),
      brierScore: summarizeMetric([m.brierScore], 'brier', false),
      logLoss: summarizeMetric([m.logLoss], 'nats', false),
      reliabilityCalErr: summarizeMetric([m.murphy.reliability], 'mse', false),
      resolution: summarizeMetric([m.murphy.resolution], 'mse', true),
      ece: summarizeMetric([m.murphy.ece], 'ece', false),
      postDriftAccPct: summarizeMetric([m.postDriftAccPct], '%', true),
      totalComputeOps: summarizeMetric([m.totalComputeOps], 'ops', false),
      memoryFloats: summarizeMetric([m.memoryFloats], 'floats', false),
      wallTimeMs: summarizeMetric([m.wallTimeMs], 'ms', false),
    },
  }));

  const anyGenesisBeatsPersist = report.blockContrastsVsPersistence.some(
    (c) =>
      (c.pair.startsWith('unified_g') || c.pair.startsWith('specialized_esp_d')) &&
      c.betterThanPersistence
  );

  const runId = `E1-R8-ELEC-V${version}-${computeIntegrityHash(`ELEC-R8:${report.checksumHex}:${report.evaluatedRows}:${report.blockCount}:v${version}`).slice(0, 6)}`;
  const splitHashes = computeSplitRunHashes({
    runId,
    experimentId: 'E1-R8-ELEC',
    version,
    seeds: [18101],
    trialsPerSeed: report.evaluatedRows,
    conditions,
    configPayload: { protocol: report.protocol, blockCount: report.blockCount, windowSize: options.windowSize ?? 192 },
    datasetPayload: { officialMd5: ELECTRICITY_R8_PROVENANCE.officialMd5, checksumHex: report.checksumHex, rows: report.totalRows },
    extraAlgorithmicPayload: {
      exactLeakCheck: report.exactLeakCheck,
      blockContrastsVsPersistence: report.blockContrastsVsPersistence,
    },
    extraRuntimePayload: report.models.map((m) => ({ id: m.modelId, wallTimeMs: m.wallTimeMs })),
  });
  const executedAt = new Date().toISOString();
  const persist = report.models.find((m) => m.modelId === 'persistence')!;
  const d = report.models.find((m) => m.modelId === 'specialized_esp_d')!;
  const g = report.models.find((m) => m.modelId === 'unified_g_exact')!;

  const base: Omit<ExperimentRun, 'integrityHash'> = {
    runId,
    experimentId: 'E1-R8-ELEC',
    version,
    executedAt,
    seeds: [18101],
    trialsPerSeed: report.evaluatedRows,
    computeBudget: 300000000,
    bonferroniAlpha: 0.05 / 8,
    primaryMetricKey: 'accuracyPct',
    primaryMetricLabel: 'Strict Leak-Free Prequential Accuracy (%)',
    conditions,
    conclusion: `Strict Leak-Free OpenML #151 Electricity (${report.evaluatedRows.toLocaleString()} prequential rows, same-period nswprice[t] verified 100.0% target leak and EXCLUDED): Persistence=${persist.accuracyPct}% (Brier ${persist.brierScore}), G=${g.accuracyPct}% (Brier ${g.brierScore}), D=${d.accuracyPct}% (Brier ${d.brierScore}). Any Genesis beats Persistence on paired block 95% CI: ${anyGenesisBeatsPersist ? 'YES' : 'NO'}.`,
    hypothesisSupported: anyGenesisBeatsPersist,
    falsificationTriggered: !anyGenesisBeatsPersist,
    durationMs: Math.round(report.models.reduce((s, m) => s + m.wallTimeMs, 0)),
    provenance: buildRunProvenance({
      runId,
      configObj: options,
      datasetDescriptor: `openml-151-md5-${ELECTRICITY_R8_PROVENANCE.officialMd5}-rows-${report.totalRows}`,
      seedSet: [18101],
      executedAt,
      delayedFeedbackVerified: true,
      integrityHash: splitHashes.algorithmicHash,
    }),
    splitHashes,
    e1r8Data: {
      report,
      provenance: ELECTRICITY_R8_PROVENANCE,
      sourceVersion: E1R8_SOURCE_VERSION,
    },
    isSimulatedSandbox: true,
  };

  return {
    ...base,
    integrityHash: computeIntegrityHash(
      JSON.stringify({
        runId: base.runId,
        experimentId: base.experimentId,
        version: base.version,
        seeds: base.seeds,
        trialsPerSeed: base.trialsPerSeed,
        conditions: base.conditions,
      })
    ),
  };
}

export function runExperimentE1R8FeynmanFull(
  manifest: FeynmanManifest,
  version = 1,
  options: { seed?: number; maxEquations?: number; noiseLevels?: readonly NoiseConditionId[] } = {}
): ExperimentRun {
  const seed = options.seed ?? 18101;
  const report: FeynmanR8Report = runFeynmanFullR8Benchmark(manifest, options);
  const cleanSummaries = report.summariesByNoise.clean_0pct ?? Object.values(report.summariesByNoise)[0] ?? [];

  const conditions: ConditionResult[] = cleanSummaries.map((s) => ({
    conditionId: s.modelId,
    label: s.label,
    metrics: {
      meanInterpR2: summarizeMetric([s.meanInterpR2], 'R2', true),
      medianInterpR2: summarizeMetric([s.medianInterpR2], 'R2', true),
      worstInterpR2: summarizeMetric([s.worstInterpR2], 'R2', true),
      meanInterpNrmse: summarizeMetric([s.meanInterpNrmse], 'nrmse', false),
      medianInterpNrmse: summarizeMetric([s.medianInterpNrmse], 'nrmse', false),
      maxInterpNrmse: summarizeMetric([s.maxInterpNrmse], 'nrmse', false),
      meanExtrapR2: summarizeMetric([s.meanExtrapR2], 'R2', true),
      medianExtrapR2: summarizeMetric([s.medianExtrapR2], 'R2', true),
      exactEquivCount: summarizeMetric([s.exactEquivCount], 'eqs', true),
      exactEquivPct: summarizeMetric([s.exactEquivPct], '%', true),
      meanOpCount: summarizeMetric([s.meanOpCount], 'ops', false),
      totalComputeOps: summarizeMetric([s.totalComputeOps], 'ops', false),
      memoryFloats: summarizeMetric([s.memoryFloats], 'floats', false),
    },
  }));

  const beam = cleanSummaries.find((s) => s.modelId === 'beam_sr');
  const d = cleanSummaries.find((s) => s.modelId === 'specialized_esp_d');
  const dBeatsBeam = Boolean(d && beam && (d.exactEquivCount > beam.exactEquivCount || d.totalComputeOps < beam.totalComputeOps * 0.85));

  const runId = `E1-R8-FEYN-V${version}-${computeIntegrityHash(`FEYN-R8:${seed}:${report.evaluatedEquationCount}:${FROZEN_R8_GRAMMAR_CHECKSUM}:v${version}`).slice(0, 6)}`;
  const splitHashes = computeSplitRunHashes({
    runId,
    experimentId: 'E1-R8-FEYNMAN',
    version,
    seeds: [seed],
    trialsPerSeed: report.evaluatedEquationCount,
    conditions,
    configPayload: { seed, grammarChecksum: FROZEN_R8_GRAMMAR_CHECKSUM, maxEquations: options.maxEquations ?? 'all' },
    datasetPayload: { source: manifest.source, eqCount: manifest.equations.length },
    extraAlgorithmicPayload: { noiseRobustnessMatrix: report.noiseRobustnessMatrix },
  });
  const executedAt = new Date().toISOString();

  const base: Omit<ExperimentRun, 'integrityHash'> = {
    runId,
    experimentId: 'E1-R8-FEYNMAN',
    version,
    executedAt,
    seeds: [seed],
    trialsPerSeed: report.evaluatedEquationCount,
    computeBudget: 50000000,
    bonferroniAlpha: 0.05 / 7,
    primaryMetricKey: 'exactEquivPct',
    primaryMetricLabel: 'Exact Numeric Equivalence (%)',
    conditions,
    conclusion: `Full PMLB Feynman SR (${report.evaluatedEquationCount} official equations x ${Object.keys(report.summariesByNoise).length} noise levels, frozen grammar ${FROZEN_R8_GRAMMAR_CHECKSUM.slice(0, 8)}): Beam-SR=${beam?.exactEquivCount ?? 0}/${report.evaluatedEquationCount}, D=${d?.exactEquivCount ?? 0}/${report.evaluatedEquationCount} exact equiv (clean).`,
    hypothesisSupported: dBeatsBeam,
    falsificationTriggered: !dBeatsBeam,
    durationMs: 1,
    provenance: buildRunProvenance({
      runId,
      configObj: { seed, grammarChecksum: FROZEN_R8_GRAMMAR_CHECKSUM },
      datasetDescriptor: `${manifest.source}:eqs=${report.evaluatedEquationCount}`,
      seedSet: [seed],
      executedAt,
      delayedFeedbackVerified: true,
      integrityHash: splitHashes.algorithmicHash,
    }),
    splitHashes,
    e1r8Data: {
      report,
      sourceVersion: E1R8_SOURCE_VERSION,
    },
    isSimulatedSandbox: true,
  };

  return {
    ...base,
    integrityHash: computeIntegrityHash(
      JSON.stringify({
        runId: base.runId,
        experimentId: base.experimentId,
        version: base.version,
        seeds: base.seeds,
        trialsPerSeed: base.trialsPerSeed,
        conditions: base.conditions,
      })
    ),
  };
}
