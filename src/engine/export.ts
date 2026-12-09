import type { ExperimentSpec, GenesisState, LedgerEntry } from '../types/genesis';

export function downloadTextFile(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function csvEscape(value: string | number | boolean | null | undefined): string {
  const str = String(value ?? '');
  if (/[",\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

export function ledgerToCsv(entries: LedgerEntry[]): string {
  const headers = ['id', 'timestamp', 'category', 'title', 'summary', 'provenance', 'confidence', 'linkedExperimentId', 'linkedRunId'];
  const rows = entries.map((e) =>
    [
      e.id,
      e.timestamp,
      e.category,
      e.title,
      e.summary,
      e.provenance,
      e.confidence ?? '',
      e.linkedExperimentId ?? '',
      e.linkedRunId ?? '',
    ]
      .map(csvEscape)
      .join(',')
  );
  return [headers.join(','), ...rows].join('\n');
}

export function ledgerToMarkdown(entries: LedgerEntry[]): string {
  const lines = [
    '# PROJECT GENESIS v2.0 — Research Ledger Export',
    '',
    `Exported: ${new Date().toISOString()}`,
    `Total immutable entries: ${entries.length}`,
    '',
    '> Note: Negative results and unresolved disagreements are permanently preserved. An operational research platform is not automatically an AGI system.',
    '',
  ];
  for (const e of entries) {
    lines.push(`## ${e.id} — ${e.title}`);
    lines.push(`- **Category**: \`${e.category}\``);
    lines.push(`- **Timestamp**: ${e.timestamp}`);
    lines.push(`- **Provenance**: ${e.provenance}`);
    if (e.confidence !== null) {
      lines.push(`- **Confidence**: ${(e.confidence * 100).toFixed(0)}%`);
    }
    lines.push('');
    lines.push(e.summary);
    lines.push('');
  }
  return lines.join('\n');
}

export function experimentToMarkdown(spec: ExperimentSpec): string {
  const lines = [
    `# ${spec.code} — ${spec.title}`,
    '',
    `- **Status**: ${spec.status}`,
    `- **Research Question**: ${spec.researchQuestion}`,
    `- **Hypothesis**: ${spec.hypothesis}`,
    `- **Falsification Criteria**: ${spec.falsificationCriteria}`,
    `- **Environment**: ${spec.datasetOrEnvironment}`,
    '',
  ];
  if (spec.runs.length === 0) {
    lines.push('_No completed runs recorded yet._');
  } else {
    for (const run of spec.runs) {
      lines.push(`## Run ${run.runId} (v${run.version} · ${run.executedAt})`);
      lines.push(`Seeds: \`[${run.seeds.join(', ')}]\` | Trials/seed: ${run.trialsPerSeed} | Bonferroni α: ${run.bonferroniAlpha}`);
      lines.push('');
      lines.push(`**Conclusion**: ${run.conclusion}`);
      lines.push('');
      lines.push(`| Condition | ${run.primaryMetricLabel} (95% CI) | Cohen's d |`);
      lines.push('| --- | --- | --- |');
      for (const c of run.conditions) {
        const m = c.metrics[run.primaryMetricKey];
        lines.push(`| ${c.label} | ${m.mean} ${m.unit} [${m.ci95Low}, ${m.ci95High}] | ${c.effectSizeVsBaseline ?? 0} |`);
      }
      lines.push('');
    }
  }
  return lines.join('\n');
}

export function experimentToRawJson(spec: ExperimentSpec): string {
  const bundle = {
    schemaVersion: 'genesis-raw-experiment-export-v1',
    exportedAt: new Date().toISOString(),
    isSimulatedSandbox: true,
    note: 'Complete raw experiment preregistration, configuration, per-seed traces, resource breakdowns, pairwise contrasts, and tamper-evident FNV-1a integrity hashes.',
    experiment: {
      id: spec.id,
      code: spec.code,
      title: spec.title,
      phase: spec.phase,
      status: spec.status,
      frozen: Boolean(spec.frozen),
      isReplicationOf: spec.isReplicationOf ?? null,
      researchQuestion: spec.researchQuestion,
      hypothesis: spec.hypothesis,
      alternativeExplanations: spec.alternativeExplanations,
      independentVariables: spec.independentVariables,
      dependentVariables: spec.dependentVariables,
      controlledVariables: spec.controlledVariables,
      baselines: spec.baselines,
      conditions: spec.conditions,
      datasetOrEnvironment: spec.datasetOrEnvironment,
      evaluationMetrics: spec.evaluationMetrics,
      defaultSeeds: spec.defaultSeeds,
      defaultTrialsPerSeed: spec.defaultTrialsPerSeed,
      computeBudget: spec.computeBudget,
      expectedResults: spec.expectedResults,
      falsificationCriteria: spec.falsificationCriteria,
      linkedDisagreementIds: spec.linkedDisagreementIds,
    },
    runs: spec.runs,
  };
  return JSON.stringify(bundle, null, 2);
}

export function episodicToCsv(state: GenesisState): string {
  const headers = ['id', 'timestamp', 'cycleNumber', 'environmentId', 'action', 'actionValue', 'expectedOutcome', 'actualOutcome', 'predictionError', 'confidence', 'provenance'];
  const rows = state.episodicMemory.map((ep) =>
    [
      ep.id,
      ep.timestamp,
      ep.cycleNumber,
      ep.environmentId,
      ep.action,
      ep.actionValue,
      ep.expectedOutcome,
      ep.actualOutcome,
      ep.predictionError,
      ep.confidence,
      ep.provenance,
    ]
      .map(csvEscape)
      .join(',')
  );
  return [headers.join(','), ...rows].join('\n');
}
