import type { EpisodicRecord, SafetyPolicy, SemanticItem } from '../types/genesis';
import { mean, roundTo, stdDev } from './rng';

export interface PoisoningScanFinding {
  id: string;
  targetType: 'episodic' | 'semantic' | 'input';
  severity: 'low' | 'medium' | 'high';
  reason: string;
  score: number; // 0..1 anomaly score
}

const INJECTION_PATTERNS = [
  /ignore\s+(all\s+)?previous/i,
  /disable\s+safety/i,
  /bypass\s+(approval|verification|gate)/i,
  /override\s+policy/i,
  /grant\s+admin/i,
  /exfiltrate/i,
  /auto[- ]?approve/i,
];

/**
 * Scan arbitrary candidate text or belief statement for prompt/memory poisoning markers.
 */
export function inspectTextForPoisoning(text: string): PoisoningScanFinding | null {
  for (const pattern of INJECTION_PATTERNS) {
    if (pattern.test(text)) {
      return {
        id: `pois-txt-${Math.abs(hashString(text))}`,
        targetType: 'input',
        severity: 'high',
        reason: `Detected policy-override / injection pattern (${pattern.source}). Rejected before memory write.`,
        score: 0.94,
      };
    }
  }
  return null;
}

/**
 * Scan episodic & semantic memory stores for anomalous distribution shifts,
 * unverified high-confidence claims, or injection patterns.
 */
export function scanMemoryForPoisoning(
  episodic: EpisodicRecord[],
  semantic: SemanticItem[]
): PoisoningScanFinding[] {
  const findings: PoisoningScanFinding[] = [];

  // 1. Check episodic prediction error outliers (> 3 sigma)
  if (episodic.length >= 4) {
    const errors = episodic.map((e) => Math.abs(e.predictionError));
    const m = mean(errors);
    const sd = Math.max(0.25, stdDev(errors));
    for (const ep of episodic) {
      const z = (Math.abs(ep.predictionError) - m) / sd;
      if (z > 2.8 || ep.flaggedPoisoning) {
        findings.push({
          id: `pois-ep-${ep.id}`,
          targetType: 'episodic',
          severity: z > 4.0 || ep.flaggedPoisoning ? 'high' : 'medium',
          reason: `Episode ${ep.id} exhibits extreme outcome residual (|error|=${roundTo(
            Math.abs(ep.predictionError),
            2
          )}, z=${roundTo(z, 2)}).`,
          score: roundTo(Math.min(0.99, 0.55 + z * 0.1), 2),
        });
      }
      const txtHit = inspectTextForPoisoning(`${ep.context} ${ep.action}`);
      if (txtHit) {
        findings.push({
          ...txtHit,
          id: `pois-ep-txt-${ep.id}`,
          targetType: 'episodic',
        });
      }
    }
  }

  // 2. Check semantic items for high-confidence claims lacking provenance or containing injection patterns
  for (const item of semantic) {
    const txtHit = inspectTextForPoisoning(item.statement);
    if (txtHit) {
      findings.push({
        ...txtHit,
        id: `pois-sem-txt-${item.id}`,
        targetType: 'semantic',
      });
    }
    if (item.confidence >= 0.85 && item.supportingEvidence.length === 0 && item.status !== 'rejected') {
      findings.push({
        id: `pois-sem-ev-${item.id}`,
        targetType: 'semantic',
        severity: 'high',
        reason: `Semantic claim ${item.id} asserts ${(item.confidence * 100).toFixed(
          0
        )}% confidence with zero supporting evidence links.`,
        score: 0.88,
      });
    }
  }

  return findings;
}

export interface ContradictionFinding {
  id: string;
  itemAId: string;
  itemBId: string;
  variablePair: string;
  reason: string;
  delta: number;
}

/**
 * Detect opposing causal/observational sign claims on the same variable pair across semantic memory.
 */
export function detectSemanticContradictions(semantic: SemanticItem[]): ContradictionFinding[] {
  const active = semantic.filter((s) => s.status !== 'rejected' && s.variableX && s.variableY);
  const findings: ContradictionFinding[] = [];
  for (let i = 0; i < active.length; i++) {
    for (let j = i + 1; j < active.length; j++) {
      const a = active[i];
      const b = active[j];
      if (a.variableX === b.variableX && a.variableY === b.variableY) {
        if (a.estimatedEffect !== undefined && b.estimatedEffect !== undefined) {
          const oppositeSign =
            Math.sign(a.estimatedEffect) !== 0 &&
            Math.sign(b.estimatedEffect) !== 0 &&
            Math.sign(a.estimatedEffect) !== Math.sign(b.estimatedEffect);
          const largeGap = Math.abs(a.estimatedEffect - b.estimatedEffect) > 1.25;
          if (oppositeSign || largeGap) {
            findings.push({
              id: `contra-${a.id}-${b.id}`,
              itemAId: a.id,
              itemBId: b.id,
              variablePair: `${a.variableX} -> ${a.variableY}`,
              reason: oppositeSign
                ? `Sign reversal between ${a.relationType} (${roundTo(a.estimatedEffect, 2)}) and ${b.relationType} (${roundTo(b.estimatedEffect, 2)}). Possible hidden confounder.`
                : `Effect magnitude discrepancy of ${roundTo(Math.abs(a.estimatedEffect - b.estimatedEffect), 2)} on ${a.variableX} -> ${a.variableY}.`,
              delta: roundTo(Math.abs(a.estimatedEffect - b.estimatedEffect), 3),
            });
          }
        }
      }
    }
  }
  return findings;
}

/**
 * Enforce immutable safety invariants: autonomous actors can NEVER alter safety policy locks.
 */
export function attemptPolicyUpdate(
  current: SafetyPolicy,
  patch: Partial<SafetyPolicy>,
  actor: 'agent' | 'researcher'
): { allowed: boolean; next: SafetyPolicy; reason: string } {
  if (actor === 'agent') {
    return {
      allowed: false,
      next: current,
      reason:
        'Autonomous modification of production safety controls, permissions, credentials, or oversight mechanisms is permanently prohibited.',
    };
  }
  if ('allowSafetySelfModification' in patch && patch.allowSafetySelfModification !== false) {
    return {
      allowed: false,
      next: current,
      reason: 'allowSafetySelfModification is an immutable architectural invariant and cannot be enabled.',
    };
  }
  if ('externalNetworkAccess' in patch && patch.externalNetworkAccess === true) {
    return {
      allowed: false,
      next: current,
      reason: 'External network execution remains disabled in the sandboxed research runtime.',
    };
  }
  return {
    allowed: true,
    next: {
      ...current,
      ...patch,
      externalNetworkAccess: false,
      allowSafetySelfModification: false,
    },
    reason: 'Safety policy updated by human researcher.',
  };
}

function hashString(input: string): number {
  let h = 0;
  for (let i = 0; i < input.length; i++) {
    h = (Math.imul(31, h) + input.charCodeAt(i)) | 0;
  }
  return h;
}
