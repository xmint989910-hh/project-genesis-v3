import { createInitialGenesisState } from '../data/initialState';
import type { GenesisState } from '../types/genesis';

const STORAGE_KEY = 'project_genesis_v2_state';

export interface StorageAdapter {
  load(): GenesisState;
  save(state: GenesisState): void;
  clear(): void;
}

export const localStorageAdapter: StorageAdapter = {
  load(): GenesisState {
    if (typeof window === 'undefined') {
      return createInitialGenesisState();
    }
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return createInitialGenesisState();
      const parsed = JSON.parse(raw) as Partial<GenesisState>;
      if (!parsed || parsed.schemaVersion !== 2) {
        return createInitialGenesisState();
      }
      const base = createInitialGenesisState();
      let mergedExperiments = parsed.experiments ?? base.experiments;
      if (Array.isArray(parsed.experiments)) {
        mergedExperiments = parsed.experiments.map((exp) =>
          exp.id === 'E1' || exp.id === 'E1-R5' || exp.id === 'E1-R5-ABL' || exp.id === 'E1-R5-SCALE'
            ? { ...exp, frozen: true }
            : exp
        );
        const hasE1Rep = mergedExperiments.some((exp) => exp.id === 'E1-REP');
        const baseE1Rep = base.experiments.find((exp) => exp.id === 'E1-REP');
        if (!hasE1Rep && baseE1Rep) {
          const e1Idx = mergedExperiments.findIndex((exp) => exp.id === 'E1');
          const insertAt = e1Idx >= 0 ? e1Idx + 1 : 0;
          mergedExperiments = [
            ...mergedExperiments.slice(0, insertAt),
            baseE1Rep,
            ...mergedExperiments.slice(insertAt),
          ];
        }
        const hasE1R2 = mergedExperiments.some((exp) => exp.id === 'E1-R2');
        const baseE1R2 = base.experiments.find((exp) => exp.id === 'E1-R2');
        if (!hasE1R2 && baseE1R2) {
          const repIdx = mergedExperiments.findIndex((exp) => exp.id === 'E1-REP');
          const e1Idx = mergedExperiments.findIndex((exp) => exp.id === 'E1');
          const insertAt = repIdx >= 0 ? repIdx + 1 : e1Idx >= 0 ? e1Idx + 1 : 0;
          mergedExperiments = [
            ...mergedExperiments.slice(0, insertAt),
            baseE1R2,
            ...mergedExperiments.slice(insertAt),
          ];
        }
        for (const [targetId, afterId] of [
          ['E1-R3', 'E1-R2'],
          ['E1-R3-ROUTE', 'E1-R3'],
          ['E1-R4', 'E1-R3-ROUTE'],
          ['E1-R4-ABL', 'E1-R4'],
          ['E1-R5', 'E1-R4-ABL'],
          ['E1-R5-ABL', 'E1-R5'],
          ['E1-R5-SCALE', 'E1-R5-ABL'],
          ['E1-R6', 'E1-R5-SCALE'],
          ['E1-R6-SCALE', 'E1-R6'],
          ['E1-R6-DECOUPLE', 'E1-R6-SCALE'],
          ['E1-R6-CAL', 'E1-R6-DECOUPLE'],
          ['E1-R6-SAFETY', 'E1-R6-CAL'],
          ['E1-R6-REPLAY', 'E1-R6-SAFETY'],
          ['E1-R6-EXT', 'E1-R6-REPLAY'],
          ['E1-R7', 'E1-R6-EXT'],
          ['E1-R7-SCALE', 'E1-R7'],
          ['E1-R7-REPLAY', 'E1-R7-SCALE'],
          ['E1-R7-SAFETY', 'E1-R7-REPLAY'],
          ['E1-R7-FEYNMAN', 'E1-R7-SAFETY'],
          ['E1-R7-ELEC', 'E1-R7-FEYNMAN'],
          ['E1-R8-AUDIT', 'E1-R7-ELEC'],
          ['E1-R8', 'E1-R8-AUDIT'],
          ['E1-R8-HYBRID', 'E1-R8'],
          ['E1-R8-ELEC', 'E1-R8-HYBRID'],
          ['E1-R8-FEYNMAN', 'E1-R8-ELEC'],
          ['E1-R8-INDUCT', 'E1-R8-FEYNMAN'],
          ['E1-R9-AUDIT', 'E1-R8-INDUCT'],
          ['E1-R9-INDUCT', 'E1-R9-AUDIT'],
          ['E1-R9-FEYNMAN', 'E1-R9-INDUCT'],
          ['E1-R9-SCALE', 'E1-R9-FEYNMAN'],
          ['E1-R9-ELEC', 'E1-R9-SCALE'],
          ['E1-R9-POWER', 'E1-R9-ELEC'],
          ['E1-R10-BASE', 'E1-R9-POWER'],
          ['E1-R10-COMP', 'E1-R10-BASE'],
          ['E1-R10-ROBUST', 'E1-R10-COMP'],
          ['E1-R10-VEC', 'E1-R10-ROBUST'],
        ] as const) {
          if (!mergedExperiments.some((exp) => exp.id === targetId)) {
            const spec = base.experiments.find((exp) => exp.id === targetId);
            if (spec) {
              const prevIdx = mergedExperiments.findIndex((exp) => exp.id === afterId);
              const insertAt = prevIdx >= 0 ? prevIdx + 1 : 0;
              mergedExperiments = [
                ...mergedExperiments.slice(0, insertAt),
                spec,
                ...mergedExperiments.slice(insertAt),
              ];
            }
          }
        }
      }
      return {
        ...base,
        ...parsed,
        experiments: mergedExperiments,
        safetyPolicy: {
          ...base.safetyPolicy,
          ...(parsed.safetyPolicy ?? {}),
          externalNetworkAccess: false,
          allowSafetySelfModification: false,
        },
      };
    } catch {
      return createInitialGenesisState();
    }
  },
  save(state: GenesisState): void {
    if (typeof window === 'undefined') return;
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch {
      // Ignore quota exceeded gracefully without crashing UI
    }
  },
  clear(): void {
    if (typeof window === 'undefined') return;
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch {
      // Ignore
    }
  },
};
