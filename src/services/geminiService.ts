/**
 * Client service for calling the server-side Gemini API endpoint.
 *
 * NEVER exposes the API key to client-side code; all generation is routed
 * through the server-side /api/gemini/* endpoints using the official @google/genai SDK.
 */

export interface GeminiGenerateRequest {
  prompt: string;
  systemInstruction?: string;
  model?: string;
  temperature?: number;
}

export interface GeminiGenerateResponse {
  text: string;
  promptTokenCount: number;
  candidatesTokenCount: number;
  totalTokenCount: number;
  durationMs: number;
  model: string;
}

export interface GeminiHealthResponse {
  status: string;
  hasKey: boolean;
  defaultModel: string;
  timestamp: string;
}

export async function checkGeminiHealth(): Promise<GeminiHealthResponse> {
  try {
    const res = await fetch('/api/gemini/health', {
      method: 'GET',
      headers: {
        Accept: 'application/json',
      },
    });
    if (!res.ok) {
      throw new Error(`Server returned HTTP ${res.status}`);
    }
    return (await res.json()) as GeminiHealthResponse;
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : String(err);
    return {
      status: 'error',
      hasKey: false,
      defaultModel: 'gemini-3.5-flash-lite',
      timestamp: new Date().toISOString(),
    };
  }
}

export async function generateWithGemini(
  req: GeminiGenerateRequest
): Promise<GeminiGenerateResponse> {
  const res = await fetch('/api/gemini/generate', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify(req),
  });

  if (!res.ok) {
    let errorDetail = `HTTP ${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body.error) {
        errorDetail = body.error;
      }
    } catch {
      // Ignore JSON parse failure
    }
    throw new Error(errorDetail);
  }

  const data = (await res.json()) as GeminiGenerateResponse;
  return data;
}
