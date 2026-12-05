/** Типы decision-cascade SDK. Реализация — `index.js`, без сборки и зависимостей. */

export type StatePayload = string | Record<string, unknown>;

export interface NoulQuestion {
  type: "noul";
  instructions: string;
  criteria?: [string, string] | null;
}

export interface ChoiceQuestion {
  type: "choice";
  instructions: string;
  options: string[];
  criteria?: Record<string, string> | null;
}

export interface ScoreQuestion {
  type: "score";
  instructions: string;
  levels: string[];
  criteria?: string[] | null;
}

export type QuestionPayload = NoulQuestion | ChoiceQuestion | ScoreQuestion;

export interface NoulDecision {
  type: "noul";
  noul: number;
  confidence: number;
}

export interface ChoiceDecision {
  type: "choice";
  choice: string;
  probabilities: Record<string, number>;
  confidence: number;
}

export interface ScoreDecision {
  type: "score";
  score: number;
  probabilities: Record<string, number>;
  confidence: number;
  legend: string[];
}

export type Decision = NoulDecision | ChoiceDecision | ScoreDecision;

export interface DecisionResponse {
  schema_version: string;
  decision_id?: string;
  decisions: Record<string, Decision>;
  explanations?: Record<string, unknown>;
}

export interface MediaKwargs {
  max_frames?: number;
  media_weight?: number;
}

export interface FeedbackExample {
  question: string;
  decision: Decision;
  correct: boolean;
}

export interface FeedbackQuestion {
  question: string;
  accepted: number;
  examples: number;
  reference: number;
  retrained: boolean;
}

export interface FeedbackResponse {
  accepted: number;
  questions: FeedbackQuestion[];
}

export interface DecisionClientOptions {
  baseUrl?: string;
  timeoutMs?: number;
  fetchImpl?: typeof fetch;
}

export declare class DecisionClientError extends Error {
  status?: number;
  body?: unknown;
  constructor(
    message: string,
    options?: { status?: number; body?: unknown; cause?: unknown },
  );
}

export declare class DecisionClient {
  readonly baseUrl: string;
  readonly timeoutMs: number;
  constructor(options?: DecisionClientOptions);
  decisions(
    state: StatePayload,
    questions: Record<string, QuestionPayload>,
    options?: {
      explain?: boolean;
      images?: string[];
      videos?: string[];
      mediaKwargs?: MediaKwargs;
    },
  ): Promise<DecisionResponse>;
  feedback(examples: FeedbackExample[]): Promise<FeedbackResponse>;
  close(): void;
}

export declare function canonicalState(state: StatePayload): string;
export declare function validateResponse(payload: unknown): DecisionResponse;

export default DecisionClient;
