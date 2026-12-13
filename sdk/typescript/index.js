// @ts-self-types="./index.d.ts"
/**
 * decision-cascade SDK: типизированные решения по HTTP.
 *
 * Клиент не генерирует текст и не разбирает `state`: это непрозрачная строка.
 * Объект сериализуется канонически (отсортированные ключи, компактно), чтобы
 * одинаковые данные давали одинаковый промпт. Ответ проверяется по контракту
 * `schema_version` и распределений; ошибки сервера летят как
 * `DecisionClientError` с `status` и телом.
 */
const DEFAULT_BASE_URL = "http://localhost:8000";
const DEFAULT_TIMEOUT_MS = 60_000;
const SCHEMA_MAJOR = "1";

export class DecisionClientError extends Error {
  constructor(message, { status, body, cause } = {}) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = "DecisionClientError";
    this.status = status;
    this.body = body;
  }
}

function canonicalize(value) {
  if (Array.isArray(value)) {
    return value.map(canonicalize);
  }
  if (value !== null && typeof value === "object") {
    const sorted = {};
    for (const key of Object.keys(value).sort()) {
      sorted[key] = canonicalize(value[key]);
    }
    return sorted;
  }
  return value;
}

export function canonicalState(state) {
  if (typeof state === "string") {
    return state;
  }
  if (state !== null && typeof state === "object" && !Array.isArray(state)) {
    return JSON.stringify(canonicalize(state));
  }
  throw new TypeError("state must be a string or a plain object");
}

function major(version) {
  return String(version ?? "").split(".")[0];
}

export function validateResponse(payload) {
  if (payload === null || typeof payload !== "object") {
    throw new DecisionClientError("response must be an object", { body: payload });
  }
  if (major(payload.schema_version) !== SCHEMA_MAJOR) {
    throw new DecisionClientError(
      `schema_version mismatch: expected major ${SCHEMA_MAJOR}, ` +
        `got ${JSON.stringify(payload.schema_version)}`,
      { body: payload },
    );
  }
  const decisions = payload.decisions;
  if (decisions === null || typeof decisions !== "object") {
    throw new DecisionClientError("response has no decisions object", { body: payload });
  }
  for (const [name, decision] of Object.entries(decisions)) {
    if (decision === null || typeof decision !== "object") {
      throw new DecisionClientError(`decision ${name} must be an object`, {
        body: payload,
      });
    }
    if (!["noul", "choice", "score"].includes(decision.type)) {
      throw new DecisionClientError(`decision ${name} has unknown type`, {
        body: payload,
      });
    }
    if (decision.probabilities !== undefined) {
      const values = Object.values(decision.probabilities);
      const sum = values.reduce((total, value) => total + Number(value), 0);
      if (values.some((value) => Number(value) < 0) || Math.abs(sum - 1) > 1e-6) {
        throw new DecisionClientError(
          `decision ${name}: probabilities must be non-negative and sum to 1.0`,
          { body: payload },
        );
      }
    }
  }
  return payload;
}

export class DecisionClient {
  constructor({
    baseUrl = DEFAULT_BASE_URL,
    timeoutMs = DEFAULT_TIMEOUT_MS,
    fetchImpl = globalThis.fetch,
  } = {}) {
    if (typeof fetchImpl !== "function") {
      throw new DecisionClientError("fetch is not available in this runtime");
    }
    this.baseUrl = String(baseUrl).replace(/\/+$/, "");
    this.timeoutMs = timeoutMs;
    this.fetchImpl = fetchImpl;
  }

  async _post(path, payload) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const response = await this.fetchImpl(`${this.baseUrl}${path}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
      const text = await response.text();
      let body;
      try {
        body = text ? JSON.parse(text) : null;
      } catch {
        body = text;
      }
      if (!response.ok) {
        throw new DecisionClientError(
          `decision-cascade returned ${response.status}`,
          { status: response.status, body },
        );
      }
      return body;
    } catch (error) {
      if (error instanceof DecisionClientError) {
        throw error;
      }
      throw new DecisionClientError(`request failed: ${error.message}`, {
        cause: error,
      });
    } finally {
      clearTimeout(timer);
    }
  }

  async decisions(
    state,
    questions,
    { explain = false, images, videos, mediaKwargs } = {},
  ) {
    const payload = { state: canonicalState(state), questions };
    if (explain) {
      payload.explain = true;
    }
    if (images !== undefined) {
      payload.images = images;
    }
    if (videos !== undefined) {
      payload.videos = videos;
    }
    if (mediaKwargs !== undefined) {
      payload.media_kwargs = mediaKwargs;
    }
    return validateResponse(await this._post("/decisions", payload));
  }

  async feedback(examples) {
    return this._post("/v1/feedback", { examples });
  }

  close() {
    // fetch не держит соединение в объекте клиента; метод для паритета с Python.
  }
}

export default DecisionClient;
