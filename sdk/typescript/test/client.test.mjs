import assert from "node:assert/strict";
import test from "node:test";

import {
  DecisionClient,
  DecisionClientError,
  canonicalState,
  validateResponse,
} from "../index.js";

const PAYLOAD = {
  schema_version: "1",
  decisions: {
    urgent: { type: "noul", noul: 0.9, confidence: 0.8 },
    reason: {
      type: "choice",
      choice: "billing",
      probabilities: { billing: 0.6, integration: 0.4 },
      confidence: 0.6,
    },
  },
};

function response(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

test("canonicalState sorts keys recursively and keeps strings", () => {
  assert.equal(
    canonicalState({ b: 2, a: { d: 4, c: 3 } }),
    '{"a":{"c":3,"d":4},"b":2}',
  );
  assert.equal(canonicalState("already a string"), "already a string");
  assert.throws(() => canonicalState(42), TypeError);
});

test("decisions posts canonical state and validates the response", async () => {
  let seen;
  const client = new DecisionClient({
    baseUrl: "http://service.test/",
    fetchImpl: async (url, init) => {
      seen = { url, init };
      return response(PAYLOAD);
    },
  });

  const result = await client.decisions(
    { b: 2, a: 1 },
    { urgent: { type: "noul", instructions: "?" } },
    { explain: true },
  );

  assert.equal(seen.url, "http://service.test/decisions");
  const body = JSON.parse(seen.init.body);
  assert.equal(body.state, '{"a":1,"b":2}');
  assert.equal(body.explain, true);
  assert.equal(result.decisions.urgent.noul, 0.9);
});

test("feedback uses the v1 endpoint", async () => {
  let path;
  const client = new DecisionClient({
    fetchImpl: async (url) => {
      path = new URL(url).pathname;
      return response({ accepted: 1, questions: [] });
    },
  });

  const result = await client.feedback([]);

  assert.equal(path, "/v1/feedback");
  assert.equal(result.accepted, 1);
});

test("non-2xx responses raise DecisionClientError with status", async () => {
  const client = new DecisionClient({
    fetchImpl: async () => response({ error: { code: "BUSY" } }, 503),
  });

  await assert.rejects(
    client.decisions("state", { urgent: { type: "noul", instructions: "?" } }),
    (error) => {
      assert.ok(error instanceof DecisionClientError);
      assert.equal(error.status, 503);
      assert.equal(error.body.error.code, "BUSY");
      return true;
    },
  );
});

test("invalid schema version and distributions are rejected", () => {
  assert.throws(
    () => validateResponse({ ...PAYLOAD, schema_version: "2.0" }),
    DecisionClientError,
  );
  const bad = structuredClone(PAYLOAD);
  bad.decisions.reason.probabilities = { billing: 0.9, integration: 0.9 };
  assert.throws(() => validateResponse(bad), DecisionClientError);
});

test("timeout aborts the request", async () => {
  const client = new DecisionClient({
    timeoutMs: 5,
    fetchImpl: (_url, init) =>
      new Promise((_resolve, reject) => {
        init.signal.addEventListener("abort", () => reject(new Error("aborted")));
      }),
  });

  await assert.rejects(
    client.decisions("state", { urgent: { type: "noul", instructions: "?" } }),
    DecisionClientError,
  );
});
