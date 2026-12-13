# decision-cascade TypeScript SDK

ESM-клиент для локального API `decision-cascade`: типизированные решения без генерации текста. Реализация — `index.js`, типы — `index.d.ts`; сборка и зависимости не нужны, Node.js 18+ (или любой runtime с `fetch`).

```bash
npm install decision-cascade-sdk
# или JSR (Deno, Node, Bun, Cloudflare Workers)
npx jsr add @slavabars/decision-cascade
```

```ts
import { DecisionClient } from "decision-cascade-sdk";

const client = new DecisionClient({ baseUrl: "http://localhost:8000" });
const result = await client.decisions(
  { ticket: "Платежи не работают третьи сутки", customer: "acme" },
  {
    urgent: { type: "noul", instructions: "Срочно?" },
    team: {
      type: "choice",
      instructions: "Какая команда?",
      options: ["billing", "integration", "sales"],
    },
  },
);

console.log(result.decisions.urgent);
```

- `state` — строка или объект; объект сериализуется с сортировкой ключей (`canonicalState`), чтобы порядок ключей не менял промпт.
- Ответ проверяется по `schema_version` и распределениям; серверные ошибки — `DecisionClientError` с `status` и `body`.
- `feedback(examples)` отправляет разметку на `/v1/feedback`.
- `timeoutMs` по умолчанию 60 000; `fetchImpl` можно подменить в тестах.

Тесты: `npm test` (встроенный `node --test`).
