import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { spawn } from "node:child_process";
import worker, {
  handle, resetRateLimit, parseLabel, responseText, buildMessages,
  MODEL, CLASSES,
} from "../src/index.js";

const ORIGIN = "https://ssime-git.github.io";
const req = (path, init = {}) => new Request("https://worker.test" + path, init);
const post = (text, headers = {}) => req("/api/classify", {
  method: "POST",
  headers: { "content-type": "application/json", ...headers },
  body: JSON.stringify({ text }),
});
const mockAI = (reply) => ({
  calls: [],
  async run(model, input) {
    this.calls.push({ model, input });
    if (reply instanceof Error) throw reply;
    return typeof reply === "function" ? reply(model, input) : reply;
  },
});

test("parseLabel accepte une étiquette exacte, tolère espaces et ponctuation, rejette le reste", () => {
  assert.equal(parseLabel("  alarm_set.\n"), "alarm_set");
  assert.equal(parseLabel("`Calendar_Query`"), "calendar_query");
  assert.equal(parseLabel("Bien sûr, alarm_set"), null);
  assert.equal(parseLabel("AlarmSet"), null);
  assert.equal(parseLabel(null), null);
  assert.deepEqual(CLASSES, ["alarm_set", "alarm_query", "calendar_set", "calendar_query", "calendar_remove", "datetime_query"]);
  assert.equal(MODEL, "@cf/google/gemma-4-26b-a4b-it");
});

test("responseText lit la forme choices et l’ancienne forme response", () => {
  assert.equal(responseText({ response: "alarm_set" }), "alarm_set");
  assert.equal(responseText({ choices: [{ message: { content: "calendar_query" } }] }), "calendar_query");
  assert.equal(responseText({}), "");
});

test("buildMessages reprend les six classes et la demande", () => {
  const messages = buildMessages("réveille-moi à sept heures");
  assert.equal(messages.length, 2);
  for (const label of CLASSES) assert.ok(messages[1].content.includes(label));
  assert.match(messages[1].content, /Demande : réveille-moi à sept heures/);
});

test("GET /health et routes inconnues", async () => {
  const health = await worker.fetch(req("/health"), {});
  assert.equal(health.status, 200);
  assert.deepEqual(await health.json(), { ok: true, model: MODEL });
  assert.equal((await worker.fetch(req("/nope"), {})).status, 404);
  assert.equal((await worker.fetch(req("/api/classify", { method: "GET" }), {})).status, 405);
});

test("validation : JSON invalide, texte vide ou trop long, liaison IA absente", async () => {
  const badJson = await handle(req("/api/classify", {
    method: "POST", headers: { "content-type": "application/json" }, body: "{oops",
  }), { AI: mockAI({ response: "alarm_set" }) });
  assert.equal(badJson.status, 400);
  assert.equal((await badJson.json()).error, "invalid_json");

  const empty = await handle(post("   "), { AI: mockAI({ response: "alarm_set" }) });
  assert.equal(empty.status, 400);
  assert.equal((await empty.json()).error, "missing_text");

  const long = await handle(post("a".repeat(281)), { AI: mockAI({ response: "alarm_set" }) });
  assert.equal(long.status, 400);
  assert.deepEqual(await long.json(), { error: "text_too_long", max: 280 });

  resetRateLimit();
  const noAI = await handle(post("réveille-moi à sept heures", { "cf-connecting-ip": "10.0.0.9" }), {});
  assert.equal(noAI.status, 503);
  assert.equal((await noAI.json()).error, "ai_binding_missing");
});

test("appel IA réussi : forme choices, paramètres envoyés, aucune clé exposée", async () => {
  resetRateLimit();
  const ai = mockAI({ choices: [{ message: { content: " alarm_set\n" } }] });
  const response = await worker.fetch(post("Réveille-moi à sept heures", {
    "cf-connecting-ip": "10.0.0.1", origin: ORIGIN,
  }), { AI: ai, ALLOWED_ORIGINS: ORIGIN });
  assert.equal(response.status, 200);
  assert.equal(response.headers.get("access-control-allow-origin"), ORIGIN);
  assert.deepEqual(await response.json(), { label: "alarm_set", raw: "alarm_set", model: MODEL });
  assert.equal(ai.calls.length, 1);
  const { model, input } = ai.calls[0];
  assert.equal(model, MODEL);
  assert.equal(input.max_completion_tokens, 8);
  assert.equal(input.temperature, 0);
  assert.deepEqual(input.chat_template_kwargs, { enable_thinking: false });
  assert.equal(input.messages.length, 2);
});

test("réponse hors catalogue : label null, brut conservé tronqué", async () => {
  resetRateLimit();
  const ai = mockAI({ response: "Je pense que c'est alarm_set mais pas sûr" });
  const response = await handle(post("test", { "cf-connecting-ip": "10.0.0.2" }), { AI: ai });
  assert.equal(response.status, 200);
  const body = await response.json();
  assert.equal(body.label, null);
  assert.match(body.raw, /alarm_set/);
});

test("panne IA : 502 générique sans fuite de détail interne", async () => {
  resetRateLimit();
  const ai = mockAI(new Error("secret upstream detail"));
  const response = await handle(post("test", { "cf-connecting-ip": "10.0.0.3" }), { AI: ai });
  assert.equal(response.status, 502);
  const text = await response.text();
  assert.deepEqual(JSON.parse(text), { error: "ai_upstream_error" });
  assert.doesNotMatch(text, /secret upstream detail/);
});

test("CORS : origine autorisée, origine refusée, pré-vérification", async () => {
  resetRateLimit();
  const env = { AI: mockAI({ response: "alarm_set" }), ALLOWED_ORIGINS: ORIGIN };
  const pre = await handle(req("/api/classify", { method: "OPTIONS", headers: { origin: ORIGIN } }), env);
  assert.equal(pre.status, 204);
  assert.equal(pre.headers.get("access-control-allow-origin"), ORIGIN);
  assert.match(pre.headers.get("access-control-allow-methods"), /POST/);

  const bad = await handle(post("test", { origin: "https://evil.example", "cf-connecting-ip": "10.0.0.4" }), env);
  assert.equal(bad.status, 403);
  assert.equal(bad.headers.get("access-control-allow-origin"), null);

  const curl = await handle(post("test", { "cf-connecting-ip": "10.0.0.5" }), env);
  assert.equal(curl.status, 200);
  assert.equal(curl.headers.get("access-control-allow-origin"), null);
});

test("limite de débit locale par IP et réinitialisation", async () => {
  resetRateLimit();
  const env = { AI: mockAI({ response: "alarm_set" }), RATE_LIMIT_PER_MIN: "2" };
  const call = (ip) => handle(post("test", { "cf-connecting-ip": ip }), env);
  assert.equal((await call("10.0.0.6")).status, 200);
  assert.equal((await call("10.0.0.6")).status, 200);
  const blocked = await call("10.0.0.6");
  assert.equal(blocked.status, 429);
  assert.equal(blocked.headers.get("retry-after"), "60");
  assert.equal((await call("10.0.0.7")).status, 200);
  resetRateLimit();
  assert.equal((await call("10.0.0.6")).status, 200);
});

test("le handler tourne derrière un vrai serveur HTTP local", async () => {
  resetRateLimit();
  const env = { AI: mockAI({ response: "calendar_query" }), ALLOWED_ORIGINS: ORIGIN };
  const server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const c of req) chunks.push(c);
    const response = await handle(new Request("http://127.0.0.1" + req.url, {
      method: req.method,
      headers: req.headers,
      body: req.method === "GET" ? undefined : Buffer.concat(chunks),
    }), env);
    res.writeHead(response.status, Object.fromEntries(response.headers.entries()));
    res.end(await response.text());
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  const base = `http://127.0.0.1:${server.address().port}`;
  try {
    const health = await fetch(base + "/health").then((r) => r.json());
    assert.equal(health.ok, true);
    const answer = await fetch(base + "/api/classify", {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ text: "Combien de réunions demain ?" }),
    });
    assert.equal(answer.status, 200);
    assert.deepEqual(await answer.json(), { label: "calendar_query", raw: "calendar_query", model: MODEL });
  } finally {
    await new Promise((r) => server.close(r));
  }
});

test("le serveur de démonstration dev/serve.mjs répond sur HTTP", async () => {
  const port = 18700 + Math.floor(Math.random() * 200);
  const child = spawn(process.execPath, ["dev/serve.mjs"], { env: { ...process.env, PORT: String(port) }, stdio: ["ignore", "pipe", "pipe"] });
  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("serveur local non démarré")), 5000);
      child.stdout.on("data", (chunk) => { if (String(chunk).includes("Worker local")) { clearTimeout(timer); resolve(); } });
      child.on("exit", (code) => reject(new Error("serveur sorti avec " + code)));
    });
    const health = await fetch(`http://127.0.0.1:${port}/health`).then((r) => r.json());
    assert.equal(health.ok, true);
    const answer = await fetch(`http://127.0.0.1:${port}/api/classify`, {
      method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ text: "Réveille-moi à sept heures" }),
    }).then((r) => r.json());
    assert.equal(answer.label, "alarm_set");
  } finally {
    child.kill("SIGTERM");
  }
});
