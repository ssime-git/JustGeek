// Prototype local, non déployé : classe une demande française parmi six intentions
// via une liaison Workers AI côté serveur (aucune clé dans le navigateur).

export const MODEL = "@cf/google/gemma-4-26b-a4b-it";
export const CLASSES = [
  "alarm_set", "alarm_query", "calendar_set",
  "calendar_query", "calendar_remove", "datetime_query",
];
export const MAX_TEXT = 280;
const SYSTEM = "Tu es un classifieur. Reponds par un seul mot parmi la liste.";

const hits = new Map();

export function resetRateLimit() {
  hits.clear();
}

function allowedOrigin(request, env) {
  const origin = request.headers.get("Origin");
  if (!origin) return null;
  const allowed = String(env.ALLOWED_ORIGINS || "https://ssime-git.github.io")
    .split(",").map((s) => s.trim()).filter(Boolean);
  return allowed.includes(origin) ? origin : false;
}

function json(data, status, origin, extra = {}) {
  const headers = {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
    ...extra,
  };
  if (origin) {
    headers["access-control-allow-origin"] = origin;
    headers["vary"] = "Origin";
  }
  return new Response(JSON.stringify(data), { status, headers });
}

export function parseLabel(raw) {
  if (typeof raw !== "string") return null;
  const cleaned = raw.trim().toLowerCase().replace(/^[`"'*]+|[`"'*.,;:!?]+$/g, "").trim();
  return CLASSES.includes(cleaned) ? cleaned : null;
}

export function responseText(result) {
  if (!result) return "";
  if (typeof result === "string") return result;
  if (typeof result.response === "string") return result.response;
  const content = result.choices?.[0]?.message?.content;
  return typeof content === "string" ? content : "";
}

function rateLimited(ip, env) {
  const limit = Number(env.RATE_LIMIT_PER_MIN || 20);
  if (!Number.isFinite(limit) || limit <= 0) return false;
  const now = Date.now(), window = 60000;
  const recent = (hits.get(ip) || []).filter((t) => now - t < window);
  if (recent.length >= limit) { hits.set(ip, recent); return true; }
  recent.push(now);
  hits.set(ip, recent);
  return false;
}

export function buildMessages(text) {
  return [
    { role: "system", content: SYSTEM },
    {
      role: "user",
      content: "Classe : " + CLASSES.join(", ") + "\nDemande : " + text
        + "\nReponds uniquement par le nom exact de la classe.",
    },
  ];
}

export async function handle(request, env = {}) {
  const url = new URL(request.url);
  const origin = allowedOrigin(request, env);

  if (request.method === "OPTIONS") {
    if (origin === false) return json({ error: "origin_not_allowed" }, 403, null);
    const headers = {
      "access-control-allow-methods": "POST, OPTIONS",
      "access-control-allow-headers": "content-type",
      "access-control-max-age": "600",
    };
    if (origin) {
      headers["access-control-allow-origin"] = origin;
      headers["vary"] = "Origin";
    }
    return new Response(null, { status: 204, headers });
  }

  if (url.pathname === "/health" && request.method === "GET") {
    return json({ ok: true, model: MODEL }, 200, origin);
  }

  if (url.pathname !== "/api/classify") {
    return json({ error: "not_found" }, 404, origin);
  }
  if (request.method !== "POST") {
    return json({ error: "method_not_allowed" }, 405, origin, { allow: "POST, OPTIONS" });
  }
  if (origin === false) {
    return json({ error: "origin_not_allowed" }, 403, null);
  }

  const ip = request.headers.get("cf-connecting-ip") || "local";
  if (rateLimited(ip, env)) {
    return json({ error: "rate_limited" }, 429, origin, { "retry-after": "60" });
  }

  let body;
  try {
    body = await request.json();
  } catch {
    return json({ error: "invalid_json" }, 400, origin);
  }
  const text = typeof body?.text === "string" ? body.text.trim() : "";
  if (!text) return json({ error: "missing_text" }, 400, origin);
  if ([...text].length > MAX_TEXT) {
    return json({ error: "text_too_long", max: MAX_TEXT }, 400, origin);
  }
  if (!env.AI || typeof env.AI.run !== "function") {
    return json({ error: "ai_binding_missing" }, 503, origin);
  }

  let result;
  try {
    result = await env.AI.run(MODEL, {
      messages: buildMessages(text),
      max_completion_tokens: 8,
      temperature: 0,
      chat_template_kwargs: { enable_thinking: false },
    });
  } catch (error) {
    console.error("Workers AI error:", error?.message || error);
    return json({ error: "ai_upstream_error" }, 502, origin);
  }

  const raw = responseText(result).trim().slice(0, 80);
  return json({ label: parseLabel(raw), raw, model: MODEL }, 200, origin);
}

export default {
  async fetch(request, env) {
    return handle(request, env);
  },
};
