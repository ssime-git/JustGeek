// Serveur local de démonstration : même handler que le Worker, IA simulée.
// Sert à vérifier le comportement HTTP sans compte Cloudflare ni appel payant.
import http from "node:http";
import { handle, resetRateLimit } from "../src/index.js";

const port = Number(process.env.PORT || 8787);
resetRateLimit();

const mockAI = {
  async run(model, input) {
    const text = input.messages.at(-1).content;
    if (text.includes("Reveille-moi") || text.includes("Réveille-moi")) return { response: "alarm_set" };
    if (text.includes("Combien") || text.includes("combien")) return { choices: [{ message: { content: "calendar_query" } }] };
    return { response: "alarm_query" };
  },
};

const env = {
  AI: mockAI,
  ALLOWED_ORIGINS: "https://ssime-git.github.io,http://localhost:8787",
  RATE_LIMIT_PER_MIN: "20",
};

const server = http.createServer(async (req, res) => {
  const chunks = [];
  for await (const chunk of req) chunks.push(chunk);
  const body = chunks.length ? Buffer.concat(chunks) : undefined;
  const headers = new Headers();
  for (const [key, value] of Object.entries(req.headers)) {
    if (value !== undefined) headers.set(key, Array.isArray(value) ? value.join(",") : value);
  }
  const request = new Request(`http://localhost:${port}${req.url}`, {
    method: req.method,
    headers,
    body: req.method === "GET" || req.method === "HEAD" ? undefined : body,
  });
  const response = await handle(request, env);
  res.writeHead(response.status, Object.fromEntries(response.headers.entries()));
  res.end(await response.text());
});

server.listen(port, "127.0.0.1", () => {
  console.log(`Worker local (IA simulée) sur http://127.0.0.1:${port}`);
});
