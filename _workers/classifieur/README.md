# Prototype Worker « classifieur » (local, non déployé)

But : montrer comment un Worker Cloudflare garde la liaison Workers AI côté serveur. Le navigateur n'envoie que le texte et ne voit aucune clé. **Ce n'est pas le Qwen2.5-0.5B de la série** : le modèle hébergé choisi est `@cf/google/gemma-4-26b-a4b-it`, seul petit modèle généraliste encore recommandé au catalogue Workers AI le 22/12/2026. L'ancien `@cf/meta/llama-3.2-1b-instruct` est déprécié depuis le 20/11/2026 (réponse HTTP 410, code 5028).

## Ce qui est vérifié localement

- 12 tests Node avec une liaison IA simulée : validation, CORS, limite de débit locale, erreurs amont, les deux formes de réponse (`choices[].message.content` et `response`), serveur HTTP local réel, serveur de démonstration.
- `wrangler deploy --dry-run` pour vérifier que la configuration et le paquet Worker sont acceptés par Cloudflare, sans déployer.
- **Appels réels à Workers AI** (REST, sans déployer le Worker), avec le prompt et les paramètres exacts du Worker (`temperature: 0`, `max_completion_tokens: 8`, `chat_template_kwargs: { enable_thinking: false }`). Sans `enable_thinking: false`, Gemma 4 place sa réflexion dans `reasoning_content` et laisse `content` vide avec `finish_reason: "length"`.
  - Validation (72 demandes) : **60 bonnes réponses sur 72 (83,3 %)**, F1 macro 0,818, 0 réponse invalide.
  - Test (150 demandes) : **127 bonnes réponses sur 150 (84,7 %)**, F1 macro 0,837, 0 réponse invalide, 0 suppression injustifiée.
  - 222 appels, aucune erreur, environ 200 neurones consommés (sous l'allocation gratuite quotidienne de 10 000 neurones). Ce sont les scores de Gemma 4 sans entraînement ni exemples, pas ceux de Qwen fine-tuné dans la série.

## Routes

- `GET /health` → `{ "ok": true, "model": "@cf/google/gemma-4-26b-a4b-it" }`
- `POST /api/classify` avec `{ "text": "Réveille-moi à sept heures" }` → `{ "label": "alarm_set", "raw": "alarm_set", "model": "…" }`. `label` vaut `null` si la réponse ne contient pas exactement une des six étiquettes.
- Le texte fait 1 à 280 caractères. Origine autorisée : `ALLOWED_ORIGINS` (par défaut `https://ssime-git.github.io`).
- Limite locale : 20 requêtes par minute et par IP, en mémoire dans l'isolat. Ce n'est pas une protection globale de production (un Worker peut tourner sur plusieurs isolats) ; pour cela, utiliser la limitation de débit Cloudflare ou un Durable Object.

## Lancer les tests et la démo

```bash
node --test test/*.test.mjs
PORT=8787 node dev/serve.mjs
curl -s http://127.0.0.1:8787/health
curl -s -X POST http://127.0.0.1:8787/api/classify \
  -H 'content-type: application/json' -d '{"text":"Réveille-moi à sept heures"}'
```

`dev/serve.mjs` remplace Workers AI par une réponse simulée : cela teste le transport et les garde-fous, pas la qualité du modèle.

## Déploiement : volontairement absent

Aucun `wrangler deploy` n'a été lancé. Le fichier `wrangler.toml` contient `workers_dev = false` et aucune route. Pour publier plus tard, il faudra l'accord de Sébastien, un compte Cloudflare, puis décommenter ou ajouter la route et l'origine du site.
