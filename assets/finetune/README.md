# Atelier d’entraînement dans le navigateur

Utilisé par trois ateliers de la série, via `assets/js/affinage.js`. Aucun service externe.

- Chapitre 5, `_includes/atelier-affinage.html` : entraîner, puis garder la correction dans `localStorage` (clé `jg-correction`).
- Chapitre 6, `_includes/atelier-examen.html` : passer le test avec cette correction.
- Chapitre 7, `_includes/atelier-reprise.html` : télécharger, effacer, recharger et vérifier la correction.

`src/classifieur-simple.mjs` calcule les scores du programme qui part de zéro, cité au chapitre 6.

| Fichier | Rôle |
|---|---|
| `modele.bin`, `modele.json` | modèle réduit (8 bits) et vocabulaire, produits par `src/exporter.py` |
| `moteur.wasm` | calcul, compilé depuis `src/moteur.c` |
| `moteur.js` | découpage du texte, décision, entraînement |
| `travailleur.js` | Web Worker qui relie la page au moteur |
| `donnees.json` | 480 / 72 / 150 phrases, les mêmes que le notebook (MASSIVE 1.0, CC BY 4.0, extrait adapté) |

Le modèle dérive de `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache 2.0, texte dans `LICENCE-modele-Apache-2.0.txt`), réduit à 6 couches et au vocabulaire français.

Recompiler le moteur (`pip install ziglang`, version utilisée : 0.17.1) :

```bash
python -m ziglang cc -target wasm32-freestanding -mcpu=generic+simd128 -O3 -ffast-math -s -nostdlib \
  -Wl,--no-entry -Wl,-z,stack-size=65536 -o moteur.wasm src/moteur.c
```
