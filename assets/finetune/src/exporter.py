"""Prépare le modèle servi par la page : 6 couches sur 12, vocabulaire réduit au français, poids sur 8 bits.

Usage : python exporter.py <dossier de sortie>   (torch, transformers, wordfreq, numpy)
"""
import json, sys, unicodedata
import numpy as np
from transformers import AutoModel, AutoTokenizer
from wordfreq import top_n_list

NOM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
COUCHES, POSITIONS = 6, 64

tok = AutoTokenizer.from_pretrained(NOM, revision=REVISION)
modele = AutoModel.from_pretrained(NOM, revision=REVISION).eval()
brut = json.loads(tok.backend_tokenizer.to_str())["model"]["vocab"]

# Morceaux gardés : ceux des 60 000 mots français les plus fréquents, y compris
# après une apostrophe (« l'alarme »), plus tous les caractères courants.
garde = {0, 1, 2, 3}
mots = top_n_list("fr", 60000)
for lot in (mots, [m.capitalize() for m in mots[:20000]], ["l'" + m for m in mots[:30000]]):
    for ids in tok(lot, add_special_tokens=False)["input_ids"]:
        garde.update(ids)
for i, (piece, _) in enumerate(brut):
    nu = piece.lstrip("▁")
    if len(nu) <= 1 and all(ord(c) < 0x250 or c in "▁’‘“”«»–—…€œŒ" for c in piece):
        garde.add(i)
garde = sorted(i for i in garde if i < len(brut))

etat = {k: v.float().numpy() for k, v in modele.state_dict().items()}
sortie, tenseurs, position = [], [], 0

def ajoute(nom, x):
    """Matrices : entiers 8 bits et une échelle par ligne. Vecteurs : flottants 32 bits."""
    global position
    x = np.atleast_1d(x)
    if x.ndim == 2:
        echelle = np.maximum(np.abs(x).max(1), 1e-12) / 127
        blocs = [echelle.astype("<f4").tobytes(), np.rint(x / echelle[:, None]).astype("i1").tobytes()]
    else:
        blocs = [x.astype("<f4").tobytes()]
    tenseurs.append({"nom": nom, "forme": list(x.shape), "debut": position})
    for b in blocs:
        b += b"\0" * (-len(b) % 4)
        sortie.append(b); position += len(b)

ajoute("mots", etat["embeddings.word_embeddings.weight"][garde])
ajoute("positions", etat["embeddings.position_embeddings.weight"][:POSITIONS])
ajoute("type", etat["embeddings.token_type_embeddings.weight"][0])
ajoute("norme.g", etat["embeddings.LayerNorm.weight"]); ajoute("norme.b", etat["embeddings.LayerNorm.bias"])
for n in range(COUCHES):
    for court, long in [("q", "attention.self.query"), ("k", "attention.self.key"), ("v", "attention.self.value"),
                        ("o", "attention.output.dense"), ("n1", "attention.output.LayerNorm"),
                        ("i", "intermediate.dense"), ("s", "output.dense"), ("n2", "output.LayerNorm")]:
        w = etat[f"encoder.layer.{n}.{long}.weight"]
        # Rangement [entrée][sortie], celui qu'attend moteur.c
        ajoute(f"{n}.{court}.w", w.T if w.ndim == 2 else w)
        ajoute(f"{n}.{court}.b", etat[f"encoder.layer.{n}.{long}.bias"])

dossier = sys.argv[1].rstrip("/")
open(f"{dossier}/modele.bin", "wb").write(b"".join(sortie))
json.dump({"source": NOM, "revision": REVISION, "licence": "Apache-2.0", "couches": COUCHES, "positions": POSITIONS,
           "tenseurs": tenseurs, "morceaux": [brut[i][0] for i in garde], "scores": [round(brut[i][1], 4) for i in garde]},
          open(f"{dossier}/modele.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(len(garde), "morceaux", position / 1e6, "Mo")
