---
layout: post
title: "Ferme le notebook. Peux-tu retrouver ton modèle ?"
description: "7/7 · Sauvegarde un adaptateur, recharge-le et chiffre son coût réel."
categories: [IA, LLMOps]
tags: [fine-tuning, qlora, python]
permalink: /fine-tuning/7/
---

**Fine-tuning à petit budget** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · 7

[Télécharger le notebook et ses données]({{ '/assets/justgeek-qlora.ipynb' | relative_url }})

Tu viens d’obtenir 90,7 % sur le test. La carte va s’éteindre, le notebook va se fermer. Dans trois semaines, ton collègue voudra rejouer les mêmes prédictions. Tu as un dossier de correction de 2,1 Mo et une question simple : **sauras-tu retrouver exactement ce modèle ?**

## Ce que tu as réellement sauvegardé

Tu récupères un fichier de quelques mégaoctets après avoir chargé un modèle de près d’un gigaoctet. Tout va bien. L’adaptateur ne contient que la correction LoRA : il ne fonctionne pas seul. Sans la bonne version de Qwen et la bonne règle de décodage, tu ne peux pas reproduire le résultat.

Notre archive `experience.zip` pèse 4,2 Mo : 2,1 Mo pour les poids de l’adaptateur, le reste pour le tokenizer recopié et le fichier de mesures.

Un peu comme une recette annotée sur la marge d’un livre : sans le livre, la marge ne dit rien.

## Prépare un dossier que tu pourras rouvrir

Note tout ce qui pourrait changer entre deux sessions.

~~~python
import hashlib, importlib.metadata as meta, shutil
from pathlib import Path
trace = dict(base=base, revision=revision, secondes=secondes, pic_Gio=pic,
    gpu=torch.cuda.get_device_name(),
    sha256=hashlib.sha256(archive).hexdigest(),
    versions={k: meta.version(k) for k in ["torch", "transformers", "peft",
    "bitsandbytes", "datasets", "accelerate", "scikit-learn"]},
    predictions=resultats, controle=refs["LoRA"][:3])
Path("adaptateur/mesures.json").write_text(json.dumps(trace, indent=2))
shutil.make_archive("experience", "zip", "adaptateur")
~~~

Quatre choses méritent un coup d’œil :

- **La révision du modèle de base** : un même nom peut pointer sur une version différente dans six mois. On l’a fixée au chapitre 2 avec `revision`.
- **Les versions des bibliothèques** : un entraînement rejoué avec une autre version de `peft` peut diverger.
- **L’empreinte des données** (`sha256`) : elle détecte si le fichier de départ a changé entre-temps.
- **Trois prédictions de contrôle** : de quoi vérifier vite que le modèle rechargé répond comme avant.

{% include atelier-archive.html %}

Télécharge `experience.zip` avant de quitter la session. Si tu utilises MLflow, associe cette archive, le score et les minutes facturées au même essai. Garde le modèle de base séparé : il ne se stocke pas dans le même dossier.

## Vérifie la restauration

~~~python
import gc
from peft import PeftModel
del model, opt
model = None
gc.collect()
torch.cuda.empty_cache()
shutil.unpack_archive("experience.zip", "restauration")
trace = json.loads(Path("restauration/mesures.json").read_text())
base, revision = trace["base"], trace["revision"]
tok = AutoTokenizer.from_pretrained("restauration")
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(base, revision=revision,
                                             dtype=torch.bfloat16).cuda()
model = PeftModel.from_pretrained(model, "restauration")
assert predire(dev[:3]) == trace["controle"]
print("restauration vérifiée sur trois exemples")
~~~

Ce contrôle reconstruit le modèle dans la même session. Pour vérifier la portabilité, répète-le dans un environnement neuf, avec les mêmes versions, les mêmes données et la fonction de prédiction du chapitre 2. Recharger le modèle de base et l’adaptateur a pris **8,2 secondes** sur la RTX 3070 Ti, et les trois réponses de contrôle étaient identiques. Trois réponses identiques ne prouvent pas tout, mais elles détectent une restauration cassée.

Un piège m’a coûté un essai : le tokenizer rechargé depuis le dossier repasse en padding à droite. La ligne `tok.padding_side = "left"` est indispensable pour que `predire` reconstruise exactement la même entrée. Le notebook l’a gardée.

## Quel coût as-tu réellement évité ?

Exemple fictif : avec 45 minutes facturées à 0,40 $/h, la session coûte 0,30 $. Si chaque requête raccourcie économise 0,0001 $ après prise en compte du service de l’adaptateur, il faut 3 000 requêtes pour amortir cet essai. Si l’économie est nulle, aucun volume ne le rentabilise.

Sur notre entraînement réel (21 secondes sur la RTX 3070 Ti, soit moins d’un centime à 0,40 $/h chez un fournisseur), le coût de calcul ne fait pas la différence. Le vrai coût, c’est le temps que tu passes à préparer les données et à mesurer.

## Et maintenant ?

La série a fait le tour : un score de départ, des données propres, une correction légère, une mesure honnête, et une sauvegarde qu’on peut rouvrir. Termine par une phrase qui engage ta décision : « Je garde … parce que … et je réévaluerai ce choix quand … ». Un résultat négatif bien mesuré peut t’épargner des mois de maintenance.

---

**Chapitres** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · 7
