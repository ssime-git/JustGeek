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

Tu récupères un fichier de quelques mégaoctets après avoir chargé des milliards de paramètres. Tout va bien. L’adaptateur contient seulement la correction. Sans la bonne version de Qwen, tu ne peux pas reproduire l’expérience.

## Prépare un dossier que tu pourras rouvrir

Conserve la révision exacte de la base, la configuration, les prédictions, l’empreinte des données et les versions installées. L’empreinte permet de détecter si le fichier de départ a changé.

~~~python
import hashlib, importlib.metadata as meta, shutil
from pathlib import Path
trace = dict(base=base, revision=revision, secondes=secondes, pic_Gio=pic,
    gpu=torch.cuda.get_device_name(), sha256=hashlib.sha256(archive).hexdigest(),
    versions={k:meta.version(k) for k in ["torch","transformers","peft","trl",
    "bitsandbytes","datasets","accelerate","scikit-learn"]},
    predictions=resultats, controle=refs["QLoRA"][:3])
Path("adaptateur/mesures.json").write_text(json.dumps(trace,indent=2))
Path("adaptateur/entrainement.json").write_text(args.to_json_string())
shutil.make_archive("experience","zip","adaptateur")
~~~

Télécharge `experience.zip` avant de quitter la session. Si tu utilises MLflow, associe cette archive, le score et les minutes facturées au même essai. Garde le modèle de base séparé.

## Vérifie la restauration

~~~python
import gc
from peft import PeftModel
del trainer, model, lot, cible
gc.collect()
torch.cuda.empty_cache()
shutil.unpack_archive("experience.zip","restauration")
trace = json.loads(Path("restauration/mesures.json").read_text())
base, revision = trace["base"], trace["revision"]
tok = AutoTokenizer.from_pretrained("restauration")
model = PeftModel.from_pretrained(charger(),"restauration")
assert [predire(x) for x in dev[:3]] == trace["controle"]
~~~

Ce contrôle reconstruit le modèle dans la même session. Pour vérifier la portabilité, répète-le dans un environnement neuf avec les mêmes versions, les données et la fonction de prédiction du chapitre 2. Trois réponses identiques restent un test rapide de restauration.

## Quel coût as-tu réellement évité ?

Exemple fictif, avec 45 minutes facturées à 0,40 $/h, tu dépenses 0,30 $. Si chaque requête raccourcie économise 0,0001 $ après prise en compte du service de l’adaptateur, il faut 3 000 requêtes pour amortir cet essai. Si l’économie est nulle, aucun volume ne le rentabilise.

Termine par une phrase qui engage ta décision. « Je garde … parce que … et je réévaluerai ce choix quand … » Un résultat négatif bien mesuré peut t’épargner des mois de maintenance.

---

**Chapitres** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · 7
