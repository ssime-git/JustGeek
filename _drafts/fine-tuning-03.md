---
layout: post
title: "Les doublons qui gonflent ton score"
description: "3/7 · Construis un petit jeu de données français et garde le test hors de portée."
categories: [IA, LLMOps]
tags: [fine-tuning, qlora, python]
permalink: /fine-tuning/3/
---

**Fine-tuning à petit budget** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · 3 · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})

[Télécharger le notebook et ses données]({{ '/assets/justgeek-qlora.ipynb' | relative_url }})

Imagine que « Quel jour sommes-nous ? » apparaisse dans l’entraînement et « quel jour sommes nous » dans le test. Le modèle a-t-il appris à généraliser ? Cet exemple ne te permet plus de trancher.

## Passe les trois lots au contrôle

L’extrait provient de [MASSIVE 1.0, Amazon Alexa AI](https://github.com/alexa/massive), sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). On a conservé les partitions françaises originales, retiré les métadonnées et les doublons normalisés, puis équilibré six intentions. Chaque classe apporte 80 demandes pour apprendre, 12 pour régler et 25 pour évaluer.

~~~python
from collections import Counter
import re
vus = set()
for lot, nombre in [(train,80), (dev,12), (test,25)]:
    assert Counter(x["completion"] for x in lot) == {y:nombre for y in labels}
    for x in lot:
        demande = x["prompt"].split("Demande : ",1)[1].rsplit("\nClasse :",1)[0]
        cle = re.sub(r"\W", "", demande.lower())
        assert cle and cle not in vus
        vus.add(cle)
print(len(vus))
~~~

Tu dois obtenir **702**. Le contrôle repère la ponctuation et la casse. Deux paraphrases peuvent toujours passer. Pour des tickets clients, sépare aussi les conversations par client ou par dossier avant de créer tes lots.

## Que doit apprendre le modèle ?

On sépare le message utilisateur de la réponse. Le modèle voit la consigne entière, mais on calcule son erreur sur la réponse attendue. Il ne gagne ainsi aucun point en récitant la consigne.

~~~python
from datasets import Dataset
def convertir(x):
    return {"prompt":messages(x),
            "completion":[{"role":"assistant","content":x["completion"]}]}
ds = Dataset.from_list([convertir(x) for x in train])
longueurs = [len(tok.apply_chat_template(x["prompt"]+x["completion"],
                                         tokenize=True)) for x in ds]
print(max(longueurs))
assert max(longueurs) <= 256, "Augmente la longueur avant de continuer"
~~~

**Exercice.** Lis cinq demandes d’entraînement sans leur étiquette. Si deux personnes les classent différemment, commence par clarifier la règle d’annotation. Ajouter des exemples contradictoires rendrait le problème plus coûteux.

---

**Chapitres** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · 3 · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})
