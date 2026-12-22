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

Le chapitre 2 a laissé un score sur la table : 56 % sans exemple. Avant d’entraîner quoi que ce soit, il faut être sûr que ce chiffre mesure bien ce qu’on croit. Un doublon mal placé suffit à le fausser.

Imagine que « Quel jour sommes-nous ? » apparaisse dans l’apprentissage et « quel jour sommes nous » dans le test. Le modèle n’a pas appris à généraliser : il a déjà vu la réponse. Impossible de trancher avec cet exemple.

## D’où vient l’extrait

Les données viennent de [MASSIVE 1.0, Amazon Alexa AI](https://github.com/alexa/massive), sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). On a gardé les partitions françaises d’origine, retiré les métadonnées et les doublons normalisés, puis équilibré six intentions.

Chaque classe apporte 80 demandes pour apprendre, 12 pour régler, 25 pour évaluer. Trois lots séparés, pour trois usages différents.

## Passe les trois lots au contrôle

~~~python
from collections import Counter
import re
vus = set()
for lot, nombre in [(train, 80), (dev, 12), (test, 25)]:
    assert Counter(x["completion"] for x in lot) == {y: nombre for y in labels}
    for x in lot:
        demande = x["prompt"].split("Demande : ", 1)[1].rsplit("\nClasse :", 1)[0]
        cle = re.sub(r"\W", "", demande.lower())
        assert cle and cle not in vus
        vus.add(cle)
print(len(vus))
~~~

Tu dois obtenir **702**. Le contrôle compare les phrases sans casse ni ponctuation : deux formulations identiques à une virgule près sont repérées comme doublons.

Deux paraphrases peuvent encore passer, et le contrôle ne le verra pas. Pour des tickets clients, sépare aussi les conversations par client ou par dossier avant de créer tes lots : deux messages du même dossier restent liés, même avec des mots différents.

{% include atelier-doublons.html %}

## Sépare la consigne de la réponse

Voilà le point qu’on oublie souvent. Le modèle lit toute la consigne, mais on calcule son erreur **uniquement sur la réponse attendue**. Sinon, il gagnerait des points en récitant la question qu’on vient de lui poser.

~~~python
longueurs = []
for x in train:
    texte = tok.apply_chat_template(
        conversation(x) + [{"role": "assistant", "content": x["completion"]}],
        tokenize=False, add_generation_prompt=False)
    longueurs.append(len(tok(texte, add_special_tokens=False)["input_ids"]))
print(max(longueurs), round(sum(longueurs) / len(longueurs), 1))
assert max(longueurs) <= 256, "Augmente la longueur avant de continuer"
~~~

Tu dois obtenir **111** au maximum, et 85,9 en moyenne sur les 480 exemples d’apprentissage. On garde une marge sous 256 tokens, la longueur qu’on donnera à l’entraînement au chapitre 5. Si une demande dépassait, la réponse serait coupée en plein milieu, et le modèle apprendrait une fin tronquée.

## Lis cinq demandes sans leur étiquette

**Exercice.** Prends cinq demandes d’apprentissage. Cache la colonne `completion`. Classe-les toi-même à la main.

Si deux personnes de ton équipe classent la même demande différemment, arrête-toi : le problème n’est pas le modèle, c’est la règle d’annotation. Ajouter des exemples contradictoires à l’entraînement coûte plus cher qu’une réunion d’une heure pour clarifier la frontière entre `alarm_set` et `alarm_query`.

Les données sont propres, les lots séparés. On peut maintenant regarder ce qu’on va réellement entraîner dans le modèle.

---

**Chapitres** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · 3 · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})
