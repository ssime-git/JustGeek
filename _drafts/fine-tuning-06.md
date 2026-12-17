---
layout: post
title: "Le modèle a-t-il progressé ou juste appris à répondre plus court ?"
description: "6/7 · Compare les trois méthodes et inspecte les erreurs qui comptent."
categories: [IA, LLMOps]
tags: [fine-tuning, qlora, python]
permalink: /fine-tuning/6/
---

**Fine-tuning à petit budget** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · 6 · [7]({{ '/fine-tuning/7/' | relative_url }})

[Télécharger le notebook et ses données]({{ '/assets/justgeek-qlora.ipynb' | relative_url }})

Un modèle qui répond toujours `calendar_query` produit 100 % de sorties valides. Sur notre test équilibré, il ne trouve pourtant qu’une réponse sur six.

## Deux mesures, deux questions

Le taux de réponses invalides mesure le respect du format. Le F1 par classe combine la précision des prédictions et la capacité à retrouver les vrais exemples de cette classe. En prenant la moyenne des six F1, chaque intention pèse autant.

~~~python
from sklearn.metrics import f1_score
def bilan(lot, sorties):
    vrai = [x["completion"] for x in lot]
    for nom, pred in sorties.items():
        assert len(pred) == len(vrai)
        f1 = f1_score(vrai,pred,labels=labels,average="macro",zero_division=0)
        invalides = sum(p not in labels for p in pred)
        print(nom, round(f1,3), invalides, "invalides sur",len(vrai))
refs["QLoRA"] = [predire(x) for x in dev]
bilan(dev,refs)
for x,p in zip(dev,refs["QLoRA"]):
    if p != x["completion"]:
        print(x["prompt"], "attendu", x["completion"], "reçu", repr(p))
        break
~~~

**Prends ta décision sur la validation.** Si les six exemples suffisent et que les requêtes restent peu coûteuses, garde cette solution. Si tu ajustes le rang ou le nombre de passes, repars du modèle initial. Fige les réglages avant la cellule suivante.

## Ouvre le test une seule fois

~~~python
with model.disable_adapter():
    resultats = comparer(test)
resultats["QLoRA"] = [predire(x) for x in test]
bilan(test,resultats)
for nom, pred in resultats.items():
    print(nom, "suppressions injustifiées", sum(
        p=="calendar_remove" and x["completion"]!="calendar_remove"
        for x,p in zip(test,pred)))
~~~

Désactiver l’adaptateur permet de retrouver la base quantifiée. On réutilise les mêmes démonstrations et le même décodage. Une suppression injustifiée mérite un examen particulier, même si le score global augmente.

Reprends maintenant « décale mon rendez-vous ». Le test ne contient aucune intention hors catalogue. Pour déployer cet assistant, il faudrait mesurer sa capacité à s’abstenir sur un lot dédié et faire confirmer toute suppression.

---

**Chapitres** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · 6 · [7]({{ '/fine-tuning/7/' | relative_url }})
