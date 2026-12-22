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

Un modèle qui répond toujours `calendar_query` produit 100 % de sorties valides. Sur notre test équilibré, il ne trouve pourtant qu’une réponse sur six. La bonne note ne suffit pas : il faut regarder ce qu’elle cache.

## Deux mesures, deux questions

Le taux de **réponses invalides** répond à une question : le modèle respecte-t-il le format ? Une sortie qui ne contient aucune des six étiquettes est comptée comme une erreur, même si elle est polie.

Le **F1** répond à une autre question : par classe, le modèle retrouve-t-il les bonnes demandes sans en inventer ? En prenant la moyenne des six F1, chaque intention pèse autant, même la plus rare. Un seul chiffre global peut masquer qu’une classe est complètement ratée.

~~~python
from sklearn.metrics import f1_score
def bilan(lot, sorties):
    vrai = [x["completion"] for x in lot]
    for nom, pred in sorties.items():
        assert len(pred) == len(vrai)
        f1 = f1_score(vrai, pred, labels=labels, average="macro", zero_division=0)
        invalides = sum(p not in labels for p in pred)
        print(nom, round(f1, 3), invalides, "invalides sur", len(vrai))
~~~

## Compare d’abord sur la validation

La validation (72 exemples) sert à régler. Le test (150 exemples), lui, ne se regarde qu’à la fin, quand tous les choix sont figés.

Sur la validation (72 exemples), on obtient :

| Méthode | Validation (72) |
|---|---:|
| Consigne seule (0 exemple) | 55,6 % |
| Consigne + 6 exemples | 63,9 % |
| LoRA (rang 8, 3 passes) | 91,7 % |
| QLoRA 4 bits + LoRA (rang 8, 3 passes) | 88,9 % |

Les six exemples dans la consigne gagnent huit points. L’entraînement en gagne **36**, et la quantification 4 bits coûte trois points sur la validation. C’est le prix à payer pour tenir dans 2,77 Gio de mémoire au lieu de 3,75.

## Ouvre le test une seule fois

~~~python
with model.disable_adapter():
    resultats = {"consigne seule": predire(test)}
resultats["LoRA"] = predire(test)
bilan(test, resultats)
~~~

Sur les 150 exemples de test, jamais vus à l’entraînement :

| Méthode | Exactitude | F1 macro | Réponses invalides |
|---|---:|---:|---:|
| Base, consigne seule | 40,0 % | 0,397 | 4 sur 150 |
| LoRA | **90,7 %** | **0,908** | 0 sur 150 |
| QLoRA 4 bits | 88,7 % | 0,887 | 0 sur 150 |

Le gain est net, et il n’est pas dû au hasard : sans entraînement, le modèle répond souvent `alarm_set` quand on attendait `alarm_query`, la même confusion que dans le chapitre 2. Le détail du LoRA montre où il reste des erreurs : 14 sur 150. Sept se terminent sur `alarm_set`, et les autres confondent des classes voisines (`calendar_set` contre `calendar_query`, `alarm_set` contre `alarm_query`).

{% include atelier-test.html %}

## Regarde les erreurs qui coûtent cher

Un score global peut cacher une erreur grave. Sur un assistant qui pilote ton téléphone, une suppression injustifiée est pire qu’une question mal classée.

~~~python
for nom, pred in resultats.items():
    print(nom, "suppressions injustifiées", sum(
        p == "calendar_remove" and x["completion"] != "calendar_remove"
        for x, p in zip(test, pred)))
~~~

Bonne nouvelle sur cet extrait : le modèle entraîné n’a produit **aucune suppression injustifiée**. Ce n’est pas une garantie. Le test ne contient aucune intention hors catalogue. Pour déployer un tel assistant, il faudrait mesurer sa capacité à s’abstenir sur un lot dédié, et faire confirmer toute suppression à l’utilisateur.

Le modèle a donc appris quelque chose de réel. Reste à vérifier qu’on peut le retrouver demain, dans un environnement propre.

---

**Chapitres** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · 6 · [7]({{ '/fine-tuning/7/' | relative_url }})
