---
layout: post
title: "Ton LLM a-t-il vraiment besoin d’un entraînement ?"
description: "1/7 · Un réveil, un agenda et une question de budget."
categories: [IA, LLMOps]
tags: [fine-tuning, qlora, python]
permalink: /fine-tuning/1/
---

**Fine-tuning à petit budget** · 1 · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})

[Télécharger le notebook et ses données]({{ '/assets/justgeek-qlora.ipynb' | relative_url }})

« Réveille-moi à sept heures. » Facile. « J’ai mis un réveil à sept heures ? » Presque les mêmes mots. Si ton assistant confond les deux, tu viens de programmer un réveil supplémentaire. Un dimanche, ça se discute.

## Décide ce que le modèle a le droit de faire

Ici, il renvoie une seule étiquette. Le programme qui reçoit cette réponse décide ensuite s’il faut agir ou demander une confirmation. On garde toutes les actions désactivées pendant le TP.

| Demande | Réponse attendue |
|---|---|
| Mets une alarme à sept heures | `alarm_set` |
| À quelle heure sonnera mon réveil ? | `alarm_query` |
| Ajoute le dîner de jeudi | `calendar_set` |
| Je fais quoi jeudi ? | `calendar_query` |
| Annule le dîner de jeudi | `calendar_remove` |
| Quel jour sommes-nous ? | `datetime_query` |

## Où est le problème ?

Si tu veux connaître le contenu de ton agenda, interroge le calendrier. Pour retrouver une règle dans une documentation qui change chaque semaine, cherche les passages utiles et joins-les à ta demande. C’est le principe du RAG.

Ici, le problème tient au **choix régulier d’une action parmi six**. Une consigne et quelques exemples suffiront peut-être. Pour le savoir, on va les mettre en compétition avec un petit modèle adapté sur des demandes en français.

## À toi de jouer

Écris deux demandes qui ne diffèrent que par un verbe. Puis essaie « décale mon rendez-vous ». Aucune des six étiquettes ne convient vraiment. Garde cet exemple à part. Il nous servira à comprendre ce qu’un bon score peut masquer.

Pour suivre la série, ouvre le notebook fourni dans un environnement Python 3.11 avec PyTorch et un GPU NVIDIA. Il contient les données. Les cellules s’exécutent dans l’ordre. Le premier lancement télécharge [Qwen2.5 1.5B Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). Sur un service payant, fixe une limite de temps avant de commencer.

---

**Chapitres** · 1 · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})
