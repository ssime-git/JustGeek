---
layout: post
title: "Le fine-tuning, sans jargon"
date: 2026-12-22
description: "Entraîne un vrai modèle dans cette page, puis regarde ce que tu y as gagné."
categories: [IA, LLMOps]
tags: [fine-tuning, débutant]
permalink: /fine-tuning/
lecture: true
---

Tu embauches quelqu’un qui parle très bien français, mais qui ne connaît pas ton entreprise. Tu ne vas pas lui réapprendre à lire. Tu lui montres quelques centaines de dossiers déjà traités, et il prend le pli.

Le **fine-tuning**, c’est la même idée avec un modèle d’intelligence artificielle. On part d’un modèle qui a déjà appris une langue, puis on lui montre des exemples de **ton** travail, avec la bonne réponse à chaque fois. Il s’ajuste un peu après chaque erreur.

## Essaie

Un assistant de téléphone doit choisir entre six actions, comme créer une alarme ou consulter l’agenda. Le modèle ci-dessous connaît déjà le français. Personne ne lui a encore montré comment classer ces demandes.

{% include atelier-affinage.html %}

L’entraînement complet a pris environ 25 secondes sur un ordinateur portable récent, sans carte graphique. Compte davantage sur un téléphone.

Essaie aussi avec 30 exemples. Le modèle progresse beaucoup moins, car il n’a pas vu assez de cas différents. Dans nos essais, il se trompe encore sur « mon réveil est déjà réglé pour sept heures », et il est sûr de lui à 99 %. Un pourcentage élevé ne veut donc pas dire que la réponse est juste.

## Ce que tu y gagnes

Toutes ces méthodes ont passé le même examen de 150 phrases. Les scores diffèrent de ceux des 72 phrases d’essai de l’atelier, car ce ne sont pas les mêmes phrases. Une **consigne** est une demande écrite au modèle, comme « classe cette phrase parmi ces six actions ».

| Méthode | Bonnes réponses | Ce qu’il faut |
|---|---:|---|
| Grand modèle (Gemma 4), avec une simple consigne | 85 % | un service en ligne |
| Petit programme qui part de zéro | 78 % | 480 exemples, moins d’une seconde |
| Modèle de cette page, avant | 65 % | rien de plus |
| **Modèle de cette page, après** | **91 %** | 480 exemples, environ 25 secondes |
| Qwen, le modèle de la série, avec une simple consigne | 40 % | rien de plus |
| **Qwen, après** | **91 %** | 480 exemples, une carte graphique, 21 secondes |

- **Le gain est réel.** Le modèle de cette page passe de 97 à 136 bonnes réponses sur 150.
- **Partir d’un modèle qui connaît la langue aide.** Avec les mêmes 480 exemples, le petit programme qui part de zéro plafonne à 78 %.
- **Plus gros ne veut pas dire meilleur.** Pour ce travail, 20 Mo suffisent pour égaler Qwen, qui pèse environ un gigaoctet. Qwen sait en revanche rédiger du texte. Le modèle de cette page sait seulement choisir une action.

Le nombre d’exemples compte beaucoup :

| Exemples montrés | Petit programme qui part de zéro | Modèle de cette page |
|---:|---:|---:|
| 30 | 56 % | 70 % |
| 120 | 70 % | 88 % |
| 480 | 78 % | 91 % |

## Quand ça vaut le coup

Le fine-tuning convient quand la même tâche revient souvent, avec des réponses que tu sais juger : trier des messages, reconnaître une demande, toujours répondre dans le même format.

Il convient mal dans ces cas :

- **Une bonne consigne suffit déjà.** Teste-la d’abord, c’est gratuit et immédiat.
- **Tu veux lui apprendre des informations qui changent**, comme des prix ou un règlement. Donne-lui plutôt le document à lire au moment de la question.
- **Tu n’as que quelques dizaines d’exemples.** Avec 30 exemples, le modèle de cette page ne gagne que cinq points.

## Les bonnes pratiques

1. **Mesure avant de commencer.** Sans score de départ, tu ne sauras pas si l’entraînement a servi.
2. **Compare avec une solution simple.** Si elle suffit, garde-la.
3. **Soigne les exemples.** Une mauvaise réponse dans tes exemples devient une mauvaise habitude. Couvre tous les cas, y compris les phrases maladroites.
4. **Garde des phrases pour l’examen.** Ne les montre jamais pendant l’entraînement. Un élève qui a déjà vu le sujet ne prouve rien.
5. **Ouvre l’examen une seule fois.** Pour choisir tes réglages, utilise d’autres phrases. Dans l’atelier, ce sont les 72 phrases d’essai.
6. **Arrête-toi à temps.** Relire toujours les mêmes exemples finit par ne plus rien apporter.
7. **Lis les erreurs.** Supprimer un rendez-vous à tort est plus grave que donner l’heure au lieu de la date. Un pourcentage ne montre pas cette différence.
8. **Demande confirmation avant une action grave.** Même à 91 %, le modèle se trompe presque une fois sur dix. Il choisit aussi toujours une des six actions, même si tu lui parles de cuisine.

## Ce qui s’est passé dans ta page

Un modèle est une très longue liste de nombres. Celui-ci en contient environ 19 millions. L’entraînement n’en a modifié aucun. Il a ajouté à côté une petite correction d’environ 25 000 nombres, et ajusté la partie qui choisit l’action. Cette façon de faire s’appelle **LoRA**. C’est aussi celle que la série utilise avec Qwen.

La page n’enregistre rien. Si tu la recharges, le modèle oublie ce que tu lui as appris.

<details markdown="1"><summary>D’où viennent le modèle et les chiffres</summary>

- Le modèle est une version réduite de [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) (licence Apache 2.0) : 6 couches sur 12, vocabulaire français, nombres arrondis sur 8 bits.
- Les phrases viennent de [MASSIVE 1.0](https://github.com/alexa/massive), Amazon Alexa AI, sous licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), extrait français adapté.
- L’atelier refait toujours le même entraînement, pour que tu retrouves nos chiffres. En changeant le tirage au sort de départ, on obtient 140 et 137 bonnes réponses au lieu de 136.
- Le score « avant » mesure le modèle guidé par une courte description de chaque action. Il a lu les phrases d’exemple, sans leurs réponses.
- Sur ce modèle, ajuster seulement la partie qui choisit l’action donne déjà presque le même résultat. La correction LoRA ajoute environ un point dans nos essais, trop peu pour conclure.
- Avec 150 phrases, un écart de quelques points entre deux méthodes ne prouve rien. Le modèle de cette page et Qwen sont donc à égalité.
- Le code est dans le [dépôt du blog](https://github.com/ssime-git/JustGeek/tree/main/assets/finetune).

</details>

Pour refaire tout cela avec un modèle qui rédige du texte, commence la série par [le deuxième réveil]({{ '/fine-tuning/1/' | relative_url }}).
