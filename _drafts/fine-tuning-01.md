---
layout: post
title: "Pourquoi mon assistant a-t-il ajouté un deuxième réveil ?"
description: "1/7 · Deux clics pour voir un modèle apprendre, puis se tromper avec davantage de conviction."
categories: [IA, LLMOps]
tags: [fine-tuning, qlora, python]
permalink: /fine-tuning/1/
---

**Fine-tuning à petit budget** · 1 · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})

Quand tu ouvres l’application Horloge pour vérifier à quelle heure tu te lèves demain, tu jettes un œil à la liste des alarmes. Tu n’as probablement jamais hésité entre regarder cette liste et appuyer sur le petit « + » en haut de l’écran.

Maintenant, imagine qu’on veuille faire la même chose sans avoir à prendre son téléphone. On va construire un petit agent à qui tu pourras demander, depuis ton lit, « Mon réveil est déjà réglé pour sept heures ? »

Pour lui donner accès à l’horloge, on va mettre à sa disposition deux fonctions. L’une lit les alarmes enregistrées et l’autre en ajoute une. Quand tu lui parles, un modèle de langage interprète ta demande et propose la fonction à appeler. Notre programme l’exécute, puis transmet le résultat au modèle pour qu’il puisse te répondre. C’est cet ensemble qu’on appelle ici un **agent**.

Supposons que tu aies déjà programmé ton réveil pour 7 h. Tu poses ta question et l’agent te répond « C’est fait, j’ai ajouté une alarme à 7 h. »

Avant de toucher au modèle, j’aimerais savoir combien d’alarmes il y a maintenant sur ton téléphone. Qu’est-ce qui nous prouve que l’agent a vraiment fait ce qu’il raconte ?

<details open><summary>Voir ce que l’application a enregistré dans notre exemple fictif</summary>

~~~text
Avant la demande     07:00
Choix du modèle      alarm_set
Fonction appelée     ajouter_alarme("07:00")
Après la demande     07:00, 07:00
~~~

</details>

On a bien deux réveils. Pour comprendre d’où vient le deuxième, on peut remonter d’une ligne. La fonction qui ajoute une alarme a fait exactement ce qu’on lui demandait. Encore une ligne plus haut, on retrouve `alarm_set`. C’est le nom qu’on a donné à l’action de créer une alarme. Pour consulter la liste, le modèle aurait dû choisir `alarm_query`.

Cette distinction va nous faire gagner du temps. Si le modèle avait choisi `alarm_query` et que notre programme avait quand même appelé `ajouter_alarme`, j’irais corriger le code qui relie les deux. Ici, on peut laisser le téléphone de côté et se concentrer sur la façon dont le modèle choisit une action. On pourra même se tromper autant de fois qu’on voudra sans réveiller personne.

## Comment fais-tu la différence entre ces deux demandes ?

> « Mon réveil est déjà réglé pour sept heures ? »
> « Tu peux me réveiller à sept heures ? »

Si je te pose la deuxième question et que tu me réponds simplement « oui, je peux », on risque d’avoir une discussion assez désagréable demain matin. En français, on se sert souvent d’une question pour demander un service. C’est ce que tu reconnais ici quand tu choisis de programmer le réveil.

En apprentissage automatique, on appelle ça la **classification d’intentions**. Pour chaque phrase, le modèle doit choisir parmi les actions que l’application connaît. On aimerait qu’il apprenne à faire ce choix à partir d’exemples. Il y a cependant une difficulté qu’on peut déjà observer avec nos deux questions.

Imagine que je te cache tous les mots et que je te laisse uniquement la ponctuation finale. Tu verrais deux points d’interrogation. Si je t’apprends que le premier correspond à « consulter », que vas-tu faire du deuxième ?

J’ai construit un modèle aussi limité que ça pour qu’on puisse suivre ce qui change pendant qu’il apprend. Au départ, il penche pour « créer » dans tous les cas. Dans l’expérience ci-dessous, apprends-lui deux fois de suite que la phrase A veut dire « consulter », en gardant un œil sur la phrase B. Pour comparer, j’ai ajouté une troisième demande qui se termine par un point.

{% include reveil.html %}

Après deux clics, le modèle choisit enfin de consulter le réveil pour A. Il fait désormais la même chose pour B, alors qu’il répondait correctement à cette demande au départ. Si on avait seulement vérifié la phrase qui nous avait posé problème, on aurait pu croire que la mise à jour était prête.

## Pourquoi les deux barres bougent-elles ensemble ?

On pourrait imaginer que le modèle a rangé quelque part la phrase A avec sa correction. Dans ce cas, il n’aurait eu aucune raison de changer d’avis sur B. En réalité, tout ce qu’il conserve de la leçon tient dans un nombre, qu’on appelle un **poids**. Ici, ce nombre indique de combien il faut modifier le score de « créer » quand la phrase se termine par un point d’interrogation.

Le score commence à 1 pour toutes les phrases. Quand le modèle voit un « ? », il ajoute le poids à ce score. Au départ, le poids vaut zéro. Après le premier clic, il vaut environ −0,73. Pour les deux questions, il reste donc 1 − 0,73, soit 0,27. C’est encore positif et le modèle choisit toujours de créer une alarme. Au deuxième clic, le poids passe à −1,30 et le score descend à −0,30. C’est à ce moment-là que les deux réponses basculent.

Les pourcentages que tu vois à l’écran viennent d’une fonction appelée *sigmoïde*. Elle convertit le score en une probabilité entre 0 et 1. Au score zéro, les deux actions sont à égalité. Voilà pourquoi, quand le score devient négatif, la barre orange passe sous les 50 %.

<details><summary>Refaire les deux clics en Python et comprendre le −0,73</summary>

~~~python
from math import exp

def probabilite_creation(poids, question):
    score = 1 + poids * question
    return 1 / (1 + exp(-score))

poids = 0.0
question = 1  # La phrase A finit par « ? »
cible = 0     # On veut consulter. Créer vaudrait 1.

for etape in range(3):
    p = probabilite_creation(poids, question)
    print(f"Étape {etape} | poids {poids:.2f} | créer {p:.0%}")
    if etape < 2:
        poids = poids - (p - cible) * question
~~~

Essaie maintenant de remplacer `cible = 0` par `cible = 1` pour enseigner B. Au premier tour, l’écart vaut 0,73 − 1, soit −0,27. En le soustrayant, on augmente le poids. Les deux exemples poussent donc le même nombre dans des directions opposées.

Pour retrouver la formule, on mesure l’erreur avec une fonction appelée entropie croisée binaire. Sa dérivée par rapport au poids, le *gradient*, vaut ici `(p - cible) * question`. Elle indique comment l’erreur varie si on augmente légèrement le poids. On fait un pas en sens inverse pour la réduire. Dans cette expérience, le taux d’apprentissage, qui règle la taille du pas, vaut 1.

</details>

Tu peux maintenant expliquer pourquoi la troisième barre reste immobile. Sans point d’interrogation, le modèle garde son score de départ. Essaie de lui dire « Donne-moi l’heure de mon réveil. » et tu sauras à l’avance quelle erreur il va faire.

## Qu’est-ce qu’on gagnerait à partir d’un modèle qui connaît déjà le français ?

Relis la première question en insistant sur « déjà ». Ce mot laisse entendre que tu as peut-être programmé ton réveil plus tôt et que tu souhaites le vérifier. On pourrait ajouter un poids pour « déjà ». Puis il faudrait s’occuper de « Tu peux… », de « Est-ce que ça te dérangerait de… » et de toutes les façons que tu as de demander un service.

C’est là que je préfère repartir d’un modèle de langage comme Qwen. Au cours de son entraînement, il a appris à tenir compte du contexte dans lequel les mots apparaissent. On peut donc commencer par lui expliquer comment notre application nomme ses actions et regarder ce qu’il fait d’une formulation qu’on ne lui a jamais montrée.

~~~text
Choisis alarm_query pour vérifier une alarme
ou alarm_set pour en programmer une.
Réponds uniquement avec le nom de l’action.

Mon réveil est déjà réglé pour sept heures ? → alarm_query
Tu peux me réveiller à sept heures ? → alarm_set

Tu pourrais me tirer du lit à six heures demain ? →
~~~

Quand tu glisses ces exemples dans la consigne, Qwen peut les relire au moment de répondre. Si tu ouvres une nouvelle conversation sans les lui redonner, ses poids sont restés les mêmes.

On pourrait aussi reprendre son entraînement avec des demandes accompagnées de l’action attendue. C’est ce qu’on appelle le **fine-tuning**. Comme dans l’expérience du réveil, on mesure l’erreur et on en déduit une correction. Cette fois, Qwen produit le nom de l’action par petits morceaux de texte, les *tokens*. À chaque étape, l’entraînement cherche à augmenter la probabilité du morceau attendu en ajustant des paramètres qu’on pourra sauvegarder et recharger.

Est-ce que ça vaut la peine de payer pour cet entraînement ? Pour le savoir, je commencerais par essayer la consigne ci-dessus. Je garderais aussi quelques demandes de côté, dont « Donne-moi l’heure de mon réveil. » On sait déjà pourquoi elle piège notre premier modèle. J’aimerais bien voir ce que Qwen en fait.

Dans le prochain chapitre, on va étendre l’expérience à six actions liées au réveil, à l’agenda et à la date ou à l’heure. On comparera les réponses de Qwen avec et sans exemples, sur les mêmes demandes. Et si les exemples suffisent, on pourra laisser le GPU d’entraînement éteint.

[Télécharger le notebook et ses données]({{ '/assets/justgeek-qlora.ipynb' | relative_url }})

---

**Chapitres** · 1 · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})
