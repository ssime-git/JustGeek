---
layout: post
title: "Pourquoi mon assistant a-t-il ajouté un deuxième réveil ?"
description: "1/7 · Deux clics pour voir un modèle apprendre, puis se tromper avec davantage de conviction."
categories: [IA, LLMOps]
tags: [fine-tuning, qlora, python]
permalink: /fine-tuning/1/
---

**Fine-tuning à petit budget** · 1 · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})

Il est 23 h 48. Tu viens de poser ton téléphone sur la table de nuit. Tu as un train demain matin et, comme tous les gens parfaitement organisés, tu vérifies pour la troisième fois que tu as bien mis ton réveil.

> « Mon réveil est déjà réglé pour sept heures ? »
>
> « C’est fait, j’ai ajouté une alarme à 7 h. »

Tu rouvres les yeux.

Il y a quelque chose de fascinant dans cette réponse. L’assistant a reconnu l’heure, compris qu’on parlait d’un réveil et produit une phrase impeccable. Il a aussi fait la seule chose que tu ne lui avais pas demandée.

Supposons que tu développes cet assistant. Un collègue te propose de lui montrer une centaine de demandes avec, à chaque fois, la bonne réponse. « On pourrait le *fine-tuner*. »

D’accord. **Mais qu’est-ce qui changerait dans le modèle entre ce soir et demain matin ?** Et comment savoir si, en corrigeant ton réveil, on ne va pas casser le mien ?

## Deux boutons derrière une phrase

Imagine que tu doives fabriquer la première version de l’application avec seulement deux boutons. Le premier ouvre la liste des alarmes. Le second en crée une.

À ta place, sur lequel appuierais-tu en lisant chacune de ces phrases ?

| | Demande |
|---|---|
| A | Mon réveil est déjà réglé pour sept heures ? |
| B | Tu peux me réveiller à sept heures ? |
| C | Réveille-moi à sept heures. |

<details><summary>Comparer avec mon choix</summary><p>Pour A, j’ouvre la liste. Une réponse comme « Oui, pour 7 h » suffit. Pour B et C, je prépare une nouvelle alarme. Si je réponds juste « Oui, je peux » à la demande B, je risque de te faire rater ton train.</p></details>

Tu viens de faire de la **classification d’intentions**. Derrière la forme de chaque phrase, tu as identifié ce que la personne cherche à obtenir. Le nom qu’on donne à cette intention s’appelle une *étiquette*. On va écrire `alarm_query` pour consulter et `alarm_set` pour créer.

Pourquoi s’embêter avec ces noms anglais ? Parce qu’on peut maintenant écrire un test de quelques lignes pour vérifier le comportement de l’assistant. On peut même le faire sans connecter un seul réveil.

~~~python
attendu = ["alarm_query", "alarm_set", "alarm_set"]
predictions = ["alarm_set", "alarm_set", "alarm_set"]

for lettre, cible, choix in zip("ABC", attendu, predictions):
    if choix != cible:
        print(f"{lettre} : attendu {cible}, reçu {choix}")
~~~

Ce petit programme signale A. Remplace la première prédiction par `"alarm_query"` et relance-le. Le programme se tait. On a réparé notre liste de réponses.

Reste une question nettement plus intéressante. **Comment faire pour que la correction serve aussi à une phrase que personne n’a encore écrite ?**

## Donnons au modèle un seul indice

Pour voir le mécanisme à l’œuvre, construisons un modèle volontairement myope. Il voit uniquement la ponctuation. Si la phrase finit par un point d’interrogation, il reçoit le nombre 1. Sinon, il reçoit 0.

Je te l’accorde, c’est un drôle de choix pour un assistant vocal. Mais dans quelques secondes, tu pourras expliquer chacune de ses erreurs.

Au départ, ce modèle attribue une probabilité de 73 % à « créer » pour chaque phrase. Il choisit toujours le côté le plus probable. Le trait au milieu de chaque barre marque la frontière de décision, à 50 %.

**Fais-lui étudier la phrase A deux fois.** Avant le deuxième clic, essaie de prédire laquelle des deux autres phrases changera de côté.

{% include reveil.html %}

Tu as peut-être eu envie de cliquer encore. C’est tentant. À chaque clic, le modèle s’améliore sur l’exemple qu’on lui donne.

Regarde pourtant la phrase B. Pour toi, « Tu peux me réveiller ? » est une manière polie de donner une consigne. Pour notre modèle, A et B sont le même nombre. Dans les deux cas, il reçoit **1**.

Même avec un million d’exemples, il ne pourra jamais donner deux réponses différentes à ces deux phrases tant qu’il ne voit que cet indice.

## Ouvrons le capot, un calcul à la fois

Le curseur invisible que tu viens de déplacer s’appelle un **poids**. C’est un nombre qui détermine l’influence d’un indice sur la décision. Dans notre expérience, on l’a initialisé à zéro. Voici tout le calcul du score de création pour A.

~~~python
poids = 0.0
question = 1
score = 1 + poids * question
~~~

Le 1 de départ donne au modèle sa préférence pour « créer ». On le laisse fixe. Pour C, `question` vaut zéro. Tu peux donc changer le poids autant que tu veux, le score de C restera égal à 1.

Un score peut être négatif ou dépasser 1. Pour le lire comme une probabilité, on lui applique une fonction appelée **sigmoïde**. Elle transforme zéro en 50 %, un nombre positif en plus de 50 % et un nombre négatif en moins de 50 %.

Voici de quoi reproduire les deux clics avec Python, sans rien installer.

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

| Étape | Poids | Probabilité de créer pour A et B |
|---|---:|---:|
| Départ | 0,00 | 73 % |
| Première correction | −0,73 | 57 % |
| Deuxième correction | −1,30 | 43 % |

La dernière ligne du programme mérite qu’on s’y arrête. Au premier tour, le modèle donne environ 0,73 à « créer ». La bonne réponse vaut 0. On soustrait donc 0,73 au poids. Au tour suivant, il donne encore trop d’importance à « créer », mais l’écart a diminué. La correction est plus petite.

<details><summary>Pourquoi peut-on soustraire cet écart ?</summary><p>On mesure la pénalité d’une prédiction avec une fonction de perte. Ici, on utilise l’entropie croisée binaire. Quand la cible vaut 0, la perte vaut −ln(1 − p). Plus p s’approche de 1, plus la pénalité augmente.</p><p>Le gradient indique comment cette perte varie quand on modifie le poids. Pour cette fonction et cette sigmoïde, il vaut <code>(p − cible) × question</code>. On avance dans le sens qui réduit la perte. La taille du pas, appelée taux d’apprentissage, vaut 1 dans notre démo pour rendre les changements visibles.</p></details>

**À toi de modifier l’expérience.** Repars de zéro et remplace `cible = 0` par `cible = 1` pour enseigner B. Dans quel sens le poids va-t-il bouger ? Ensuite, invente une quatrième phrase qui mettra ce modèle en défaut.

<details><summary>Vérifier mon raisonnement</summary><p>Le premier écart vaut environ 0,73 − 1, soit −0,27. En soustrayant ce nombre, le poids monte à +0,27. Le modèle privilégie encore davantage la création. Pour le piéger, essaie « Dis-moi à quelle heure sonne mon réveil. » Sans point d’interrogation, il choisira toujours de créer. Un indice comme « dis-moi » pourrait cette fois l’aider.</p></details>

## Où commence le fine-tuning ?

On vient d’entraîner un minuscule classifieur en partant de zéro. Pour faire du **fine-tuning**, on reprend un modèle qui a déjà appris sur d’autres textes et on poursuit son apprentissage avec des exemples choisis pour une tâche précise.

Prenons Qwen, le modèle de langage que nous utiliserons dans la suite. Il a déjà rencontré des formulations variées pendant son entraînement. Il peut exploiter des indices comme « déjà », l’ordre des mots ou le contexte d’une demande polie. Il reste à vérifier s’il sait les associer aux six étiquettes de notre application.

Qwen écrit sa réponse morceau par morceau. Chaque morceau s’appelle un *token*. Pendant l’entraînement, on lui montre la demande et le début de la réponse attendue. À chaque position, on mesure la probabilité qu’il donnait au prochain morceau correct. Une faible probabilité entraîne une forte pénalité.

On retrouve alors le geste de tout à l’heure. On calcule dans quel sens modifier les paramètres pour réduire cette pénalité. Avec des millions de nombres à ajuster, c’est le logiciel qui calcule les gradients.

Et c’est là que la facture commence à nous intéresser. Pour ajuster les poids, il faut garder en mémoire ces gradients et des valeurs intermédiaires. Dans le chapitre 4, on verra comment laisser les poids d’origine tranquilles et apprendre une petite correction à côté. C’est l’idée de LoRA.

## Demain matin, quelle expérience lancer en premier ?

J’essaierais d’abord d’ajouter ces deux exemples à la consigne envoyée à Qwen.

~~~text
Mon réveil est déjà réglé pour sept heures ? → alarm_query
Tu peux me réveiller à sept heures ? → alarm_set

Est-ce que tu pourrais me tirer du lit à six heures demain ? →
~~~

Cette consigne, qu’on appelle aussi un *prompt*, donne des exemples au modèle pour la requête en cours. Retire-les et démarre une conversation vierge. Les poids sont restés identiques. Avec le fine-tuning, la correction est enregistrée dans les paramètres entraînés. On peut la réutiliser en les rechargeant.

Il reste un piège. Supposons que Qwen renvoie parfaitement `alarm_query`. **Sait-il pour autant si ton réveil est réglé ?** Pour le vérifier, l’application doit lire les alarmes du téléphone. Entraîner un modèle sur les réveils d’hier ne lui apprendra jamais que tu viens de couper celui de demain.

Pour le prochain chapitre, écris trois demandes inédites. Garde-en une formulée comme une question polie. Note la réponse attendue avant de les essayer. On va d’abord mesurer ce que Qwen sait faire avec une simple consigne, puis regarder ce que changent quelques exemples.

Et si ça suffit, on aura peut-être économisé tout un entraînement.

[Télécharger le notebook et ses données]({{ '/assets/justgeek-qlora.ipynb' | relative_url }})

---

**Chapitres** · 1 · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})
