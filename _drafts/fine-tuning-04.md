---
layout: post
title: "Que reste-t-il à entraîner en 4 bits ?"
description: "4/7 · Calcule à la main ce que LoRA économise, puis vérifie sur le modèle."
categories: [IA, LLMOps]
tags: [fine-tuning, qlora, python]
permalink: /fine-tuning/4/
---

**Fine-tuning à petit budget** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · 4 · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})

[Télécharger le notebook et ses données]({{ '/assets/justgeek-qlora.ipynb' | relative_url }})

Au chapitre 2, on a vu que le modèle ne se trompe pas au hasard : il penche vers « créer » quand on demande « consulter ». Pour corriger ce penchant sans réécrire tout le modèle, il faut décider ce qu’on va réellement ajuster. C’est tout l’objet de ce chapitre.

## Modifier toute une matrice, ou seulement une petite correction

Prends une matrice de 1 024 lignes et 1 024 colonnes. La modifier entièrement, c’est ajuster 1 048 576 nombres. Avec LoRA de rang 8, tu ajustes deux petites matrices de tailles 1 024 × 8 et 8 × 1 024. Ensemble, elles totalisent 16 384 nombres, soit **64 fois moins** pour cette couche.

L’idée de **LoRA** est là : on laisse les poids d’origine tranquilles et on apprend une petite correction qui s’ajoute à leur sortie. Le mot *LoRA* vient de *Low-Rank Adaptation*, adaptation de rang faible. Le *rang* règle la taille de cette correction : plus il est grand, plus tu ajustes de nombres.

## À quel rang perds-tu tout le bénéfice ?

Avant de déplacer le curseur, essaie de deviner le rang pour lequel les deux petites matrices contiennent ensemble autant de nombres que la couche de départ. Chaque cran double le rang.

{% include qlora-lab.html mode="rank" %}

Pour une couche de dimensions *m* × *n*, compare *m × n* à *r × (m + n)*. Dans notre carré de côté 1 024, les deux expressions sont égales à **r = 512**. Au-delà, la correction pèse plus lourd que la couche qu’elle adapte : autant entraîner la couche entière. Pour une projection rectangulaire, le seuil change.

## Deux économies différentes

Deux leviers se ressemblent et ne font pas la même chose.

La **quantification** réduit la place occupée par les poids du modèle de base : on stocke chaque poids sur moins de bits. **LoRA** réduit le nombre de paramètres qu’on optimise. **QLoRA** combine les deux : base quantifiée sur 4 bits, plus une petite correction LoRA entraînable. Pendant le calcul, la couche additionne sa sortie habituelle et la correction apprise.

~~~text
entrée ──┬── poids gelés quantifiés (4 bits) ──┬── somme → sortie
         └── matrice A → matrice B → échelle ──┘
~~~

Le facteur 64 concerne notre exemple. Ta mémoire GPU héberge aussi les résultats intermédiaires, les gradients et l’état de l’optimiseur. Compter les paramètres ne suffit donc pas pour dimensionner une machine : il faudra mesurer à l’entraînement.

## Où passe la précision ?

Imagine une règle graduée entre −1 et +1. Pour stocker un poids, tu retiens le numéro de la graduation la plus proche. Avec quatre bits, tu disposes de seize numéros. Déplace le poids très lentement : le carré reste immobile puis saute d’un cran.

{% include qlora-lab.html mode="bits" %}

**Essaie avec 0,37.** Sur cette grille à quatre bits, le poids devient environ 0,3333. L’erreur vaut donc environ 0,0367. Essaie ensuite avec 1 : même avec deux bits, la borne est représentée exactement.

Cette démo utilise une grille régulière pour rendre l’arrondi visible. Le [NF4 utilisé dans QLoRA](https://arxiv.org/abs/2305.14314) emploie des niveaux non uniformes, adaptés à une distribution normale, avec une échelle par bloc. La démo ne prédit donc pas l’erreur réelle de Qwen ; elle montre seulement qu’un poids stocké n’est jamais exactement le poids calculé.

## Prépare le modèle que nous allons entraîner

~~~python
from peft import LoraConfig, get_peft_model
model.config.use_cache = False
config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                    target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, config)
model.print_trainable_parameters()
assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
~~~

La ligne qui compte est la dernière : tous les paramètres entraînés portent le préfixe `lora_`. Tout le reste du modèle est gelé. Sur Qwen2.5-0.5B, cette configuration affiche **540 672 paramètres entraînables**, soit **0,11 %** des 494 millions de paramètres. La correction tient dans environ **2,1 Mo**, là où le modèle de base pèse près d’un gigaoctet.

## La variante 4 bits, mesurée

Pour tenir dans moins de mémoire, on peut charger le modèle de base quantifié sur 4 bits avant d’y poser le même adaptateur. C’est le QLoRA. Sur la même machine, il passe le pic mémoire de **3,75 Gio à 2,77 Gio**, au prix de trois points sur la validation (88,9 % au lieu de 91,7 %).

~~~python
from transformers import BitsAndBytesConfig
from peft import prepare_model_for_kbit_training
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.bfloat16)
base_4b = AutoModelForCausalLM.from_pretrained(base, revision=revision,
                                               quantization_config=quant,
                                               device_map={"": 0})
base_4b = prepare_model_for_kbit_training(base_4b)
model_4b = get_peft_model(base_4b, config)
~~~

Un point contre-intuitif, mesuré lui aussi : sur ce petit modèle, la base quantifiée **sans entraînement** tombe à 15 % sur le test, contre 40 % en demi-précision. La quantification coûte cher ici. Vérifie toujours avant de choisir.

## Pourquoi ces deux projections ?

`q_proj` et `v_proj` sont deux projections du mécanisme d’attention. La requête (*query*) aide le modèle à choisir où regarder dans la phrase ; la valeur (*value*) apporte l’information qu’il récupère ensuite. On limite le premier essai à ces deux projections pour garder l’expérience simple et rapide. [Le guide PEFT](https://huggingface.co/docs/peft/developer_guides/quantization) décrit aussi comment adapter toutes les couches linéaires d’un modèle.

**À toi.** Prédis l’effet d’un passage du rang 8 au rang 16. Le nombre de paramètres LoRA double à couches identiques. La qualité, elle, reste à mesurer : c’est le prochain chapitre.

---

**Chapitres** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · 4 · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})
