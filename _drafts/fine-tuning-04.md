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

Prends une matrice de 1 024 lignes et 1 024 colonnes. Modifier tous ses coefficients demande d’ajuster 1 048 576 nombres. Avec LoRA de rang 8, tu ajustes deux petites matrices de tailles 1 024 × 8 et 8 × 1 024. Cela fait 16 384 nombres, soit **64 fois moins** pour cette couche.

## À quel rang perds-tu tout le bénéfice ?

Avant de déplacer le curseur, essaie de deviner le rang pour lequel les deux matrices contiennent ensemble autant de nombres que la couche de départ. Chaque cran double le rang.

{% include qlora-lab.html mode="rank" %}

Pour une couche de dimensions *m* × *n*, compare *m × n* à *r × (m + n)*. Dans notre carré de côté 1 024, les deux expressions sont égales à **r = 512**. Pour une projection rectangulaire, le seuil change.

## Deux économies différentes

La quantification réduit la place occupée par les poids du modèle de base. LoRA réduit le nombre de paramètres qu’on optimise. QLoRA combine les deux. Pendant le calcul, la couche additionne sa sortie habituelle et la correction apprise.

~~~text
entrée ──┬── poids gelés quantifiés ─────────┬── somme → sortie
         └── matrice A → matrice B → échelle ┘
~~~

Le facteur 64 concerne notre exemple. Ta mémoire GPU héberge aussi les résultats intermédiaires, les gradients et les états de l’optimiseur. Compter les paramètres ne suffit donc pas pour dimensionner une machine.

## Où passe la précision ?

Imagine une règle graduée entre −1 et +1. Pour stocker un poids, tu retiens le numéro de la graduation la plus proche. Avec quatre bits, tu disposes de seize numéros. Déplace le poids très lentement. Le carré reste immobile puis saute à la graduation suivante.

{% include qlora-lab.html mode="bits" %}

**Essaie avec 0,37.** Sur cette grille à quatre bits, le poids devient environ 0,3333. L’erreur vaut donc environ 0,0367. Essaie ensuite avec 1. Même avec deux bits, la borne est représentée exactement.

Cette démo utilise une grille uniforme pour rendre l’arrondi visible. Le [NF4 utilisé dans QLoRA](https://arxiv.org/abs/2305.14314) emploie des niveaux non uniformes adaptés à une distribution normale, avec une échelle par bloc. La démo ne prédit donc pas l’erreur réelle de Qwen.

~~~python
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
model.config.use_cache = False
model = prepare_model_for_kbit_training(model)
config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                    target_modules=["q_proj","v_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, config)
model.print_trainable_parameters()
assert all("lora_" in n for n,p in model.named_parameters() if p.requires_grad)
~~~

## Pourquoi ces deux projections ?

Dans l’attention, la requête aide à choisir où regarder et la valeur apporte l’information à récupérer. On limite le premier essai à ces deux projections pour garder une expérience simple. [Le guide PEFT](https://huggingface.co/docs/peft/developer_guides/quantization) décrit aussi une adaptation de toutes les couches linéaires.

**À toi.** Prédis l’effet d’un passage du rang 8 au rang 16. Le nombre de paramètres LoRA double à couches identiques. La qualité, elle, reste à mesurer.

---

**Chapitres** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · 4 · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})
