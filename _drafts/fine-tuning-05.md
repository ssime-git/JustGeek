---
layout: post
title: "Entraîner Qwen avec un budget de 40 centimes"
description: "5/7 · Fixe une limite de calcul et vérifie ce que le modèle apprend."
categories: [IA, LLMOps]
tags: [fine-tuning, qlora, python]
permalink: /fine-tuning/5/
---

**Fine-tuning à petit budget** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · 5 · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})

[Télécharger le notebook et ses données]({{ '/assets/justgeek-qlora.ipynb' | relative_url }})

Une heure sur une T4 Small à 0,40 $/h donne un budget de 40 centimes de dollar. C’est une enveloppe pour l’ensemble de la session, chargement et évaluation compris. On ignore encore si elle suffira. Vérifie le [tarif de Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-pricing) et fixe un délai maximal côté fournisseur. Sur [Colab gratuit](https://research.google.com/colaboratory/faq.html), le GPU peut manquer.

## Que coûtent dix minutes d’attente ?

Compte une session par lancement de GPU. Si deux personnes partagent une même session, compte-la une seule fois. Si tu relances un essai, ajoute une session ou additionne les minutes réellement facturées.

{% include qlora-lab.html mode="cost" %}

**Défi.** Passe de 45 à 55 minutes avec les autres réglages par défaut. Sur 30 sessions, les dix minutes supplémentaires représentent cinq heures de GPU, soit 2 $ de plus. Prépare les données avant d’allumer le GPU lorsque la plateforme le permet.

## Inspecte la première réponse avant de lancer les calculs

Avec 480 exemples, deux par lot et huit lots accumulés, une passe représente 30 mises à jour sur un GPU. On commence petit. La première vérification consiste à décoder les tokens sur lesquels le modèle sera évalué pendant l’entraînement.

~~~python
from trl import SFTConfig, SFTTrainer
import time
args = SFTConfig(output_dir="essai", max_length=256, num_train_epochs=1,
    per_device_train_batch_size=2, gradient_accumulation_steps=8,
    learning_rate=2e-4, fp16=True, bf16=False, completion_only_loss=True,
    gradient_checkpointing=True, report_to="none", logging_steps=5,
    save_strategy="no", seed=42)
trainer = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok)
lot = next(iter(trainer.get_train_dataloader()))
cible = lot["labels"][0]
print(tok.decode(cible[cible != -100].tolist()))
~~~

Tu dois reconnaître une étiquette, éventuellement suivie d’un marqueur de fin. Si tu vois la consigne entière, arrête-toi et vérifie le [format des données TRL](https://huggingface.co/docs/trl/v0.23.1/en/sft_trainer).

~~~python
torch.cuda.reset_peak_memory_stats()
debut = time.perf_counter()
trainer.train()
torch.cuda.synchronize()
secondes = time.perf_counter()-debut
pic = torch.cuda.max_memory_allocated()/2**30
print(round(secondes,1), "secondes", round(pic,2), "Gio alloués par PyTorch")
model.save_pretrained("adaptateur")
tok.save_pretrained("adaptateur")
model.config.use_cache = True
~~~

## Si la mémoire déborde

Passe à un exemple par lot et accumule seize lots. Tu gardes seize exemples par mise à jour. Redémarre le notebook pour libérer la mémoire avant le nouvel essai. Si tu raccourcis les séquences, refais le contrôle du chapitre 3 pour éviter de couper la réponse.

Note le temps **facturé** séparément. Le chronomètre ci-dessus mesure uniquement l’entraînement. Pense à récupérer tes fichiers avant de fermer une session éphémère.

---

**Chapitres** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · 5 · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})
