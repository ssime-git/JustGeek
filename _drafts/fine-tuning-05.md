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

On a les données propres, la correction LoRA préparée. Reste à lancer l’entraînement sans laisser la facture s’envoler. Une heure sur une petite carte à 0,40 $/h donne un budget de 40 centimes, pour l’ensemble de la session, chargement et évaluation compris. Est-ce que ça suffira ?

## Que coûtent dix minutes d’attente ?

Le GPU se paie au temps, pas au progrès. Une session compte à partir du moment où le GPU est allumé, même si le modèle charge ses poids ou attend que tu corriges une faute de frappe.

{% include qlora-lab.html mode="cost" %}

**Défi.** Passe de 45 à 55 minutes avec les autres réglages par défaut. Sur 30 sessions, ces dix minutes supplémentaires représentent cinq heures de GPU, soit 2 $ de plus. Prépare les données avant d’allumer la carte, lorsque la plateforme le permet.

## Vérifie ce que le modèle va apprendre

Avec 480 exemples, par lots de 8, une passe représente 60 mises à jour sur le GPU. On commence petit. La première vérification est de regarder **ce que la fonction de perte va lire** : la réponse attendue seule, pas la question.

~~~python
def encoder(x):
    debut = tok.apply_chat_template(conversation(x, False), tokenize=False,
                                    add_generation_prompt=True)
    fin = x["completion"] + tok.eos_token
    p = tok(debut, add_special_tokens=False)["input_ids"]
    c = tok(fin, add_special_tokens=False)["input_ids"]
    return p + c, [-100] * len(p) + c

ids, cibles = encoder(train[0])
print(tok.decode([t for t in cibles if t != -100]))
~~~

La liste `cibles` place `-100` sur les positions de la question : PyTorch ignore ces positions dans le calcul de l’erreur. Tu dois voir imprimée **une étiquette seule**, suivie du marqueur de fin. Si tu vois la consigne entière, la séparation n’a pas été faite.

## Lance l’entraînement

~~~python
import time, torch
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
for epoch in range(1, 4):
    model.train(); total = 0
    ordre = torch.randperm(len(train)).tolist()
    for i in range(0, len(ordre), 8):
        lot = [train[j] for j in ordre[i:i+8]]
        entra = [encoder(x) for x in lot]
        L = max(len(a) for a, _ in entra)
        I = torch.tensor([a + [tok.pad_token_id] * (L - len(a)) for a, _ in entra]).cuda()
        A = (I != tok.pad_token_id).long()
        Y = torch.tensor([b + [-100] * (L - len(b)) for _, b in entra]).cuda()
        sortie = model(input_ids=I, attention_mask=A, labels=Y)
        sortie.loss.backward(); opt.step(); opt.zero_grad()
        total += sortie.loss.item()
    print(epoch, round(total / (len(ordre) / 8), 3))
torch.cuda.synchronize()
secondes = time.perf_counter() - t0
pic = torch.cuda.max_memory_allocated() / 2**30
print(round(secondes, 1), "secondes", round(pic, 2), "Gio alloués par PyTorch")
model.save_pretrained("adaptateur")
~~~

Sur une RTX 3070 Ti, cette boucle a réellement tourné en **21 secondes** pour trois passes sur 480 exemples, avec un pic mémoire de **3,75 Gio** alloués par PyTorch. En QLoRA 4 bits, le même entraînement prend 44,7 secondes et 2,77 Gio, pour 88,7 % sur le test au lieu de 90,7 %.

Ces chiffres dépendent de la carte, des versions et de la longueur des exemples. Chronomètre ton propre essai avant de promettre un budget à quelqu’un.

## Si la mémoire déborde

Passe à 4 exemples par lot et garde le même nombre d’exemples par mise à jour. Redémarre le notebook pour libérer la mémoire avant de réessayer. Si tu raccourcis les séquences, refais le contrôle du chapitre 3 pour ne pas couper la réponse.

Note le temps **facturé** séparément du chronomètre ci-dessus, qui ne mesure que l’entraînement. Et récupère tes fichiers avant de fermer une session éphémère : la carte disparaît, pas la facture.

## Fais-le à la main, dans cette page

Qwen a besoin d’une carte graphique pour apprendre, mais la mécanique tient en trois idées : des poids qui partent de zéro, une erreur mesurée sur la bonne réponse, une correction appliquée dans le sens opposé. Le classifieur ci-dessous fait exactement cela sur les 480 mêmes phrases, en quelques centièmes de seconde dans ton navigateur, sans connexion.

{% include atelier-entrainement.html %}

**À essayer.**

- Garde les 480 phrases et passe de 1 à 20 passes : la perte tombe de 0,99 à 0,03, pendant que l’exactitude sur les 72 phrases de validation reste entre 78 et 79 %. La perte mesure le confort sur les phrases déjà vues, pas la capacité à classer les suivantes.
- Passe à 30 phrases : l’exactitude tombe à 53 % après 20 passes, et 43 % après une seule. Beaucoup de passes ne remplacent pas les exemples qui manquent.
- Passe le pas à 0,50 : les poids bougent plus vite mais oscillent, l’exactitude finit à 76 %. Avec 0,05, il faut 20 passes pour approcher 79 %.

Le modèle a vu 1 440 exemples (480 fois trois passes). A-t-il vraiment mieux classé, ou juste appris à répondre plus court ? On le mesure au chapitre suivant.

---

**Chapitres** · [1]({{ '/fine-tuning/1/' | relative_url }}) · [2]({{ '/fine-tuning/2/' | relative_url }}) · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · 5 · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})
