---
layout: post
title: "Combien vaut une bonne consigne ?"
description: "2/7 · Mesure ce que Qwen sait déjà faire avant de modifier ses poids."
categories: [IA, LLMOps]
tags: [fine-tuning, qlora, python]
permalink: /fine-tuning/2/
---

**Fine-tuning à petit budget** · [1]({{ '/fine-tuning/1/' | relative_url }}) · 2 · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})

[Télécharger le notebook et ses données]({{ '/assets/justgeek-qlora.ipynb' | relative_url }})

Le modèle répond « Bien sûr, je vais ajouter ce rendez-vous ». Ton programme attendait `calendar_set`. Pour un humain, l’intention est limpide. Pour le programme, cette réponse est inutilisable.

## Fixe la règle avant de regarder le score

On accepte les espaces en début et en fin de réponse. Tout le reste doit correspondre exactement à l’une des six étiquettes. Si tu corriges les phrases du modèle à la main, tu mesures aussi ton talent de correcteur.

Le notebook prépare les fichiers intégrés. Dans ton propre projet, conserve le même découpage entre entraînement, validation et test.

~~~python
import torch, json, random
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from huggingface_hub import model_info
assert torch.cuda.is_available(), "Active un GPU CUDA"
random.seed(42)
torch.manual_seed(42)
base = "Qwen/Qwen2.5-1.5B-Instruct"
revision = model_info(base).sha
tok = AutoTokenizer.from_pretrained(base, revision=revision)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_compute_dtype=torch.float16)
def charger():
    return AutoModelForCausalLM.from_pretrained(
        base, revision=revision, quantization_config=quant, device_map={"": 0})
model = charger()
train, dev, test = [jeux[k] for k in ("train", "dev", "test")]
labels = sorted({x["completion"] for x in train})
exemples = [next(x for x in train if x["completion"] == y) for y in labels]
def messages(x, few=False):
    historique = []
    if few:
        for e in exemples:
            historique.extend([{"role":"user","content":e["prompt"]},
                               {"role":"assistant","content":e["completion"]}])
    return historique + [{"role":"user","content":x["prompt"]}]
@torch.inference_mode()
def predire(x, few=False):
    model.eval()
    texte = tok.apply_chat_template(messages(x, few), tokenize=False,
                                    add_generation_prompt=True)
    inputs = tok(texte, return_tensors="pt", add_special_tokens=False).to("cuda")
    sortie = model.generate(**inputs, max_new_tokens=12, do_sample=False,
                            pad_token_id=tok.eos_token_id)
    return tok.decode(sortie[0, inputs.input_ids.shape[1]:],
                      skip_special_tokens=True).strip()
def comparer(lignes):
    return {nom:[predire(x, mode) for x in lignes]
            for nom, mode in [("simple",False), ("six exemples",True)]}
refs = comparer(dev)
for i in range(5):
    print(dev[i]["completion"], refs["simple"][i], refs["six exemples"][i])
~~~

## Le prix des exemples

Chaque requête répète les six démonstrations. Mesure la longueur des deux entrées avec le tokenizer, l’outil qui découpe le texte en unités lues par le modèle.

~~~python
for mode in (False, True):
    print(len(tok.apply_chat_template(messages(dev[0], mode),
                                      tokenize=True, add_generation_prompt=True)))
~~~

Note un cas où les exemples changent la réponse. Si le résultat est déjà satisfaisant, le coût des requêtes longues devient une raison possible d’essayer un adaptateur. Il faudra encore mesurer si cette économie rembourse l’entraînement.

---

**Chapitres** · [1]({{ '/fine-tuning/1/' | relative_url }}) · 2 · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})
