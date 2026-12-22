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

Au chapitre précédent, on a vu un assistant ajouter un deuxième réveil parce qu’il avait pris une question pour une consigne. Avant de modifier ses poids, on va vérifier ce qu’il sait déjà faire avec une simple consigne.

## Écris la règle avant de regarder le score

On a six étiquettes : `alarm_set`, `alarm_query`, `calendar_set`, `calendar_query`, `calendar_remove`, `datetime_query`. On accepte les espaces en début et en fin de réponse. Tout le reste doit correspondre exactement à l’une des six.

Cette règle compte plus qu’elle n’en a l’air. Si tu rectifies à la main une réponse comme « Bien sûr, je vais ajouter ce rendez-vous », tu mesures ton talent de correcteur, pas celui du modèle. Une sortie qui ne ressemble à aucune étiquette compte comme une erreur, point.

On utilise **Qwen2.5-0.5B-Instruct**, un petit modèle de 0,5 milliard de paramètres distribué sous licence Apache 2.0. Le mot *Instruct* compte : ce modèle a été entraîné à suivre une consigne, ce qui n’est pas le cas de toute sa famille.

~~~python
import torch, json
from transformers import AutoTokenizer, AutoModelForCausalLM
from huggingface_hub import model_info
assert torch.cuda.is_available(), "Active un GPU CUDA"
base = "Qwen/Qwen2.5-0.5B-Instruct"
revision = model_info(base).sha
tok = AutoTokenizer.from_pretrained(base, revision=revision)
model = AutoModelForCausalLM.from_pretrained(base, revision=revision,
                                             dtype=torch.bfloat16).cuda()
train, dev, test = [jeux[k] for k in ("train", "dev", "test")]
CLASSES = ["alarm_set", "alarm_query", "calendar_set", "calendar_query",
           "calendar_remove", "datetime_query"]
labels = sorted({x["completion"] for x in train})
~~~

Le paramètre `revision` fige la version du modèle. On y reviendra au dernier chapitre, quand il faudra retrouver ce que tu as entraîné.

## Demande-lui d’abord sans aucun exemple

Une consigne a deux parties. Le message système fixe le rôle : « Tu es un classifieur. Réponds par un seul mot parmi la liste. » Le message utilisateur donne la liste, la demande et la consigne de format.

~~~python
CONSIGNE = "Tu es un classifieur. Reponds par un seul mot parmi la liste."
def message(x):
    demande = x["prompt"].split("Demande : ")[1].split("\nClasse :")[0]
    return ("Classe : " + ", ".join(CLASSES) + f"\nDemande : {demande}"
            + "\nReponds uniquement par le nom exact de la classe.")
@torch.inference_mode()
def predire(x):
    model.eval()
    texte = tok.apply_chat_template(
        [{"role":"system","content":CONSIGNE},
         {"role":"user","content":message(x)}],
        tokenize=False, add_generation_prompt=True)
    entree = tok(texte, return_tensors="pt").to("cuda")
    sortie = model.generate(**entree, max_new_tokens=8, do_sample=False,
                            pad_token_id=tok.eos_token_id)
    return tok.decode(sortie[0, entree.input_ids.shape[1]:],
                      skip_special_tokens=True).strip()
~~~

Sur les 72 exemples de validation, le modèle donne la bonne étiquette **40 fois sur 72, soit 56 %**. Ce n’est pas le hasard (17 %), mais ce n’est pas utilisable.

Regarde où il se trompe. Les confusions ne sont pas réparties au hasard : il répond souvent `alarm_set` alors qu’on attendait `alarm_query`, et `calendar_set` au lieu de `calendar_query`. Autrement dit, il penche vers « créer » alors qu’on demande « consulter ». Le même penchant que notre modèle à un poids du chapitre 1.

## Ajoute un exemple par intention

On glisse maintenant une conversation à trous dans la requête : un échange utilisateur / assistant par étiquette, puis la demande à classer.

~~~python
exemples = [next(x for x in train if x["completion"] == y) for y in CLASSES]
def conversation(x, avec_exemples=True):
    messages = [{"role":"system","content":CONSIGNE}]
    if avec_exemples:
        for e in exemples:
            messages += [{"role":"user","content":message(e)},
                         {"role":"assistant","content":e["completion"]}]
    return messages + [{"role":"user","content":message(x)}]
~~~

Avec les six exemples, la validation monte à **46 bonnes réponses sur 72, soit 64 %**.

Huit points de mieux. Regarde maintenant ce qui se passe avec seulement deux exemples, `alarm_set` et `alarm_query` : la validation **descend à 47 %**, et le modèle répond `calendar_set` **36 fois sur 72** — une classe qu’on ne lui a jamais montrée dans la consigne. Les exemples ne se contentent pas d’aider : ils orientent la réponse. Il faut en donner un par intention, sinon le modèle part ailleurs.

## Ce que coûtent ces exemples

Chaque requête répète les six démonstrations. On mesure la longueur de la requête avec le tokenizer, l’outil qui découpe le texte en morceaux lus par le modèle.

~~~python
for n in (0, 2, 6):
    e = exemples[:n]
    msgs = [{"role":"system","content":CONSIGNE}]
    for r in e:
        msgs += [{"role":"user","content":message(r)},
                 {"role":"assistant","content":r["completion"]}]
    msgs.append({"role":"user","content":message(dev[0])})
    texte = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    print(n, len(tok(texte, add_special_tokens=False)["input_ids"]))
~~~

| Exemples dans la requête | Tokens envoyés | Validation |
|---|---:|---:|
| 0 | 87 | 56 % |
| 2 (deux classes seulement) | 211 | 47 % |
| 6 (une par classe) | 464 | 64 % |

Avec six exemples, chaque requête envoie **5,3 fois plus de texte** qu’une requête sans exemple, et tous ces tokens se paient à chaque appel. Pour un gain de huit points, ce n’est pas forcément un bon échange.

Deux remarques pour ton propre essai. La liste des classes est écrite en clair, dans l’ordre utilisé pendant les mesures : changer cet ordre fait bouger le score de quelques points. Et le notebook garde ces trois mesures de côté. On les comparera à un modèle entraîné, sur les mêmes demandes.

{% include atelier-consigne.html %}

Avant de lancer quoi que ce soit, il reste une étape moins amusante : préparer des données propres. C’est le sujet du prochain chapitre. Si un même exemple se retrouve dans l’apprentissage et dans le test, le score montera sans que le modèle ait rien appris.

---

**Chapitres** · [1]({{ '/fine-tuning/1/' | relative_url }}) · 2 · [3]({{ '/fine-tuning/3/' | relative_url }}) · [4]({{ '/fine-tuning/4/' | relative_url }}) · [5]({{ '/fine-tuning/5/' | relative_url }}) · [6]({{ '/fine-tuning/6/' | relative_url }}) · [7]({{ '/fine-tuning/7/' | relative_url }})
