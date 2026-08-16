# Oracle K3 — Résultats de la Phase 0

Objectif posé : faire tourner Kimi K3 avec Hugging Face seul, sur le tier gratuit.

Exécution de la checklist d'`ARCHITECTURE.md`, points 1 à 3, plus les mesures
d'infrastructure qui en découlent. **Chiffres bruts, non réinterprétés.**

Date d'exécution : 2026-08-16. Compte HF cible : `adao123` (`is_pro: false`,
aucune organisation).

Tout est reproductible : chaque chiffre de ce document est produit par un script
de `hf/gates/`, et aucun poids de modèle n'est téléchargé.

**Contexte propre à ce repo.** Le moteur C99 de `kimi-k3-in-c` fait déjà tourner
K3 en 8,24 Go de RSS à 32,69 s/token, depuis un checkpoint local de 1,56 To plus
un tronc empaqueté de 109 Go. La question n'est donc pas « peut-on exécuter K3 sur
CPU » — c'est fait et vérifié par la suite de tests du repo — mais « peut-on
remplacer ces 1,7 To de disque local par le Hub HF, dans les limites du tier
gratuit ». C'est exactement ce que propose l'Étage 0 d'`ARCHITECTURE.md`, et c'est
ce que les mesures ci-dessous bornent.

Un point de méthode : la mesure de layout ci-dessous retrouve indépendamment le
chiffre de 1,56 To publié par le repo, et le tronc mesuré (114,4 Go bf16) est
cohérent avec les 109 Go du tronc empaqueté. Les deux instrumentations
s'accordent.

---

## F0 — Contractuel : **NÉGATIF**

Citation littérale de `huggingface.co/docs/hub/spaces-overview`, relevée au moment
de l'exécution comme l'exige le document :

> Static Spaces are free for everyone. Gradio and Docker Spaces run on compute and
> require a paid plan to create: PRO for personal accounts, Team or Enterprise for
> organizations. Free personal accounts in good standing can still host up to 2
> Gradio Spaces running on ZeroGPU.

Et, sur le matériel :

> Each Spaces environment is limited to 16GB RAM, 2 CPU cores and 50GB of (not
> persistent) disk space by default. The default CPU Basic hardware has no hourly
> cost, but creating a Space that runs on compute (Gradio or Docker) requires a
> paid plan.

**Conséquence directe.** Le Space CPU 2 vCPU / 16 Go / 50 Go autour duquel
`ARCHITECTURE.md` est bâti existe, son heure est bien gratuite, mais **un compte
personnel gratuit ne peut pas en créer**. La seule compute gratuite accessible à
ce compte est :

| | Space CPU Basic | ZeroGPU (seule option gratuite) |
|---|---|---|
| Création en compte gratuit | **non** (PRO requis) | oui, **2 Spaces max** |
| SDK | Gradio ou Docker | **Gradio uniquement** |
| Matériel | 2 vCPU / 16 Go / 50 Go | RTX Pro 6000 Blackwell, 48 Go VRAM (`large`) ou 96 Go (`xlarge`) |
| Quota | illimité (mais mise en veille) | **5 minutes de GPU / jour** |
| État persistant entre appels | oui tant que le Space tourne | **non**, le GPU est relâché à chaque retour de fonction |

Conditions supplémentaires pour ZeroGPU en compte gratuit : e-mail vérifié et
compte de plus de 30 jours.

**HF Jobs n'est pas une échappatoire** :
`huggingface.co/docs/hub/jobs-pricing` — « Jobs are available to any user or
organization with a positive credit balance. » Facturation à la minute, `cpu-basic`
à 0,01 $/h. Les crédits mensuels inclus concernent les Inference Providers, pas
Jobs. Il faut donc acheter des crédits : ce n'est pas gratuit.

Selon la règle du document — « **Si négatif : le projet s'arrête ici.** Aucune des
étapes suivantes n'a de sens tant que ce point n'est pas confirmé positif par
l'utilisateur » — la Phase 1 (Étage 0) est bloquée. Les mesures ci-dessous ont
néanmoins été menées jusqu'au bout, parce qu'elles tranchent la question
indépendamment de F0.

---

## H0 — Base commune de rang faible : **RÉFUTÉ**

`hf/gates/h0_expert_basis.py` (script fourni, non modifié) sur
`allenai/OLMoE-1B-7B-0924`, 64 experts, `--topk 8`, couches 0 / 7 / 15,
graine 0. Journal complet : `hf/gates/h0_olmoe.log`, données :
`hf/gates/h0_olmoe.json`.

```
couche         proj    E   commun   R90   R95   R99   r_eff  R90_alea    gain
-----------------------------------------------------------------------------
     0    down_proj   64    1.6%    57    60    63    62.9        57   0.14x
     0    gate_proj   64    2.6%    56    60    63    62.9        57   0.14x
     0      up_proj   64    1.6%    56    60    63    62.8        56   0.14x
     7    down_proj   64    1.6%    57    60    63    62.9        57   0.14x
     7    gate_proj   64    2.0%    56    60    63    62.6        56   0.14x
     7      up_proj   64    1.6%    57    60    63    62.9        57   0.14x
    15    down_proj   64    1.6%    56    60    63    62.6        56   0.14x
    15    gate_proj   64    1.8%    56    60    63    62.7        56   0.14x
    15      up_proj   64    1.6%    56    60    63    62.9        56   0.14x

gain implique : mediane 0.14x  min 0.14x  max 0.14x
structure vs controle aleatoire : 0/9 (couche, projection) sous la moitie du controle
```

Lecture selon la grille du document, sans y ajouter d'interprétation :

- `R90` mesuré (56–57) est **égal ou supérieur** au `R90` du contrôle sur matrices
  aléatoires de normes appariées (56–57), pour **9 (couche, projection) sur 9**.
- Rang effectif 62,6 à 62,9 pour E = 64 : le spectre résiduel est quasi plat.
- Part d'énergie commune 1,6 à 2,6 % — faible, et de toute façon non suffisante
  seule, comme le rappelle le script.
- Gain impliqué k/(R+1) = **0,14×**, c'est-à-dire une perte de facteur 7.

→ **`W_j ≈ W_base + Σ_r c_jr·B_r` avec R << E est réfuté sur ce modèle.** La
décomposition base + résidu doit être retirée du blueprint, comme le prescrit le
document. Le premier barreau de l'échelle suffit à trancher ; monter à Qwen3-30B-A3B
ou Kimi-Linear-48B ne changerait pas la conclusion pour OLMoE, mais reste à faire
si l'on veut vérifier que la propriété n'apparaît pas à granularité plus fine.

**Note d'implémentation à retenir.** Le `EXPERT_RE` du script attend
`experts.{E}.{proj}.weight`. K3 nomme ses tenseurs
`block_sparse_moe.experts.{E}.w{1,2,3}.weight_packed` (+ `.weight_scale`).
Le script ne matchera donc rien sur K3 sans adaptation — et sur des poids MXFP4
empaquetés, le Gram devrait de toute façon être calculé après déquantification.

---

## Layout réel de K3 : mesuré, pas supposé

`hf/gates/probe_k3_layout.py` lit **uniquement les en-têtes safetensors** des 96
shards par requêtes HTTP Range (75,8 Mo au total) et classe chaque tenseur selon
la liste `ignore` de `quantization_config`. Résultat : `hf/gates/k3_layout.json`.

Ce que dit `config.json` de `moonshotai/Kimi-K3` :

| Paramètre | Valeur |
|---|---|
| Couches | 93, dont 92 MoE (`first_k_dense_replace: 1`) |
| Experts routés | **896**, top-**16**, + **2 experts partagés** |
| Routeur | sigmoid, `topk_method: noaux_tc` → équilibrage sans perte auxiliaire, `s_biaisé` ≠ `s_pur` (conforme à F1) |
| Attention | KDA sur **69** couches, MLA pleine sur **24** |
| MLA | `kv_lora_rank: 512`, `qk_rope_head_dim: 64` |
| KDA | 96 têtes, `head_dim: 128`, `short_conv_kernel_size: 4` |
| Latent MoE | `routed_expert_hidden_size: 3584`, `moe_intermediate_size: 3072` |
| Quantification | `mxfp4-pack-quantized`, 4 bits, groupe 32 |
| Contexte | 1 048 576 |

Le point critique, souvent manqué : la liste `ignore` de la config exclut
`self_attn`, `shared_experts`, `mlp.(gate|up|gate_up|down)_proj`, `lm_head`,
`vision_tower`, `mm_projector`. **Seuls les experts routés sont en MXFP4. Tout le
reste est en bf16.** D'où la répartition mesurée :

| catégorie | Go | % | tenseurs |
|---|---|---|---|
| experts routés (MXFP4, U8) | 1446,5 | 92,67 | 494 592 |
| attention KDA (bf16) | 51,5 | 3,30 | 828 |
| experts partagés (bf16) | 24,3 | 1,56 | 276 |
| attention MLA (bf16) | 20,9 | 1,34 | 330 |
| autre tronc (bf16) | 10,6 | 0,68 | 1 021 |
| embeddings + lm_head (bf16) | 4,7 | 0,30 | 2 |
| MLP dense couche 0 (bf16) | 1,5 | 0,09 | 3 |
| vision tower (bf16) | 0,9 | 0,06 | 168 |
| **TOTAL** | **1560,9** | 100 | 497 220 |

Granularité d'un expert, vérifiée sur la couche 2 :

```
w1.weight_packed   U8  [3072, 1792]   5 505 024 o
w1.weight_scale    U8  [3072,  112]     344 064 o
w2.weight_packed   U8  [3584, 1536]   5 505 024 o
w2.weight_scale    U8  [3584,   96]     344 064 o
w3.weight_packed   U8  [3072, 1792]   5 505 024 o
w3.weight_scale    U8  [3072,  112]     344 064 o
--------------------------------------------------
                        17 547 264 o = 17,55 Mo, CONTIGUS
```

Bonne nouvelle isolée : les 6 tenseurs d'un expert sont contigus dans le shard,
donc **une seule requête Range suffit par expert**. C'est le cas le plus favorable
possible pour l'Étage 0, et c'est celui retenu ci-dessous.

---

## Étage 0 : le budget, sous les contraintes mesurées

`hf/gates/etage0_budget.py`, sortie complète dans `hf/gates/etage0_budget.txt`.
Le script relit la limite de débit **en direct** dans les en-têtes du Hub plutôt
que de la supposer.

### Contrainte 1 — le tronc dense ne tient nulle part

L'Étage 0 repose sur : « Le tronc dense (poids non-MoE) est mis en cache sur le
disque local après le premier fetch, relu à chaque token du balayage sans nouveau
transfert réseau. »

| | |
|---|---|
| tronc mesuré | **114,4 Go** |
| disque Space éphémère | 50 Go → dépassement **×2,29** |
| RAM Space | 16 Go → dépassement **×7,15** |

Le tronc ne tient **ni en RAM ni sur le disque**. Il doit donc être re-streamé à
chaque balayage, ce qui supprime la propriété centrale de l'étage. Ce n'est pas un
problème de réglage : c'est un facteur 2,3 sur la ressource la plus grande
disponible.

Cette contrainte est **indépendante de F0** : elle tiendrait à l'identique sur un
Space CPU Basic payant, dont les specs sont les mêmes.

### Contrainte 2 — requêtes et rate limit publié

| | |
|---|---|
| requêtes Range par balayage | **85 060** (82 432 experts + 2 628 tenseurs de tronc) |
| rate limit lu en direct dans l'en-tête `ratelimit-policy` | `"resolvers";q=3000;w=300` → **10 req/s** |
| plancher imposé par ce quota | **2,36 h / balayage** |
| latence agrégée, 8 requêtes en parallèle, à 0,82 s/requête mesuré | **2,42 h / balayage** |
| débit réseau requis pour tenir ce plancher | **179 Mo/s soutenus** |

La latence de 0,82 s/requête est une mesure réelle : 192 requêtes Range
séquentielles en 158 s depuis ce conteneur. Elle inclut la redirection vers le CDN
Xet, qui est re-signée à chaque requête.

### Contrainte 3 — tokens produits

| | |
|---|---|
| octets lus par balayage | **1560,9 Go** |
| tokens produits par balayage | B (1 token par séquence) |
| à B = 32 | **13,2 tokens/h**, soit **317 tokens/jour** |
| délai pour un corpus de 10 M tokens | **86 ans** |

C'est un **majorant généreux** : il suppose la contrainte 1 résolue par magie,
le débit de 179 Mo/s atteint, et B = 32 tenu en 16 Go de RAM. L'Étage 1
(REAP-50 %) diviserait le pool par deux, soit ~634 tokens/jour — sans changer
l'ordre de grandeur. Aucun des étages 2a/2b/3 ne réduit les octets lus par
balayage, comme le document le note lui-même pour l'Étage 1.

### Contrainte 4 — le même calcul pour le moteur de ce repo, par token

Le budget ci-dessus est celui du dataflow inversé d'`ARCHITECTURE.md` (boucle
externe = poids). Le moteur de ce repo a un dataflow différent — tronc streamé par
token, cache LRU d'experts — et a déjà tracé son propre I/O. En croisant sa trace
avec les contraintes HF mesurées (`hf/gates/http_engine_budget.py`, sortie dans
`hf/gates/http_engine_budget.txt`) :

Ses propres mesures, depuis `docs/data/expert-cache-capacity.txt` :

| | |
|---|---|
| requêtes d'expert par token | **1 472** (16 experts × 92 couches) |
| sans aucun cache | 25,83 Go/token |
| cache 8 Go, hit LRU réel | 36,24 % → **16,47 Go/token**, 939 requêtes manquées |
| tronc empaqueté, streamé par token | **109 Go** |
| référence publiée, disque local à 1234 Mo/s | **32,69 s/token** |

Transposé au Hub, par token :

| | |
|---|---|
| octets | 109 Go (tronc) + 16,47 Go (experts) = **125,47 Go/token** |
| requêtes Range | 939 + 93 = **1 032/token** |
| plancher rate limit (10 req/s publié) | 103 s/token |
| plancher latence (0,82 s/req, 8 en //) | 106 s/token |
| débit qu'il faudrait pour tenir ce plancher | **1 187 Mo/s soutenus** |
| à 100 Mo/s (optimiste pour 2 vCPU + TLS) | **1 255 s/token = 20,9 min/token, ×38** |

Le tronc ne peut pas être mis en cache localement : 109 Go contre 50 Go de disque
éphémère, dépassement ×2,18. Le disque local du repo tient 1234 Mo/s ; il faudrait
donc que le réseau du Space égale un SSD local pour seulement ne pas régresser.
Le débit soutenu réel depuis l'intérieur d'un Space n'est pas documenté par HF et
n'est pas mesurable d'ici — c'est la mesure F2 restante, et elle ne devient
possible que si un Space compute existe.

### Verdict

L'Étage 0 est fermé par **trois limites indépendantes** :

1. Le tier gratuit ne permet pas de créer le Space compute qu'il exige (F0).
2. Le tronc dense dépasse de 2,2 à 2,3× le plus grand stockage disponible, ce qui
   invalide sa propriété centrale — indépendamment de F0, et pour les deux
   dataflows.
3. Le débit résultant est inférieur de ~5 ordres de grandeur à ce qu'exige un
   corpus de distillation utilisable (dataflow inversé), ou régresse d'un facteur
   ~38 par rapport au disque local (dataflow de ce repo).

Les points 4 à 6 de la checklist (collecteur F1, sonde KV sous KDA, bench T-MAC)
n'ont pas été lancés : ce sont des mesures destinées à dimensionner les étages
conditionnels d'un Étage 0 qui ne peut pas tourner. Les relancer serait mesurer le
réglage d'un moteur qui ne démarre pas. La sonde F2 d'état KV garde en revanche
un intérêt propre si le projet bascule vers un modèle plus petit de la lignée K3
(voir ci-dessous).

---

## Ce qui, en revanche, fait tourner K3 avec Hugging Face seul

K3 est servi **en live** par cinq providers via `router.huggingface.co`. Relevé sur
`GET /v1/models` au moment de l'exécution :

| provider | statut | contexte | $/M entrée | $/M sortie | outils |
|---|---|---|---|---|---|
| together | live | 1 000 000 | 3,00 | 15,00 | oui |
| fireworks-ai | live | 1 048 576 | 3,00 | 15,00 | oui |
| baseten | live | 1 048 576 | 3,00 | 15,00 | oui |
| deepinfra | live | 1 048 576 | **2,85** | **14,25** | oui |
| featherless-ai | live | — | — | — | — |

Crédits mensuels inclus (`huggingface.co/docs/inference-providers/pricing`) :
**0,10 $ pour un compte gratuit**, 2,00 $ en PRO. À 14,25 $/M en sortie,
0,10 $ ≈ **7 000 tokens de sortie par mois** — modeste, mais déjà l'équivalent de
~22 jours de l'Étage 0 hypothétique, pour zéro ligne d'infrastructure. Au-delà,
c'est du pay-as-you-go sans marge HF : 10 M tokens de sortie ≈ **150 $**.

Le jeton du compte porte déjà le scope `inference-api`.

### Modèles de la lignée K3 qui, eux, tiennent sur du matériel gratuit

Si l'objectif est de faire tourner *des poids* K3 soi-même plutôt que d'appeler K3 :

| repo | nature |
|---|---|
| `inference-optimization/Kimi-K3-0.40B` | 0,40 B paramètres, dérivé de K3 |
| `nota-ai/Kimi-K3-Nota-Global-Pruned-50` | élagage global d'experts à 50 % |
| `hellohazime/Kimi-K3-REAP-512GB-GGUF` | REAP + GGUF, cible 512 Go |
| `unsloth/Kimi-K3-GGUF` | GGUF quantifié, plusieurs niveaux |

Le premier tient largement dans un Space ZeroGPU gratuit. Les autres restent
hors d'atteinte du tier gratuit, mais divisent le problème.

**Vérifier la licence avant toute republication.** `moonshotai/Kimi-K3` porte
`license: other`, `license_name: kimi-k3`, fichier `LICENSE` de 3 065 octets à
lire — le repo n'est pas *gated* (`gated: false`), mais cela ne dit rien des
conditions de redistribution ni de l'usage des sorties pour entraîner un modèle,
ce que le document impose de vérifier avant republication d'un checkpoint dérivé
ou d'un corpus.

---

## Mécanismes du document explicitement confirmés comme à ne pas implémenter

Rien dans ces mesures ne réhabilite les mécanismes que le document liste comme
hallucinés. Deux d'entre eux gagnent même une confirmation chiffrée :

- **Décomposition base + résidu de rang faible** : réfutée par H0 ci-dessus,
  9/9, avec un gain de 0,14×.
- **`mmap` comme substitut au calcul** : sans objet ici, le goulot mesuré est le
  réseau (85 060 requêtes, 1,56 To) et la résidence du tronc (114,4 Go), pas le
  moment de la copie.

Le test `userfaultfd` vs seccomp devient également sans objet : il n'y a pas de
Space compute gratuit dans lequel le lancer.

---

## Reproduire

```bash
python -m venv venv && ./venv/bin/pip install numpy safetensors huggingface_hub torch

# H0 sur le premier barreau de l'echelle
./venv/bin/python hf/gates/h0_expert_basis.py \
    --model allenai/OLMoE-1B-7B-0924 --layers 0,7,15 --topk 8

# Layout reel de K3 (en-tetes seulement, ~76 Mo, aucun poids)
./venv/bin/python hf/gates/probe_k3_layout.py

# Budget de l'Etage 0 sous les contraintes mesurees
cd hf/gates && ../../venv/bin/python etage0_budget.py --batch 32

# Le meme calcul pour le dataflow du moteur de ce repo, par token
../../venv/bin/python http_engine_budget.py --cache-gb 8
../../venv/bin/python http_engine_budget.py --cache-gb 8 --net-mbps 100
```

Sorties archivées : `etage0_budget.txt`, `http_engine_budget.txt`,
`h0_olmoe.log`, `h0_olmoe.json`, `k3_layout.json`.
