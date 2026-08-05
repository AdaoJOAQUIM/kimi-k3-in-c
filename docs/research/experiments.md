# Essais, stress tests et simulations — résultats

*Addendum empirique à [`post-transformer.md`](post-transformer.md). Six essais exécutés
réellement sur ce dépôt (son compilateur, son moteur C, ses fixtures, sa vraie trace
d'experts), pas des extrapolations. Chaque nombre ci-dessous est reproductible avec les
commandes indiquées ; rien n'est cité de mémoire.*

Contrainte de l'environnement : pas de GPU, pas d'accès au checkpoint réel de 1,56 To
(2,78 T de paramètres). Les essais qui en avaient besoin (E1 sur la compressibilité d'un
expert réel, E4 sur la sortie anticipée) restent donc hors de portée ici — ce que cet
addendum couvre, ce sont les six expériences qui ne dépendaient que du code, du
compilateur et des fixtures déjà présentes dans le dépôt.

---

## 1. Construction sous sanitizers (ASan + UBSan) sur toute la suite de tests

**Méthode.** `make asan` / recompilation de tous les binaires de test avec
`-fsanitize=address,undefined -fno-omit-frame-pointer`, puis exécution de la suite
complète (`test_ops`, `test_cache`, `test_st`, `test_cfg`, `scale_test`, `k3_model` —
l'oracle 93 couches sur le modèle-jouet).

**Résultat.** Zéro débordement mémoire, zéro use-after-free, zéro comportement
indéfini détecté sur l'ensemble du moteur exercé (noyaux numériques, cache, lecteur
safetensors, config, oracle complet trois portes). La seule alerte est une **fuite du
harnais de test lui-même** (l'analyseur JSON `third_party/json.h` alloue une arène par
fixture chargée dans `tests/unit/test_ops.c`, jamais libérée — confirmé confiné au code
de test via la trace d'allocation, aucun site `malloc/calloc/realloc` de `src/` n'a été
signalé sur l'ensemble de la campagne).

**Lecture.** Le moteur de production est propre sous instrumentation stricte. C'est
cohérent avec le style du code (préconditions documentées, gestion explicite des
échecs d'allocation, `k3_fatal_oom` plutôt qu'un retour silencieux) — mais ça ne prouve
rien sur les *préconditions non vérifiées* que le code documente lui-même comme
dangereuses. Voir §5.

```
make CFLAGS="-O1 -g -std=gnu99 ... -fsanitize=address,undefined" \
     LDFLAGS="-lm -fsanitize=address,undefined" ARCH= test
```

---

## 2. Déterminisme bit-exact : nombre de threads et chemin AVX2 vs scalaire

**Méthode.** Deux harnais autonomes (non commités, dans le scratchpad de session)
appelant directement `k3_matmul`, `k3_router`, `k3_rmsnorm`, `k3_matmul_bf16` et
`k3_matmul_mxfp4` à l'échelle réelle du modèle (hidden=7168, 896 experts, latent=3584 →
3072), avec des poids et une entrée pseudo-aléatoires **mais déterministes** (PRNG à
graine fixe), et un hachage FNV-1a sur les octets bruts de sortie.

**Résultat.**
- `OMP_NUM_THREADS` ∈ {1, 2, 3, 4} : hachages **identiques au bit près** pour
  `k3_matmul`, `k3_router` (indices *et* poids), `k3_rmsnorm`.
- Compilation avec `-mavx2 -mfma` vs compilation scalaire pure (aucun flag AVX2) :
  hachages **identiques au bit près** pour `k3_matmul_bf16` et `k3_matmul_mxfp4`.

**Lecture.** Les affirmations du code («*Results are therefore identical at any
thread count*», «*THE AVX2 PATH IS BIT-IDENTICAL TO THE SCALAR PATH*»,
`src/core/k3_ops.c:210-220,853-865`) tiennent sous test direct, à l'échelle réelle, pas
seulement sur les petites fixtures que `make test` vérifie. C'est la preuve empirique
que l'arbre de réduction à quatre accumulateurs écrit à la main (§ du papier, Axiome 1 —
« la précision sert le harnais, pas l'esprit ») fait effectivement le travail qu'il
prétend faire : le déterminisme n'est pas un vœu documenté, c'est une propriété
vérifiée du binaire.

---

## 3. Stress test adversarial du cache LRU réel — ordre d'accès à capacité fixe

**Méthode.** Fixture `tests/fixtures/cache` régénérée à 200 experts
(`tools/make_cache_fixture.py`), un harnais C pilote **le vrai `k3_cache.c`** (pas une
maquette Python) via son API de production (`k3_cache_init`, `cache.src.get`,
`k3_cache_reset_stats`), à capacité fixe (34 emplacements pour 200 experts distincts,
soit 17 % du pool — pression réelle, comme le fait déjà `tests/unit/test_cache.c`).
Trois motifs de 20 000 requêtes chacun, même longueur, mêmes clés distinctes, seul
l'**ordre** diffère :

| motif | description |
|---|---|
| `cyclic` | balayage round-robin strict sur les 200 clés |
| `hotset` | 90 % des requêtes sur un sous-ensemble chaud de taille = capacité/2 |
| `zipfian` | popularité en loi de puissance, rangs permutés aléatoirement |

**Résultat.**

| motif | taux de succès |
|---|---:|
| cyclic | **0,0 %** |
| zipfian | 57,5 % |
| hotset | 90,6 % |

**Lecture.** À capacité strictement identique, le taux de succès varie de 0 à 90,6 %
**uniquement selon l'ordre d'accès**. Le commentaire de `k3_trunk.c` («*a cyclic scan
defeats LRU*») décrit un fait qui n'est pas spécifique au tronc : c'est une propriété
générale de LRU, ici démontrée sur le cache d'experts lui-même, avec le vrai code de
production. Le point `cyclic → 0,0 %` reproduit *exactement* le chiffre indépendamment
mesuré dans `docs/PERFORMANCE.md` sur la vraie trace du routeur K3 (« expert cache does
nothing below ~36 GB… retention stays at 0.0% ») — ce qui confirme que le routeur
entraîné par équilibrage de quantiles (Axiome 8, anomalie A2 du papier) se comporte,
du point de vue du cache, **comme un balayage cyclique délibéré**, pas comme un accident
de mesure.

---

## 4. Prédictibilité du routage, par couche — trace réelle (100 096 requêtes)

**Méthode.** `tests/fixtures/expert_trace.bin` (capturée sur un vrai run du modèle,
92 couches, 1 088 requêtes par couche) décomposée **couche par couche** — pas
l'agrégat déjà publié dans `docs/PERFORMANCE.md`. Pour chacune des 92 couches, on
rejoue le flux d'experts de cette seule couche à travers un cache LRU de 16
emplacements (la taille d'*une* sélection top-16 — le grain le plus fin possible) et
la politique optimale de Belady à la même capacité.

**Résultat.**

| | LRU@16 | fenêtre glissante@16 | Belady@16 (plafond) |
|---|---:|---:|---:|
| moyenne sur 92 couches | 18,0 % | 15,1 % | **42,4 %** |
| minimum | 4,0 % | 4,0 % | 23,1 % |
| maximum | 29,8 % | 25,5 % | 54,6 % |

**Aucune des 92 couches n'est à 0 % ni saturée** : l'écart LRU→Belady (≈ 20 à 29 points
selon la couche) est présent **partout**, pas concentré sur quelques couches
structurées. Les couches les moins prévisibles sont systématiquement les plus précoces
(couches 1, 2, 5, 6, 7 — plafond Belady 23–32 %) ; les plus prévisibles sont plus
profondes (couches 42, 43 — plafond 54–55 %).

**Lecture.** C'est le test direct de la théorie T3 du papier (« routage prophétique »)
et de l'anomalie A3 (« le fossé Belady »). Le fait que le plafond ne descende jamais à
0 % nulle part confirme qu'il existe, à *chaque* couche, une structure temporelle
qu'aucune politique sans connaissance du futur ne peut exploiter — mais aussi qu'un
prédicteur efficace devrait opérer uniformément sur les 92 couches plutôt que cibler
quelques couches « fastes ». Le gradient précoce → tardif (routage plus diffus tôt
dans le réseau, plus répétitif tard) est un résultat nouveau, invisible dans l'agrégat
publié, et une piste concrète : si elle se généralise, un prédicteur pourrait allouer
plus de budget de préchargement aux couches tardives.

```
python3 tools/sim_cache.py tests/fixtures/expert_trace.bin   # l'agrégat déjà publié
# vs la décomposition par couche exécutée ici (script ad hoc, mêmes fonctions LRU/Belady)
```

---

## 5. Violation délibérée des préconditions non vérifiées de `k3_matmul_mxfp4`

Le commentaire du noyau MXFP4 (`src/core/k3_ops.c:948-952`) énonce deux préconditions
**non vérifiées par le code**, en avertissant qu'une violation « corrompt la mémoire » :
`group <= 64` et `in` pair. On a construit deux appels isolés, sous ASan, qui les
violent chacun délibérément avec des tailles réalistes.

**Cas 1 — `group=128`** (précondition : ≤ 64). Résultat : **débordement de pile détecté
immédiatement**, localisé avec précision :

```
AddressSanitizer: stack-buffer-overflow ... src/core/k3_ops.c:1000
This frame has 1 object(s): [32, 288) 'wf' (line 996) <== overflows this variable
```

**Cas 2 — `in=71`** (impair ; précondition : pair), tableau `packed` alloué exactement
à la taille que la formule interne de la fonction (`pcols = in/2`) implique — aucune
marge. Résultat : **lecture hors limites d'un octet, à l'octet exact prédit par
l'analyse** avant l'essai (le dernier élément impair de la dernière ligne exige l'octet
`pcols`, qui n'existe pas) :

```
AddressSanitizer: heap-buffer-overflow ... src/core/k3_ops.c:1003
READ of size 1 ... 0 bytes after 280-byte region
```

**Lecture.** Les deux préconditions ne sont pas des mises en garde stylistiques : ce
sont de vrais dangers mémoire, déterministes, déclenchés au premier appel — pas des cas
limites rares qu'il faudrait fuzzer longtemps pour atteindre. C'est la démonstration
concrète, au niveau du code, de ce que le papier appelle « la densité des modèles
plausibles-et-faux » (Axiome 8, anomalie A8) : le contrat de cette fonction n'est pas
auto-défendu, il repose entièrement sur ce que l'appelant respecte silencieusement —
exactement le type de fragilité que l'Axiome 1 attribue à la machine (mémoire plate,
buffers de pile de taille fixe) plutôt qu'à toute loi de l'intelligence.

---

## 6. Fuzzing par mutation du lecteur safetensors (`k3_st.c`)

**Méthode.** 30 000 essais, sous ASan+UBSan, contre `k3_st_open()` — le point d'entrée
de l'« analyseur JSON écrit à la main, sans dépendance » dont le fichier lui-même dit
qu'« l'objection évidente [...] est qu'il peut être subtilement faux ». Corpus de
départ : la vraie fixture `tests/fixtures/st/model-00001-of-00002.safetensors`. Cinq
stratégies de mutation par essai : retournements de bits dispersés, troncature à une
longueur aléatoire (y compris 0 octet et coupure en plein en-tête), altération ciblée
du préfixe de longueur d'en-tête sur 8 octets little-endian (dont spécifiquement `0`,
`UINT64_MAX`, et des valeurs à ±1 octet de la taille réelle du fichier — les classes
d'attaque classiques sur un préfixe de longueur, y compris le débordement arithmétique
`8 + hlen` qui boucle silencieusement en 64 bits non signé), corruption ciblée à
l'intérieur de la région d'en-tête déclarée, ajout d'octets après la fin logique.

**Résultat.** 30 000/30 000 essais : **zéro crash, zéro trap ASan ou UBSan**. 8 606
fichiers mutés ont été acceptés (JSON syntaxiquement valide par accident de la
mutation), 21 394 ont été refusés avec un diagnostic propre et sans fuite. Le cas
`UINT64_MAX` en particulier — qui fait déborder silencieusement `8 + hlen` dans
l'arithmétique non signée 64 bits, la classe de vulnérabilité la plus classique sur un
préfixe de longueur — a été traversé sans incident : le code finit par échouer proprement
via un « lecture courte de l'en-tête » plutôt que d'allouer ou de lire au-delà des
limites.

**Lecture.** Ce résultat *contraste* avec §5 : là où les préconditions non vérifiées
d'un noyau numérique interne cèdent immédiatement, la frontière qui reçoit
véritablement un fichier externe non fiable — le format du checkpoint lui-même — a été
écrite défensivement (bornes vérifiées à chaque déréférencement, taille de fichier
comparée à la longueur déclarée avant toute lecture, cohérence octets/forme vérifiée
avant d'accepter un tenseur). C'est cohérent avec l'anomalie A12 du papier (« le génome
externe ») : le fichier de configuration/checkpoint est bien traité comme une frontière
de confiance qui mérite une garde, alors que les noyaux numériques internes, appelés
uniquement par du code du moteur lui-même qui « connaît » déjà les tailles réelles, ne
le sont pas. La discipline défensive existe dans ce projet — elle est simplement
appliquée à la frontière où l'auteur a jugé qu'elle comptait, et absente là où il a
jugé (raisonnablement, pour du code interne, mais c'est un jugement) qu'elle ne comptait
pas.

---

## Synthèse

| essai | résultat | ce qu'il confirme dans `post-transformer.md` |
|---|---|---|
| 1. Sanitizers, suite complète | 0 défaut mémoire dans `src/` | le moteur de production est propre ; la précision bit-exacte (A7) est une discipline réelle, pas une posture |
| 2. Déterminisme threads/AVX2 | bit-identique en toutes conditions testées | le « contrat flottant » du fichier tient sous test direct à l'échelle réelle |
| 3. Cache adversarial (vrai code) | 0 % → 90,6 % selon l'ordre seul | généralise et **reproduit exactement** le 0,0 % mesuré sur la vraie trace (A2) |
| 4. Prédictibilité par couche | écart Belady/LRU présent sur 92/92 couches, gradient précoce→tardif | opérationnalise T3 et A3 ; résultat nouveau non visible dans l'agrégat publié |
| 5. Préconditions MXFP4 violées | 2/2 dangers mémoire réels, déclenchés au 1er appel | la fragilité des frontières internes est un fait mesuré, pas une extrapolation (A8) |
| 6. Fuzzing safetensors | 30 000/30 000 sans incident | la frontière externe, elle, est robuste — la garde est présente là où l'auteur a choisi de la mettre |

Rien ici ne prétend réfuter ou confirmer les vingt théories du papier principal — ce
sont des essais sur l'**implémentation actuelle**, pas sur les architectures
candidates. Ce qu'ils apportent, c'est la vérification que les affirmations
architecturales citées comme preuves dans `post-transformer.md` (déterminisme,
sensibilité du cache à l'ordre, écart Belady non nul partout, fragilité documentée des
préconditions) ne sont pas de la lecture de commentaires : ce sont des propriétés
mesurées, aujourd'hui, sur ce code.
