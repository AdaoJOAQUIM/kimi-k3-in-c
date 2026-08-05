# Tentative de dépassement du paradigme Transformer : nouvelles représentations pour l'intelligence artificielle

*Une lecture archéologique de `kimi-k3-in-c`, moteur d'inférence C pur d'un modèle
de 2,78 billions de paramètres, utilisée comme carotte géologique du paradigme actuel.*

---

## Résumé

Ce document ne propose pas d'améliorer le code de ce dépôt. Il l'utilise comme
**pièce à conviction**. Un modèle de frontière, réimplémenté en ~4 000 lignes de C sans
aucune dépendance, expose le paradigme Transformer réduit à ses opérations irréductibles :
une dizaine de noyaux, dont un seul domine (le produit matrice-vecteur), et un système
logistique qui déplace **~135 Go par token** pour émettre **17 bits**. Nous soutenons que :

1. le coût mesuré n'est pas le calcul mais le **transport de la description de la
   fonction** vers l'unité de calcul — le FLOP est la mauvaise mesure de complexité ;
2. la distinction poids/activations est **déjà morte à l'intérieur du modèle** : 69 des
   93 couches exécutent une règle d'apprentissage locale (la règle delta) à chaque token
   d'inférence ;
3. le dépôt implémente **quatre fois à la main la même primitive** — lecture associative
   par contenu avec compétition — à quatre échelles de temps, parce qu'aucun matériel ne
   la fournit nativement ;
4. plusieurs choix du modèle sont des **artefacts historiques fossilisés** : des
   dimensions RoPE cachées mais jamais tournées, un équilibrage d'experts qui détruit
   la localité qu'un cache pourrait exploiter, un coût par token rigoureusement constant
   quelle que soit la difficulté du token.

Nous en tirons une liste d'hypothèses mortes, une primitive de calcul candidate, vingt
théories de remplacement (et non des variantes), les mathématiques qui leur manquent, et
des expériences minimales — dont plusieurs sont exécutables **sur ce dépôt même**, avec
ses propres fixtures et ses propres seuils de tolérance comme critères de succès.

---

## 0. Méthode et statut épistémique

Un framework cache le paradigme qu'il sert. PyTorch rend le Transformer si fluide qu'on
ne voit plus ce qu'il coûte. Ce dépôt fait l'inverse : chaque octet déplacé, chaque
multiplication, chaque décision de cache y est écrite à la main, mesurée, et documentée
avec ses propres échecs (`docs/PERFORMANCE.md` publie son plancher de bruit de 33 % avant
ses résultats). C'est le meilleur terrain disponible pour poser la question :

> **Pourquoi cette architecture fonctionne-t-elle, et quelles parties sont des artefacts
> historiques qui pourraient disparaître ?**

Statut épistémique : tout ce qui est chiffré ci-dessous vient des mesures du dépôt
(`docs/data/`) ou de son code, cité en `fichier:ligne`. Tout ce qui est théorique est
marqué comme tel. Le but n'est pas d'avoir raison ; c'est de localiser les endroits où
l'industrie entière pourrait se tromper en même temps, pour la même raison historique.

---

## 1. Le terrain : ce que 4 000 lignes de C révèlent

Le modèle : 2,78 T de paramètres, ~104 G actifs par token, 93 couches (69 KDA — une
attention linéaire récurrente — et 24 MLA — attention softmax à latent compressé),
896 experts routés par couche dont 16 choisis, vocabulaire de 163 840
(`docs/ARCHITECTURE.md`).

Le grand livre des octets, par token généré :

| poste | octets déplacés | nature |
|---|---:|---|
| Tronc dense (108,81 Go, bf16) | 108,81 Go | relu **en entier**, chaque token |
| Experts routés (16×92 couches, MXFP4) | 25,83 Go | 1 472 lectures de 17,55 Mo |
| Flux résiduel (l'« état mental ») | 28 Ko | 7 168 floats |
| Sortie | ~2 octets | log₂(163 840) ≈ 17,3 bits |

**Le moteur déplace de l'ordre de 6×10¹⁰ bits pour en produire 17.** Entre 41 % et 61 %
du temps mur est passé à attendre le disque, à tous les budgets mémoire de 8 à 224 Go
(`README.md`, « Storage is the whole game »). Le même binaire sur deux périphériques de
stockage est « deux moteurs différents » (2,2× d'écart, rien d'attribuable au code).

Et le résultat central du banc d'essai (`docs/PERFORMANCE.md`) : douze budgets mémoire,
de 8 à 224 Go, produisent une **sortie identique à l'octet près**. 28× plus de mémoire
change la vitesse et rien d'autre. La mémoire vive n'est pas une partie de la fonction ;
c'est de la logistique pure.

Ce tableau est le paradigme mis à nu : **l'intelligence actuelle est un problème de
manutention**. La pensée (28 Ko d'état) est gratuite ; c'est le transport de la
description de la fonction (135 Go) qui coûte tout.

---

## 2. Fondamental ou accidentel (Axiome 1)

Pour chaque composant : est-ce une loi de l'intelligence, ou une conséquence des
machines actuelles ?

| composant | verdict | argument, ancré dans le dépôt |
|---|---|---|
| **Superposition linéaire haute dimension** | probablement fondamental | tout le moteur est une algèbre de lectures linéaires d'associations superposées ; c'est la seule chose que les 10 noyaux ont en commun |
| **Matmul dense** | accidentel | c'est la forme que prend la superposition quand la machine ne sait faire que des FMA sur mémoire contiguë ; la densité (tout poids touché pour toute entrée) est la cause directe du mur des 135 Go/token |
| **Attention softmax** | mécanisme fondamental, implémentation accidentelle | l'adressage par contenu avec compétition est probablement une loi ; le recalcul quadratique de toutes les paires est un artefact du matériel parallèle. Preuve interne : le modèle lui-même l'a déjà remplacée dans 69 couches sur 93 (`k3_kda_layer`) |
| **Backpropagation** | accidentel | artefact de l'entraînement hors-ligne par lots sur graphes différentiables. Le dépôt contient la contre-preuve : `k3_kda_step` (`src/core/k3_ops.c:161-204`) est une règle d'apprentissage **locale, en avant, sans gradient global**, qui tourne en production à chaque token |
| **Tokens** | accidentel | une table de symboles figée de 163 840 entrées (4,7 Go toujours résidents) comme frontière du système ; artefact de l'interface texte et de l'entropie croisée discrète |
| **Poids statiques** | accidentel | voir §7. Les experts tolèrent 4 bits (0,53 octet/poids, jamais déquantisés) : la « connaissance » est une direction grossière, pas un nombre précis |
| **Précision numérique** | accidentel — et révélateur | le fichier `k3_ops.c` ouvre sur un « contrat flottant » : arbres de réduction à 4 accumulateurs écrits à la main, FMA interdit, tout cela pour que trois implémentations s'accordent **au bit près** — pendant que le modèle lui-même tolère des poids 4 bits. La précision sert le harnais de vérification, pas l'intelligence |
| **Profondeur fixe (93 couches en séquence)** | accidentel | les « attention residuals » (`k3_attn_res`) font déjà de la profondeur une dimension molle : chaque couche choisit par softmax **quels blocs précédents** consommer. La profondeur est en train de devenir un graphe adressé par contenu |
| **Encodage positionnel** | accidentel — fossile visible | les 24 couches MLA sont **NoPE** : 64 dimensions RoPE existent, sont projetées, mises en cache, et notées dans l'attention — mais **jamais tournées** (`k3_ops.c:337-339` : « the rope slot is UNROTATED but still scored »). Un organe vestigial, conservé parce que le supprimer changerait les formes de tenseurs |
| **Coût constant par token** | accidentel — et scandaleux | 25,83 Go lus par token, **exactement**, sur sept budgets consécutifs (`docs/data/memory-ladder.tsv`). Prédire une virgule coûte le même prix qu'une étape de démonstration. Aucun système physique intelligent ne fait cela |
| **GPU / tenseurs contigus** | accidentel | le moteur CPU saute les clés nulles (`if (ki == 0.0f) continue;`, `k3_ops.c:181,190,199`) — une éparsité qui paie sur CPU et que le GPU ne peut même pas voir. Le matériel a choisi les mathématiques, pas l'inverse |

Le motif général : **les mécanismes (adressage par contenu, superposition, compétition,
oubli) semblent fondamentaux ; leurs implémentations (matmul dense, softmax quadratique,
backprop, tokens, poids figés) sont datées par la machine qui les a fait naître.**

---

## 3. Les variables cachées (Axiome 2)

Les objets manipulés — paramètres, vecteurs, matrices, tokens — sont-ils les bonnes
variables ? Quatre indices dans le code disent que non.

**3.1 — Le poids n'est pas un nombre, c'est une direction.** Les experts sont stockés en
MXFP4 : 4 bits par poids, un exposant partagé par groupe de 32, et le noyau
`k3_matmul_mxfp4` consomme les nibbles **sans jamais déquantiser**. Trois bits de
mantisse suffisent à porter la « connaissance ». Ce qui compte n'est pas la valeur d'un
poids mais la direction du sous-espace qu'un groupe de poids définit. Un float32 par
poids était une compression inefficace d'un objet géométrique plus pauvre.

**3.2 — Le modèle efface obstinément la magnitude.** RMSNorm en entrée de couche, après
le MoE, par tête en sortie de KDA ; L2-norm sur q et k (**pas** sur v,
`k3_ops.c:657-662`) ; normalisation des sources dans `k3_attn_res`. À chaque étape, la
norme est jetée et seule la direction survit. Le calcul vit sur des sphères ; les
matrices ne sont que des cartes locales d'une **géométrie**, pas une fonction sur ℝⁿ. La
variable cachée est la métrique.

**3.3 — L'architecture n'est pas dans les poids.** Le lecteur de configuration
(`include/k3/k3_cfg.h`) « refuse de deviner » : un champ manquant dans `config.json` et
le programme s'arrête, parce qu'« un modèle qui tourne et qui est architecturalement
faux » est indétectable. 1,56 To de paramètres sont incapables de décrire leur propre
plan de câblage — le génotype (config) et le phénotype (poids) sont deux fichiers
distincts, et la moindre incohérence entre eux produit un modèle *plausible et faux*.
Une représentation fondamentale de l'intelligence devrait être auto-descriptive.

**3.4 — L'espace des modèles « plausibles et faux » est dense.** Le code le documente
trois fois : nourrir la sigmoïde de SiTU-GLU avec la valeur écrêtée « donne une fonction
bornée, plausible, et FAUSSE » (`k3_ops.c:96-99`) ; inverser l'ordre des nibbles MXFP4
« donne les bonnes valeurs aux mauvaises places : toutes les statistiques semblent
correctes et le modèle est faux » (`docs/ARCHITECTURE.md`) ; pondérer par les scores
biaisés du routeur « route vers les mêmes experts et perturbe seulement le mélange »
(idem). La paramétrisation par tenseurs de nombres **n'a aucune structure
d'auto-vérification** : la corruption silencieuse est l'état par défaut. Les bonnes
variables devraient rendre les modèles faux *visiblement* faux.

**La connaissance est-elle stockée ou générée ?** Les deux, et la frontière est déjà
instable : les experts *stockent* (1,45 To sur disque), le routeur *génère* l'adresse
(590 M de MAC par token rien que pour décider quoi lire), et l'état récurrent KDA
(626 Mo) *fabrique* de la connaissance transitoire à chaque token. Le dépôt suggère que
« stocké » n'est qu'un cas limite de « généré » : un poids est le résultat matérialisé —
une *rainbow table* — d'un processus de compression (l'entraînement) dont on a jeté le
générateur.

---

## 4. Conservation de l'information : le vrai goulot (Axiome 3)

Chaîne : information → représentation → calcul → action.

Dans K3, le goulot mesuré n'est **aucun** de ces quatre maillons : c'est la flèche
`représentation → calcul`. L'état mental (28 Ko) et la sortie (17 bits) sont
négligeables ; le calcul lui-même (des sommes de produits) est négligeable ; ce qui
sature la machine, c'est **transporter la description de la fonction jusqu'à l'ALU** —
135 Go par token, 41-61 % du temps mur en attente disque.

Le cerveau (~1,4 kg, ~20 W) résout ce goulot par construction : la synapse est à la fois
le lieu de stockage et le lieu de multiplication. **Le cerveau ne déplace jamais ses
poids.** L'architecture von Neumann — mémoire ici, calcul là — est l'artefact ; le
paradigme actuel en hérite au point que son coût dominant est un coût de déménagement.

Ordres de grandeur, sur les mesures du dépôt : génération soutenue à ~11 s/token sur un
EPYC 7763 (~280 W TDP) ≈ **3 kJ par token**. Un humain à 20 W produisant ~2 mots/s ≈
**10 J par token**. Deux à trois ordres de grandeur d'écart — et la décomposition du
temps mur dit que l'essentiel de cet écart n'est pas de la « pensée » mais de la
manutention de description de fonction.

Pourquoi des milliers de milliards de paramètres alors qu'un cerveau tient dans 1,4 kg ?
Le dépôt fournit un indice quantitatif : l'asymétrie de compressibilité. Les **experts**
(la connaissance) tolèrent nativement 4 bits ; le **tronc** (l'infrastructure de
routage et d'attention) s'effondre à 4 bits (~17 % d'erreur, pires lignes à 65 %,
`README.md` « Why the trunk is not quantised ») mais tolère 8 bits à ~1 %. La
connaissance est massivement redondante ; c'est le *mécanisme* qui exige de la
précision. Ce qui suggère que les milliards de paramètres ne stockent pas des milliards
de faits : ils paient le prix d'un **codage extensionnel** (la fonction écrite valeur
par valeur) là où un codage intensionnel (un générateur) suffirait. L'information
réellement nécessaire est celle du générateur, pas celle de la table.

---

## 5. La primitive manquante (Axiome 4)

Fait remarquable : ce dépôt implémente **quatre fois la même opération**, à la main, à
quatre échelles de temps différentes, parce qu'aucune machine ne la fournit :

| instance | échelle de temps | code |
|---|---|---|
| Récurrence KDA : lire `Sᵀq`, écrire `βk⊗(v−Sᵀk)` | le token | `k3_kda_step`, `k3_ops.c:161-204` |
| Attention MLA : scores `q·k`, compétition softmax, lecture pondérée | la séquence | `k3_mla_cached`, `k3_ops.c:327-353` |
| Attention residuals : scores contre les instantanés de blocs, softmax, mélange | la profondeur | `k3_attn_res`, `k3_ops.c:436-468` |
| Routeur : 896 produits scalaires, compétition top-k, lecture des experts élus | le pool de connaissances | `k3_router`, `k3_ops.c:374-434` |

Quatre fois : *comparer une requête à un ensemble de clés, faire entrer les scores en
compétition, lire une superposition pondérée des valeurs*. Et une des quatre (KDA)
ajoute l'écriture : *déposer l'erreur de prédiction, avec oubli*.

Nous proposons donc la primitive — l'instruction CPU qui n'existe pas :

```
RES  (résonance) :  (S, q, k, v, α, β)  →  (S′, o)

    S′ = diag(α)·S + β · k ⊗ (v − Sᵀk)      écriture : l'erreur seulement, avec oubli
    o  = comp(S′ᵀ q)                         lecture : par contenu, sous compétition
```

où `comp` est un opérateur de compétition/normalisation (softmax, top-k, ou L2). Les
opérateurs actuels en sont des cas dégénérés :

- `β = 0, α = 1, k = base canonique` → **matmul** (lecture d'une table figée) ;
- `S` = l'historique explicite, `comp` = softmax → **attention** ;
- `comp` = top-k, valeurs = experts → **routage MoE** ;
- `α < 1, β > 0` → **mémoire** et **apprentissage en ligne** (c'est mot pour mot la
  règle delta : une descente de gradient sur ½‖v − Sᵀk‖², de pas β, exécutée par
  `k3_kda_step` à chaque token).

Une seule primitive subsume matmul + attention + mémoire + routage + optimiseur.
Matériellement, `RES` est exactement ce qu'une matrice memristive (crossbar) fait
nativement : lecture = loi d'Ohm (un produit `Sᵀq` en un temps, sans déplacer S),
écriture = mise à jour extérieure locale. Le coût de K3 — déplacer S vers l'ALU —
disparaît par construction : **le calcul va à la mémoire, la mémoire ne va plus au
calcul**.

---

## 6. Histoire contrefactuelle (Axiome 5)

Supposons : pas de GPU, pas de CUDA, pas de PyTorch. L'histoire du calcul continue sur
des machines scalaires, chères en bande passante, riches en mémoire lente. Qu'aurait-on
découvert ?

Sans l'avantage 100× du matmul dense sur GPU, la recherche des années 2010 n'aurait
jamais concentré tout son capital sur « une seule grosse multiplication ». Les lignées
qui dominaient *avant* l'accident CUDA auraient continué :

- **mémoires adressées par contenu** (Kanerva 1988, Hopfield 1982, réseaux ART) — la
  mémoire *est* le calcul ;
- **apprentissage local en ligne** (règle delta, Hebbien, apprentissage par
  compétition) — pas de rétropropagation à travers 93 couches, pas de phase
  d'entraînement séparée ;
- **calcul événementiel épars** — ne calculer que ce qui change. Le noyau KDA de ce
  dépôt saute déjà les clés nulles parce que ça paie sur un CPU ; un GPU rend cette
  éparsité invisible et donc inévolutive. Sur la lignée contrefactuelle, l'éparsité
  aurait été la pression de sélection numéro un.

L'architecture contrefactuelle — appelons-la **la machine de Kanerva** : une immense
mémoire associative bon marché (le « disque » y est une CAM, pas un tas d'octets
adressés), une minuscule unité arithmétique, un apprentissage local par dépôt d'erreur,
un coût par requête proportionnel à ce qui *résonne* et non à ce qui *existe*. Le MoE de
K3 est la version de cette machine qu'on obtient quand on la simule sur du matériel
d'algèbre linéaire : la granularité des « souvenirs » y est grotesque (17,55 Mo pièce,
parce que les disques et les matmuls exigent du gros grain), et l'adressage y coûte
590 M de MAC par token parce qu'une CAM est simulée par un balayage exhaustif.

Le paradigme actuel n'est pas faux ; c'est **la projection du paradigme contrefactuel
sur le seul matériel qui était bon marché en 2012**.

---

## 7. Détruire le concept de poids (Axiome 6)

Six démolitions, chacune ancrée dans une observation du dépôt.

**7.1 Intelligence comme processus.** Les 626 Mo d'état récurrent KDA *sont* des poids
qui changent à chaque token — des « fast weights ». La frontière gelé/plastique n'est
pas dans le modèle ; elle est dans le pipeline de déploiement. Un observateur qui ne
verrait que `k3_kda_step` conclurait que ce système *apprend*, en permanence.

**7.2 Intelligence comme dynamique.** Le flux résiduel est un état de 7 168 dimensions
que 93 opérateurs transforment ; les attention residuals couplent cet état à ses propres
instantanés passés. C'est un système dynamique piloté, pas une fonction évaluée. La
question « quels sont les poids ? » devient aussi mal posée que « quels sont les poids
d'un tourbillon ? ».

**7.3 Intelligence comme compression.** Les poids de K3 (1,56 To) sont la forme
*décompressée* d'un objet plus petit : le pipeline d'entraînement plus le corpus en sont
le générateur. MXFP4 prouve qu'au moins 7,5× de cette matérialisation est du vide ; la
question ouverte est de combien d'ordres de grandeur le générateur minimal est plus
petit que la table (expérience E1, §13).

**7.4 Intelligence comme programme générateur.** Si un expert de 17,55 Mo est
reproductible (au seuil de 1e-6 que le dépôt lui-même utilise, `tests/unit/test_expert.c`)
par un réseau implicite de 1 Mo, alors le checkpoint est une *vue matérialisée* qu'on
peut re-calculer à la demande — et le mur de bande passante disparaît : on ne transporte
plus la table, on transporte la graine.

**7.5 Intelligence comme champ.** Les normalisations omniprésentes (§3.2) disent que
l'état vit sur une variété (produit de sphères), et les couches sont des opérateurs
locaux sur ce champ, avec les attention residuals comme couplage non local. Les
« poids » sont alors les coefficients d'une équation d'évolution — et la bonne question
n'est pas « que valent-ils ? » mais « quelle est la classe d'universalité de la
dynamique qu'ils engendrent ? ».

**7.6 Intelligence comme système auto-organisé — par contraste.** K3 montre ce qui
arrive quand l'organisation est *imposée* au lieu d'émerger : le routeur est entraîné
avec un équilibrage par quantiles qui « aplatit délibérément l'usage des experts »
(`docs/PERFORMANCE.md`). Résultat mesuré : rétention LRU de 0,0 % sur sept budgets, un
cache 48× plus grand n'achète rien. Un système auto-organisé produirait des experts
chauds, une topographie, une localité — exactement ce que l'équilibrage détruit pour
satisfaire le parallélisme des GPU d'entraînement.

---

## 8. Vingt théories concurrentes (Axiome 7)

Des remplacements, pas des variantes. Format : **(†)** hypothèse détruite ·
**(R)** représentation · **(A)** apprentissage · **(×1000)** pourquoi mille fois plus
efficace · **(⊘)** expérience qui la réfute.

**T1 — Mémoire holographique dynamique.**
(†) La connaissance vit dans des matrices statiques. (R) Un magasin unique de taille
fixe où les associations sont des hypervecteurs superposés (liaison par convolution
circulaire, VSA/HRR). (A) Liaison/déliaison avec rémanence — `RES` pur. (×1000)
Lecture/écriture en O(D) au lieu de O(D²) ; zéro trafic de poids. (⊘) Si le rappel se
dégrade plus vite que logarithmiquement avec le nombre d'associations superposées, la
capacité ne suffit pas au langage.

**T2 — La machine de Kolmogorov (poids procéduraux).**
(†) Le codage extensionnel des fonctions. (R) Un générateur compact qui matérialise à la
demande la tuile de poids requise ; le checkpoint devient un cache. (A) Distillation de
réseaux entraînés en générateurs ; recherche de programme. (×1000) 1,45 To → quelques Go
de générateur ; le mur d'E/S disparaît. (⊘) E1 (§13) : si le générateur minimal d'un
expert a la taille de l'expert (incompressibilité), mort.

**T3 — Le calcul comme ordonnancement de soi (routage prophétique).**
(†) La décision locale à la couche. (R) Le modèle porte un prédicteur explicite de ses
propres accès futurs. Preuve de marge dans le dépôt : à 128 Go, LRU atteint 49,2 % là où
Belady — qui connaît l'avenir — atteint 84,6 % (`docs/data/expert-cache-capacity.txt`).
Le futur du routage est largement prédictible et rien dans l'architecture ne le prédit.
(A) Auto-supervision sur sa propre trace d'exécution. (×1000) Combinée à T2/T8 :
préchargement parfait, latence d'E/S masquée intégralement. (⊘) E2 (§13) : si le choix
d'experts de la couche L n'est pas prédictible depuis l'état des couches < L, mort.

**T4 — La machine de Kanerva (mémoire distribuée éparse).**
(†) La mémoire adressée par position. (R) Adresses en espace de Hamming, contenu
distribué sur les adresses proches. (A) Compteurs locaux. (×1000) Seule une fraction de
la mémoire est touchée par requête ; stockage et calcul co-localisés. (⊘) Incapacité
démontrée à encoder des liaisons compositionnelles structurées à grande échelle.

**T5 — Temps continu, calcul adaptatif.**
(†) Le coût constant par token. K3 dépense exactement 25,83 Go de lectures par token,
que le token soit une virgule ou un pas de démonstration. (R) Un champ/ODE dont le temps
de relaxation dépend de la difficulté ; le texte est une condition aux limites. (A)
Règles locales sur la trajectoire. (×1000) La distribution de la difficulté des tokens
du langage naturel est massivement concentrée sur du facile ; payer le prix moyen au
lieu du prix maximal vaut des ordres de grandeur. (⊘) Si la distribution du calcul
minimal nécessaire par token est en réalité plate, mort.

**T6 — Énergie plutôt qu'inférence.**
(†) La passe avant. (R) Un paysage d'énergie ; la réponse est l'état relaxé. (A)
Apprentissage contrastif local. (×1000) La relaxation peut être faite par un substrat
physique (recuit analogique) au lieu d'être simulée. (⊘) Si le temps de relaxation
croît plus vite que la profondeur équivalente, mort.

**T7 — Le poids éphémère universel.**
(†) La séparation entraînement/inférence. (R) *Tout* est KDA : chaque matrice du modèle
est un état avec sa constante d'oubli, disposées en spectre d'échelles de temps (du
token au « pré-entraînement », qui n'est plus qu'un très long préfixe). Le dépôt
contient le germe : 69 couches font déjà exactement cela. (A) La règle delta à toutes
les échelles — apprentissage en O(1) par événement, sans backprop. (×1000) Plus de
pipeline d'entraînement du tout ; adaptation continue gratuite. (⊘) Si l'empilement de
règles delta ne peut pas atteindre la généralisation compositionnelle en contexte que
l'attention softmax fournit (comparaison directe : les 24 couches MLA de K3 sont-elles
remplaçables par des KDA sans perte ? — E5, §13).

**T8 — L'intelligence comme cache (mémoïsation).**
(†) Recalculer depuis zéro à chaque token. (R) La trace *est* la connaissance : dans le
dépôt, 90 086 des 100 096 requêtes d'experts sont des répétitions (90 %). Mémoïser les
associations entrée→sortie à tous les niveaux ; ne calculer que sur défaut de cache.
(A) Remplissage = apprentissage, éviction = oubli. (×1000) Coût amorti vers zéro sur
les régularités. (⊘) Si le taux d'entrées réellement nouvelles des charges naturelles
reste ~100 % à toutes les granularités sémantiques, mort.

**T9 — Géométrie plutôt que fonction.**
(†) « Le modèle apprend une fonction. » (R) Le modèle apprend une **métrique** ;
l'inférence est un transport le long de géodésiques. Indice : le modèle efface la
magnitude à chaque étape (§3.2) — seule la géométrie directionnelle survit. (A)
Déformation de métrique. (×1000) Si la dimension intrinsèque des trajectoires est très
inférieure à 7168, on paie aujourd'hui l'ambiant pour de l'intrinsèque. (⊘) E3 (§13) :
si la dimension intrinsèque mesurée ≈ la dimension ambiante, mort.

**T10 — La CAM native (tout est paire clé-valeur).**
(†) L'adressage par balayage. Le routeur de K3 dépense 6,4 M de MAC **par couche par
token** pour simuler une consultation associative. (R) Un unique magasin associatif
matériel contenant poids, souvenirs et contexte, sans distinction. (A) Insertion sous
compétition. (×1000) O(1) énergétique par consultation en matériel CAM/PIM. (⊘) Si
l'énergie par consultation associative du matériel réel dépasse celle du balayage
matmul, mort.

**T11 — Le calcul réversible.**
(†) Le calcul dissipatif (chaque MAC efface de l'information, Landauer). (R) Dynamique
quasi réversible ; on n'efface qu'à la décision. (A) Ajustement de dynamiques unitaires.
(×1000) Sur l'énergie, borne thermodynamique. (⊘) L'accumulation d'erreur des chaînes
réversibles longues.

**T12 — Morphogenèse (croître au lieu d'entraîner).**
(†) Architecture fixée à la main puis remplie par SGD. Le symptôme dans le dépôt :
l'architecture vit dans un `config.json` externe que le lecteur refuse de deviner
(§3.3) — le plan n'est nulle part dans l'objet appris. (R) Un programme de développement
qui fait croître structure et paramètres ensemble (l'objet est son propre génome). (A)
Règles de croissance locales type NCA. (×1000) La recherche d'architecture devient
gratuite ; l'objet est auto-descriptif et auto-réparant. (⊘) Si les réseaux crûs
plafonnent structurellement sous les réseaux dessinés, mort.

**T13 — La société d'agents minuscules.**
(†) La passe avant monolithique. (R) Les 896 experts deviennent de vrais agents à
mémoire locale, communiquant par messages épars — le dépôt montre que le germe existe :
les scores du routeur sont des sigmoïdes **indépendantes**, pas un softmax — des
enchères, pas une distribution (`k3_ops.c:407`). (A) Crédit local par marché
d'enchères. (×1000) Communication éparse, parallélisme sans synchronisation globale.
(⊘) Si la différentiabilité de bout en bout s'avère irremplaçable pour le crédit.

**T14 — Codage prédictif intégral.**
(†) La propagation d'états complets. (R) Hiérarchie générative où seules les **erreurs**
circulent. Le dépôt en contient la version microscopique : la règle delta n'écrit que
l'erreur de prédiction β(v − Sᵀk). K3, lui, transporte 135 Go d'état et de description
par token, que le token soit surprenant ou non. (A) Minimisation locale de surprise.
(×1000) Le silence est gratuit : pas de nouvelle, pas d'octet. (⊘) Si le trafic
d'erreurs seul ne porte pas assez d'information pour le langage.

**T15 — L'intelligence sans nombres (échantillons et coïncidences).**
(†) L'arithmétique flottante déterministe. Le réductio du dépôt : un effort d'ingénierie
considérable pour rendre déterministe une addition flottante non associative (le
« contrat » de `k3_ops.c`) au service des tests — pendant que la connaissance elle-même
tolère 4 bits. (R) Trains d'événements binaires ; les grandeurs sont des fréquences.
(A) Hebbien sur coïncidences. (×1000) Un bit par événement, le bruit devient une
ressource d'exploration. (⊘) Si la variance tue les chaînes de raisonnement longues à
tout budget de redondance.

**T16 — L'interprète neuronal.**
(†) La séquence fixe de couches. (R) Le flux résiduel est une bande ; les couches sont
des **instructions** choisies par contenu. Le dépôt a déjà fait un pas : `k3_attn_res`
laisse chaque couche choisir quels blocs passés consommer. (A) Induction différentiable
de programmes. (×1000) Réutilisation de sous-programmes au lieu de 93 couches
dépliées ; profondeur adaptée au problème. (⊘) Si les interprètes appris échouent
systématiquement à réutiliser leurs sous-programmes.

**T17 — Thermodynamique de l'apprentissage.**
(†) La simulation numérique de dynamiques stochastiques. (R) Un substrat physique dont
les fluctuations *sont* l'échantillonneur ; les paramètres sont des couplages. (A)
Sculpture du paysage par renforcement local. (×1000) L'énergie de l'échantillonnage
tombe au plancher physique. (⊘) Le mur de précision/programmabilité des substrats
analogiques.

**T18 — L'épisodique d'abord.**
(†) La primauté du paramétrique. (R) Le corpus lui-même plus un index associatif
remplace les 1,45 To d'experts ; le paramétrique n'est qu'un *croquis* qui apprend à
interroger. (A) Construction d'index, linéaire dans les données — plus de run
d'entraînement. (×1000) Le coût capital de l'entraînement disparaît ; la connaissance
est éditable en place. (⊘) Si récupération + petit modèle n'atteint jamais la
généralisation compositionnelle du paramétrique — c'est mesurable aujourd'hui.

**T19 — Le monde comme mémoire.**
(†) Le système fermé qui doit tout contenir. (R) Des pointeurs vers l'environnement ;
ne stocker que ce qui est plus cher à ré-observer qu'à retenir. (A) Mise en cache
sélective des régularités du monde. (×1000) On ne paie plus le stockage de ce que le
monde stocke déjà. (⊘) La latence d'accès au monde rend le raisonnement interactif
impossible.

**T20 — Attracteurs compositionnels.**
(†) La représentation comme instantané vectoriel. (R) Les symboles sont des
trajectoires/attracteurs ; la liaison se fait par synchronisation de phase. (A)
Façonnage de bifurcations. (×1000) Robustesse au bruit par construction, réutilisation
de motifs dynamiques. (⊘) Si la capacité en attracteurs croît polynomialement et non
exponentiellement avec la dimension.

---

## 9. Retour au code : les anomalies (Axiome 8)

Chaque théorie ci-dessus a été formée *puis* confrontée au dépôt. Voici les anomalies —
les endroits où le code trahit une limite du paradigme.

**A1 — L'organe vestigial RoPE.** 24 couches MLA sans encodage positionnel — mais les
64 dimensions RoPE existent, sont projetées, mises en cache et notées dans le score
d'attention, jamais tournées (`k3_ops.c:337-339` ; `docs/ARCHITECTURE.md:83-87` : « les
supprimer changerait la largeur de tête de 192 à 128 et produirait silencieusement un
modèle différent »). C'est de l'ADN non codant architecturaux : l'histoire (la lignée
RoPE) fossilisée dans les formes de tenseurs, transportée à chaque token, pour rien.

**A2 — L'équilibrage qui détruit la localité.** Le routeur est entraîné à aplatir
l'usage des experts (Quantile Balancing) pour équilibrer la charge des GPU
d'entraînement. Conséquence mesurée à l'inférence : rétention LRU de 0,0 % sur sept
budgets consécutifs, 25,83 Go relus par token, un cache 48× plus grand n'achetant
rien (`docs/PERFORMANCE.md`). **L'objectif d'entraînement du paradigme combat
activement sa propre efficacité d'inférence.** L'industrie optimise pour son matériel
d'entraînement, puis paie l'addition à chaque token servi.

**A3 — Le fossé Belady.** Sur la trace réelle (100 096 requêtes), LRU plafonne à 36-49 %
là où la politique clairvoyante de Belady atteint 62-85 % à capacité égale. La marge est
la **prédictibilité inexploitée du modèle par lui-même** : rien dans l'architecture ne
sait, à la couche L−k, ce que la couche L demandera — alors que c'est largement
prédictible. Il manque une primitive d'anticipation de soi (T3).

**A4 — Le modèle « gelé » apprend déjà.** `k3_kda_step` est une descente de gradient en
ligne (règle delta, pas β) sur une mémoire associative linéaire, exécutée 69 fois par
token, en production, dans un modèle officiellement figé. La dichotomie
entraînement/inférence est déjà morte *à l'intérieur* du paradigme ; elle ne survit que
dans nos pipelines (T7).

**A5 — La virgule au prix du théorème.** `GB read/token` : 25,83, constant à l'octet
près sur sept budgets ; sortie identique au bit sur douze. Aucune adaptativité du coût à
la difficulté — le paradigme facture chaque token au tarif du pire (T5, T14).

**A6 — L'éparsité que le GPU ne voit pas.** Le noyau CPU saute les clés nulles
(`k3_ops.c:181,190,199`). Sur GPU cette branche est invisible et donc jamais
sélectionnée par l'évolution logicielle. Le matériel a filtré les mathématiques qu'on
s'est autorisées (Axiome 5).

**A7 — La précision sert le harnais, pas l'esprit.** Le « contrat flottant » (arbres de
réduction manuscrits, FMA interdit, `-ffp-contract=off`) existe pour que trois
implémentations s'accordent au bit près — une exigence de *vérification*, pendant que la
connaissance tolère 4 bits. Le déterminisme bit-exact est un artefact de notre besoin de
tester des systèmes chaotiques, pas une propriété de l'intelligence (T15).

**A8 — La densité des modèles plausibles-et-faux.** Sigmoïde sur la valeur non écrêtée,
ordre des nibbles, scores biaisés du routeur (§3.4) : trois corruptions silencieuses
documentées, chacune produisant un modèle qui « tourne et semble correct ». Une
représentation dont les voisins immédiats sont des mensonges convaincants est une
mauvaise représentation (Axiome 2).

**A9 — L'adressage au prix du contenu.** 590 M de MAC par token uniquement pour
*décider quoi lire* (`k3_ops.c:389-399`) — une CAM simulée par balayage exhaustif,
payée en algèbre linéaire (T10).

**A10 — La conditionnalité arrêtée à mi-chemin.** Le MoE a rendu la *connaissance*
conditionnelle (16/896 experts) mais pas le *squelette* : 108,81 Go de tronc relus
intégralement chaque token — 4,2× les octets des experts. Et deux experts partagés
tournent toujours, à pleine largeur : l'architecture se couvre contre sa propre
conditionnalité (`docs/ARCHITECTURE.md`).

**A11 — Deux espèces de mémoire coexistent déjà.** État récurrent fixe et avec perte
(626 Mo, KDA) contre cache KV croissant et sans perte (2,37 Mo/position, MLA). Le
paradigme n'a pas choisi ; il paie les deux. La coexistence est probablement le bon
choix — mais alors le spectre des échelles de temps devrait être un principe de
conception, pas un accident de deux mécanismes juxtaposés (T7).

**A12 — Le génome externe.** 1,56 To incapables de dire leur propre plan ; un JSON à
côté, et un lecteur qui refuse de deviner (`include/k3/k3_cfg.h`). L'objet appris n'est
pas auto-descriptif (T12).

---

## 10. Synthèse : les hypothèses mortes de l'IA actuelle

1. **« Le FLOP est le coût. »** Mort : le coût mesuré est l'octet déplacé. 41-61 % du
   temps mur en attente d'E/S à tous les budgets ; le FLOP est gratuit devant lui.
2. **« L'intelligence est dans les poids. »** Mourante : les poids sont une vue
   matérialisée redondante (4 bits suffisent) d'un générateur plus petit, et une partie
   du système apprend déjà sans eux (A4).
3. **« Inférence ≠ apprentissage. »** Morte à l'intérieur du modèle lui-même (A4).
4. **« Le coût par token est constant. »** Vraie dans le paradigme, et c'est un
   scandale (A5).
5. **« La précision numérique est essentielle. »** Elle est essentielle au harnais de
   test, pas à la fonction (A7).
6. **« La position doit être encodée. »** 24 couches NoPE disent non ; l'ordre peut
   venir de la récurrence ou de rien (A1).
7. **« La profondeur est une séquence fixe. »** Les attention residuals la dissolvent
   déjà en graphe adressé par contenu (A. `k3_attn_res`).
8. **« Attention = softmax global. »** 69 couches sur 93 disent non.
9. **« L'équilibrage des experts est une vertu. »** C'est une servitude du matériel
   d'entraînement, payée à chaque token d'inférence (A2).
10. **« La mémoire est adressée, le calcul adresse. »** L'inversion — une mémoire qui
    calcule — est la seule sortie du goulot mesuré (§4, §5).

---

## 11. Les mathématiques manquantes

Le paradigme actuel repose sur l'algèbre linéaire dense et le calcul différentiel. Les
théories du §8 exigent des outils qui n'existent qu'en fragments :

- **Complexité en octets déplacés.** Une théorie de la complexité où le coût élémentaire
  est le bit *transporté*, pas l'opération arithmétique. Ce dépôt est un théorème
  d'existence : deux algorithmes aux FLOP identiques y diffèrent de 1,7× par la seule
  allocation mémoire (`docs/PERFORMANCE.md`, « Allocation beats capacity »).
- **Capacité des mémoires superposées avec oubli.** Bornes d'interférence pour des états
  du type S = Σ βᵢ kᵢ⊗vᵢ sous décroissance diag(α) — la capacité *effective* d'une
  couche KDA en fonction du spectre d'oubli, pour T1/T7 et le dimensionnement de `RES`.
- **Rate-distortion des opérateurs.** Non pas « combien de bits pour ce signal » mais
  « combien de bits pour cette *fonction*, à distorsion fonctionnelle donnée ». C'est la
  formalisation de E1 et le fondement de T2 ; la borne MXFP4 (facteur 7,5 sans perte
  utile) en est le premier point expérimental.
- **Géométrie de l'information sur variétés de directions.** Le modèle calcule sur des
  produits de sphères (§3.2) ; il faut la statistique et la dynamique intrinsèques de
  ces variétés, pas celles de ℝⁿ (T9).
- **Théorie de l'auto-prédictibilité.** Quand un système peut-il prédire ses propres
  accès mémoire assez tôt pour les masquer ? Le fossé Belady (A3) mesure l'enjeu ; il
  manque le théorème qui dit quand il est comblable.
- **Composabilité d'opérations bruitées.** Des bornes de propagation d'erreur pour de
  longues chaînes d'opérations stochastiques (T15) et analogiques (T17) — la condition
  de survie de tout substrat non numérique.
- **Dynamique symbolique constructive.** Capacité et contrôle des attracteurs
  compositionnels (T20) : combien de symboles-trajectoires une dynamique de dimension D
  peut-elle porter, et comment les lier ?

---

## 12. Trois architectures candidates

Synthèses des vingt théories, par ordre de distance croissante au paradigme.

**C1 — La Machine Associative Continue** (T1 + T7 + T14, matériel de T10).
Tout opérateur du modèle devient une instance de `RES` (§5) avec sa constante d'oubli :
un spectre continu d'échelles de temps remplace la ségrégation
poids gelés / cache KV / état récurrent / optimiseur. Le « pré-entraînement » est le
régime lent du même mécanisme qui fait l'« in-context learning » en régime rapide. Sur
substrat PIM/memristif, S ne bouge jamais : le goulot du §4 disparaît par construction.
K3 en est déjà à 69/93 couches — C1 est la limite de ce gradient.

**C2 — Le Générateur** (T2 + T3 + T8).
Les poids deviennent procéduraux : un générateur compact matérialise les tuiles à la
demande, un prédicteur de trace (comblant le fossé Belady) préfabrique juste-à-temps, un
cache sémantique mémoïse ce qui se répète (90 % de la trace mesurée). C'est
l'architecture la plus continue avec l'existant : le dépôt entier — streaming, cache,
préchargement — en est déjà le système d'exploitation ; il ne lui manque que le
remplacement de la *table* par son *programme*.

**C3 — L'Interprète Géométrique** (T9 + T16 + T18).
Un état de faible dimension intrinsèque transporté sur une variété apprise ; des
opérateurs-instructions choisis par contenu (la profondeur devient un programme, non une
séquence) ; un magasin épisodique associatif remplaçant le gros du paramétrique. La
connaissance est éditable en place ; le calcul s'arrête quand la trajectoire converge —
le coût suit la difficulté.

---

## 13. Expériences minimales

Classées par coût. Les quatre premières sont exécutables sur ce dépôt, avec ses
fixtures et ses seuils comme instruments.

**E1 — Compressibilité d'un expert** *(réfute ou fonde T2/C2 ; coût : un GPU-jour)*
Prendre un expert routé (17 547 264 octets, MXFP4). Ajuster un générateur implicite
(réseau de coordonnées, ou n'importe quel programme) à reproduire ses trois matrices.
Critère de succès : **le seuil de 1e-6 que le dépôt impose déjà** à
`k3_matmul_mxfp4` contre la référence (`tests/unit/test_expert.c`), à taille de
générateur < 1 Mo (17× de compression au-delà du MXFP4). Si l'expert est
incompressible, T2 meurt proprement ; si dix experts partagent un générateur, le mur
des 1,45 To tombe.

**E2 — Prédictibilité du routage** *(réfute ou fonde T3 ; coût : quelques heures CPU)*
Le dépôt fournit la trace (`tests/fixtures/expert_trace.bin`, 100 096 requêtes) et le
simulateur (`tools/sim_cache.py`). Entraîner un prédicteur minuscule : depuis les
identifiants d'experts des couches L−k, prédire le top-16 de la couche L. Le plafond de
valeur est déjà mesuré : Belady bat LRU de 35 points à 128 Go. Si un prédicteur comble
la moitié du fossé, le préchargement prophétique vaut ~2× de débit sans toucher au
modèle ; s'il ne dépasse pas LRU, T3 meurt.

**E3 — Dimension intrinsèque du flux résiduel** *(éclaire T9/C3 ; coût : une passe
avant)* Instrumenter `k3_decoder_layer` pour déverser le flux résiduel (7 168 floats)
aux 93 couches sur un corpus varié ; estimer la dimension intrinsèque (TwoNN, MLE) par
couche. Si elle est de l'ordre de 10²-10³, l'ambiant coûte 10-70× l'intrinsèque et la
voie géométrique est ouverte ; si elle sature près de 7 168, T9 meurt.

**E4 — Le prix de la virgule** *(fonde T5 ; coût : une journée)* Ajouter une sortie
anticipée : projeter le flux résiduel sur `lm_head` toutes les k couches et mesurer à
quelle profondeur la décision (l'argmax) devient stable, token par token. Si la
distribution des profondeurs de stabilisation est fortement concentrée sur des valeurs
basses, le calcul adaptatif vaut un ordre de grandeur sur ce modèle précis — et le coût
constant (A5) est confirmé comme pur gaspillage.

**E5 — KDA partout** *(teste T7 ; coût : un fine-tuning)* Remplacer les 24 couches MLA
par des KDA et distiller. Si la généralisation en contexte s'effondre, le softmax global
garde un rôle irréductible et T7 est bornée ; si elle survit, le cache KV — la dernière
structure de données qui croît avec T — disparaît, et avec lui le O(T²).

**E6 — Capacité holographique contre capacité matricielle** *(dimensionne T1/C1 ;
coût : simulation pure)* À budget de bits égal, comparer la capacité de rappel d'un
état KDA (D×D floats par tête) et d'un magasin hypervectoriel (liaison circulaire) sous
la même charge associative et le même oubli. La théorie de T1 vit ou meurt sur cette
courbe.

**E7 — Le cache sémantique** *(teste T8 ; coût : une journée sur ce dépôt)* Mémoïser
au niveau (couche, entrée quantifiée) → sortie pendant un décodage réel, avec un seuil
de similarité, et mesurer le taux de réutilisation toléré par une dégradation de logits
< ε. La trace d'experts dit 90 % de répétitions au niveau grossier ; la question est de
savoir à quel niveau fin la répétition survit.

---

## 14. Où l'industrie entière pourrait se tromper

Quatre paris corrélés, tous hérités du même accident historique (le GPU), tous
falsifiables :

1. **Le pari du FLOP.** Toute la filière — puces, compilateurs, papiers — optimise une
   grandeur (l'opération arithmétique) dont ce dépôt démontre qu'elle n'est pas le
   coût. Si la complexité pertinente est l'octet déplacé, alors la hiérarchie
   mémoire-calcul actuelle est le problème, et le co-emplacement (PIM, CAM, memristif)
   n'est pas une optimisation : c'est le paradigme suivant.
2. **Le pari de la table.** Stocker la fonction valeur par valeur (1,56 To) plutôt que
   son générateur. E1 est bon marché et personne ne l'a fait sérieusement à l'échelle
   d'un expert de production.
3. **Le pari du gel.** Séparer un entraînement colossal d'une inférence figée, alors
   que le mécanisme d'apprentissage local tourne déjà dans le produit (A4). Si T7
   tient, le « run d'entraînement » n'est pas une phase : c'est un artefact
   comptable.
4. **Le pari de l'uniformité.** Équilibrer, densifier, régulariser — tout ce qui rend
   le calcul agréable aux GPU détruit la localité, la sparsité et l'anticipation
   (A2, A3, A6), c'est-à-dire exactement les trois ressources dont un système efficace
   aurait besoin. L'industrie pourrait être en train d'entraîner, à grands frais, la
   propriété qui l'empêche de servir à bas coût.

La conclusion honnête n'est pas que le Transformer est faux — il fonctionne, et ce
dépôt le fait fonctionner avec une rigueur admirable. C'est que le Transformer
fonctionne **comme la machine à vapeur fonctionnait** : magnifiquement, et avec, déjà
visibles dans ses propres tuyauteries — une règle d'apprentissage qui tourne dans un
modèle gelé, des dimensions mortes transportées à chaque token, un cache que le modèle
aveugle, 10¹⁰ bits déplacés pour 17 émis — les preuves que la thermodynamique qui le
remplacera est autre.

---

## Annexe : sources dans le dépôt

| affirmation | source |
|---|---|
| 135 Go déplacés/token (108,81 + 25,83) | `docs/PERFORMANCE.md`, `docs/ARCHITECTURE.md` |
| Sortie identique à l'octet sur 12 budgets | `docs/data/memory-ladder.tsv` |
| I/O = 41-61 % du temps mur | `README.md` « Storage is the whole game », `memory-ladder.tsv` (col. `io_share`) |
| LRU 0 % de rétention, 25,83 Go constants | `docs/PERFORMANCE.md`, `memory-ladder.tsv` |
| Fossé Belady/LRU (84,6 % vs 49,2 % à 128 Go) | `docs/data/expert-cache-capacity.txt` |
| Trace : 90 % de répétitions, 12,14 % du pool touché | `docs/data/expert-cache-capacity.txt` |
| Règle delta à l'inférence | `src/core/k3_ops.c:161-204` (`k3_kda_step`) |
| RoPE vestigial (noté, jamais tourné) | `src/core/k3_ops.c:337-339`, `docs/ARCHITECTURE.md:83-87` |
| Éparsité exploitée sur CPU | `src/core/k3_ops.c:181,190,199` |
| Contrat flottant bit-exact | en-tête de `src/core/k3_ops.c`, commentaires de `k3_matmul` |
| MXFP4 jamais déquantisé, 0,53 o/poids | `src/core/k3_ops.c:966-1043`, `docs/ARCHITECTURE.md` |
| Routeur : sigmoïdes indépendantes, 6,4 M MAC/couche | `src/core/k3_ops.c:374-434` |
| Asymétrie de quantisation tronc/experts (int4 : ~17 %, pires lignes 65 %) | `README.md` « Why the trunk is not quantised » |
| Config non devinée, architecture externe | `include/k3/k3_cfg.h`, `docs/ARCHITECTURE.md:22-25` |
| Magnitude effacée partout (RMSNorm, L2 sur q/k) | `src/core/k3_ops.c:74-82,604-614,657-662` |
| Attention residuals (profondeur molle) | `src/core/k3_ops.c:436-468,728-815` |
| Plancher de bruit 33 % | `docs/PERFORMANCE.md`, `docs/data/replication.tsv` |

*Document rédigé comme exercice de recherche fondamentale spéculative. Les mesures
citées appartiennent au dépôt ; les théories n'appartiennent encore à personne.*
