# Points de rupture : ce qui manque pour déplacer le paradigme industriel

*Troisième volet, après [`post-transformer.md`](post-transformer.md) (les théories) et
[`experiments.md`](experiments.md) (les mesures). Celui-ci pose une question différente :
non pas « quelle architecture viendra après », mais **« qu'est-ce qui manque
concrètement pour que quoi que ce soit vienne après »**.*

---

## 1. La mauvaise cible

Le Transformer n'est pas destructible, parce que ce n'est plus une architecture — c'est
une **prise de courant**.

La preuve est dans le dépôt disséqué par les deux documents précédents. Kimi K3 :

- 69 couches sur 93 ne font **pas** d'attention softmax (récurrence linéaire KDA) ;
- 24 couches n'encodent **pas** la position (NoPE — et les 64 dimensions RoPE
  subsistent, projetées et notées, jamais tournées) ;
- le flux résiduel n'est plus une séquence mais un **graphe adressé par contenu**
  (attention residuals : chaque couche choisit par softmax quels blocs précédents
  consommer) ;
- la connaissance n'est plus dans le réseau mais dans 1,45 To streamés depuis un disque.

Il ne reste presque rien de « Attention Is All You Need ». Et personne n'appelle ça une
révolution — on appelle ça un Transformer. Le paradigme ne meurt pas de ses
challengers : **il les digère**. Mamba est devenu une couche hybride. Le MoE est devenu
standard. RoPE est devenu vestigial *à l'intérieur du même modèle*, et le champ n'a pas
changé de nom.

Conséquence méthodologique : attaquer par « une meilleure architecture » est perdu
d'avance. C'est le seul axe où le capital des acteurs en place compose.

---

## 2. La vraie cible : trois actifs, pas une idée

Ce qui est destructible, ce sont les trois choses qui constituent la *structure
économique* du paradigme — chacune étant un choix historique, pas une loi.

| actif | ce qui le protège | ce qui le tue |
|---|---|---|
| **Le run d'entraînement** (~10⁸ $, une poignée d'acteurs capables) | la backpropagation hors-ligne par lots comme seule voie d'apprentissage connue à l'échelle | une règle d'apprentissage locale — qui tourne **déjà** dans K3, 69 fois par token (`k3_kda_step`, `src/core/k3_ops.c:161-204`), dans un modèle officiellement gelé |
| **Le checkpoint comme actif** (1,56 To de table matérialisée) | l'hypothèse tacite que la fonction est incompressible | un générateur compact qui la re-calcule à la demande (T2/C2) |
| **Le FLOP comme unité de compte** (toute la filière puces, benchmarks, et papiers) | personne ne mesure autre chose | la mesure réelle : **l'octet déplacé** — 135 Go par token pour 17 bits émis, 41 à 61 % du temps mur passé à attendre le disque à tous les budgets |

Ces trois actifs partagent une propriété : le capital investi dedans devient un
**passif** le jour où ils tombent, pas un atout reconvertible.

---

## 3. Ce qui manque, par rapport levier/coût

### ① Un théorème qui n'existe pas : rate-distortion pour les *fonctions*

On sait formaliser « combien de bits pour ce signal, à distorsion donnée ». On ne sait
pas formaliser « combien de bits pour cette **fonction**, à distorsion *fonctionnelle*
donnée ». Sans cet outil, on est structurellement incapable de dire si 1,56 To est mille
fois trop gros ou déjà minimal.

C'est le maillon manquant le plus décisif de toute la liste, et c'est des mathématiques,
pas du capital. Premier point expérimental disponible : MXFP4 démontre un facteur 7,5
sans perte utile (0,53 octet par poids, jamais déquantisé) — la borne inférieure, elle,
est inconnue.

### ② Une expérience à un GPU-jour que personne n'a faite

Prendre **un** expert routé (17 547 264 octets, MXFP4) et tenter d'y ajuster un
générateur implicite de moins de 1 Mo, au seuil de 1e-6 que le dépôt s'impose déjà à
lui-même (`tests/unit/test_expert.c`).

- Si ça marche : les 1,45 To sont une *vue matérialisée*, le moat est un artefact de
  rendu, et le mur d'E/S mesuré disparaît par construction.
- Si ça échoue proprement : toute la voie T2/C2 meurt et on a économisé une décennie de
  spéculation.

C'est l'expérience au meilleur rapport conséquence/coût de tout ce corpus. Voir §5 pour
pourquoi elle n'est pas faite.

### ③ Une règle locale qui tienne à l'échelle

Elle existe déjà en production, dans un modèle officiellement figé — c'est l'anomalie A4
du premier document. Ce qui manque n'est pas le mécanisme mais sa **borne** : la preuve
qu'un empilement de règles delta atteint la généralisation compositionnelle en contexte
que le softmax global fournit.

L'expérience honnête est spécifiée (E5) : remplacer les 24 couches MLA de K3 par des KDA
et distiller. Si la généralisation survit, le cache KV — la dernière structure de données
qui croît avec la longueur du contexte — disparaît, et le O(T²) avec lui.

### ④ Un substrat où le calcul va à la mémoire

La physique existe (memristif, processing-in-memory, CAM). Ce qui manque, ce sont les
**bornes de composabilité** : combien d'opérations analogiques bruitées peut-on enchaîner
avant que l'accumulation d'erreur détruise une chaîne de raisonnement ?

Sans ce théorème, aucun industriel ne signe un pari matériel à sept ans — et sans le
matériel, la primitive `RES` du premier document reste une simulation coûteuse sur des
machines conçues pour autre chose. C'est un blocage circulaire classique : l'algorithme
attend le substrat, le substrat attend l'algorithme.

### ⑤ Un tableau de score

Tant que le classement de référence est « capacité à coût illimité », un paradigme qui
gagne sur l'efficacité **ne peut pas être vu en train de gagner**. Il n'existe aucune
métrique acceptée d'intelligence par joule, ni par octet déplacé.

C'est le manque le moins cher à combler et probablement le plus structurant : une
industrie qui optimise la mauvaise grandeur est invulnérable tant que personne ne mesure
la bonne, et devient fragile le jour où le classement change d'axe.

### ⑥ Une tête de pont

Les industries ne meurent pas frontalement ; elles meurent par le bas. Une architecture
post-Transformer sera d'abord *moins bonne partout*. Il lui faut le marché où ses
bizarreries — pas de run d'entraînement, adaptation continue, coût proportionnel à la
difficulté du token, tient sur un appareil — comptent davantage que le score brut.

Ce marché n'est pas identifié, et c'est un travail d'analyse, pas de recherche.

---

## 4. La contre-plaidoirie honnête

Trois raisons sérieuses de penser que rien de tout cela n'arrivera. Elles doivent
figurer ici, sinon ce document est une brochure et non une analyse.

**La leçon amère.** Trente ans d'histoire disent que toute tentative d'être malin perd
contre l'échelle brute et le calcul. Chaque item du §3 est une tentative d'être malin.

**L'absorption.** Le paradigme ne se défend pas, il avale. Toute primitive qui
fonctionne sera une couche hybride dans un Transformer en dix-huit mois, et le champ
n'aura pas changé de nom. K3 en est la démonstration vivante : il est déjà
majoritairement non-attentionnel et personne n'a rien remarqué.

**L'asymétrie d'incitation.** L'expérience ① est bon marché — mais l'entreprise qui
prouverait que son checkpoint est compressible détruirait son propre bilan.

---

## 5. Le point aveugle

De la contre-plaidoirie ci-dessus découle la seule ouverture réelle :

> **L'expérience qui abîmerait le plus l'industrie actuelle est celle que seule
> l'industrie peut mener à bas coût, et qu'elle n'a exactement aucune raison de
> mener.**

C'est là, et nulle part ailleurs, que l'opportunité persiste. Il reste des expériences
décisives, peu coûteuses, réalisables avec du matériel ordinaire, que personne de
solvable n'a intérêt à conduire. Elles sont listées au §13 du premier document et au §3
d'ici.

---

## 6. Le pari

Si un seul mouvement devait être fait, ce ne serait pas une architecture. Ce serait une
**mesure**.

Publier le tableau de score en octets déplacés et en joules par unité de capacité,
appliqué aux modèles existants, avec la méthodologie de ce dépôt : plancher de bruit
annoncé *avant* les résultats (33 % ici, `docs/PERFORMANCE.md`), données brutes jointes,
et la règle explicite « si une table et son fichier de données divergent, le fichier a
raison ».

Une industrie qui optimise la mauvaise grandeur est invulnérable tant que personne ne
mesure la bonne. Elle devient fragile le jour où le classement change d'axe — et changer
l'axe coûte infiniment moins cher que changer l'architecture.

---

*Document spéculatif de recherche fondamentale. Les mesures citées appartiennent au
dépôt et sont vérifiées dans [`experiments.md`](experiments.md) ; les jugements
stratégiques n'engagent que leur auteur.*
