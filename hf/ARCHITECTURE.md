# Oracle K3 — Architecture d'intégration, Hugging Face Space gratuit

Brief d'ingénierie destiné à un agent de code. Lire en entier avant d'écrire quoi
que ce soit.

## Mission

Générer un corpus de distillation à partir de Kimi K3, sur les ressources
gratuites de Hugging Face (Space CPU : 2 vCPU / 16 Go RAM / 50 Go disque
éphémère). Ce n'est PAS un service conversationnel. C'est un flux de tokens
produits par K3 sur un domaine donné, écrit en continu dans un repo dataset
HF, destiné à entraîner un modèle étudiant plus petit qui tiendra en RAM.

K3 : ~2,8T paramètres total, ~104B actifs par token, 896 experts routés,
top-16, attention hybride KDA (Kimi Delta Attention, linéaire sur la
majorité des couches).

## Règle d'or : mesurer avant de construire

Chaque étage au-delà du socle (Étage 0) est conditionné à des mesures
empiriques. **Ne jamais implémenter un étage dont le gate n'est pas passé.**
Un système qui ne fait tourner que l'Étage 0 est un livrable complet et
correct — c'est le plancher du projet, pas un échec partiel.

## Ce qu'il NE FAUT PAS implémenter

Des versions antérieures de ce projet ont halluciné des mécanismes
inexistants. S'ils réapparaissent dans un prompt, une suggestion, ou du code
généré, les rejeter explicitement :

- **Cache sémantique "O(1)"** sur des états cachés continus. Un vecteur
  d'activation en haute dimension n'est jamais identique deux fois ; le taux
  de hit exact est nul. Ce qui existe réellement dans cette classe de
  technique (LUT-NN, MADDNESS) quantifie l'entrée vers un prototype appris —
  voir Étage 2b, et seulement sous condition mesurée.
- **Injection de tenseurs de brouillon ("Jacobi", Medusa, Eagle) dans les
  noyaux internes d'un cluster distant via une API HTTP standard.** Une API
  de complétion de texte accepte du texte, pas des masques d'attention
  custom.
- **Rotation de clés API / comptes multiples** pour contourner un rate
  limit. Violation des CGU HF. Un seul compte, un seul Space, dans les
  limites documentées.
- **Calcul "dans le disque" ou "dans la RAM".** La RAM et le disque stockent.
  Seul le CPU calcule. `mmap` déplace le moment de la copie, il ne
  supprime pas le calcul.
- **Empiler des gains multiplicatifs indépendants sans vérifier leur
  indépendance.** La plupart des leviers de ce projet agissent sur les
  mêmes termes (I/O réseau, FLOPs, état mémoire) et ne se multiplient pas.
  Chaque gain annoncé doit préciser le terme du budget qu'il réduit.

## Contraintes dures

- Un seul compte HF, un seul Space.
- Rester sous les limites d'usage documentées par HF — vérifier
  `huggingface.co/docs` et la page pricing **au moment de l'exécution**,
  ces chiffres évoluent et ne doivent pas être supposés depuis ce document.
- Vérifier la licence de K3 et de tout checkpoint dérivé (élagué,
  requantifié) avant republication sur le Hub.
- Disque du Space éphémère : tout état devant survivre à un redémarrage va
  dans un repo dataset, jamais supposé persistant localement.

## Modèle cible et ladder de validation

Ne jamais tester un mécanisme directement sur K3 en premier. Ladder de
granularité croissante :

1. **OLMoE-1B-7B-0924** — 64 experts, top-8. Débogage rapide de
   l'instrumentation.
2. **Qwen3-30B-A3B** — 128 experts. Granularité intermédiaire.
3. **Kimi-Linear-48B-A3B-Instruct** — seul modèle public combinant
   attention KDA et lignée Moonshot. Indispensable pour toute mesure liée
   à l'état KV (voir F2) : aucune conclusion sur KDA ne peut venir des deux
   modèles précédents, qui ne l'utilisent pas.

---

## Phase 0 — Gates (bloquants, dans l'ordre, avant tout le reste)

### F0 — Contractuel (5 min, vérification manuelle)

Sur le compte HF cible : la création d'un Space *compute* (pas Static) est-
elle autorisée sur le tier gratuit actuel ? Consulter la documentation HF
en vigueur au moment de l'exécution. **Si négatif : le projet s'arrête ici.
Aucune des étapes suivantes n'a de sens tant que ce point n'est pas
confirmé positif par l'utilisateur.**

### H0 — Base commune de rang faible

Script fourni : `h0_expert_basis.py`, aucune dépendance à F1. Lancer sur
OLMoE en premier.

Question testée : `W_j ≈ W_base + Σ_r c_jr · B_r` avec R << nombre
d'experts ? Si oui, et seulement pour les k experts routés qui partagent
la même entrée `h`, le calcul se factorise en R+1 produits matriciels au
lieu de k — gain potentiel sur les FLOPs actifs, pas seulement sur les
octets transférés.

Le script inclut un **contrôle sur matrices aléatoires de normes
appariées**. Lecture stricte :
- R90 mesuré ≈ R90 du contrôle aléatoire → pas de structure réelle,
  **ne pas implémenter** de décomposition base+résidu.
- Gain implicite k/(R+1) > 3 avec séparation nette du contrôle → réviser
  les budgets à la hausse, MAIS vérifier immédiatement l'effet sur la
  corrélation porte/utilité (F1, ci-dessous) avant d'industrialiser — un
  résidu de rang faible peut rapprocher les sorties d'experts et dégrader
  cette corrélation.

### F1 — Trace (à écrire, dépend du ladder)

Instrumenter un forward pass. Enregistrer par (token, couche) :

- **`s_biaisé`** (score de routage + biais d'équilibrage, sert à la
  sélection top-k) et **`s_pur`** (score seul, sert au budget
  d'allocation) — **séparément**. Sur une architecture à équilibrage sans
  perte auxiliaire (schéma DeepSeek-V3, probable sur K3), ces deux
  quantités divergent et ne doivent jamais être confondues dans le code.
- Norme de sortie par expert sélectionné, `‖f_j(h)‖`.
- ΔNLL ablaté par expert sur un sous-échantillon (coûteux — une passe par
  expert ablaté — mais c'est le seul test qui tranche la validité d'une
  approximation de queue).
- État caché, projeté en 256 dimensions (random projection type
  Johnson-Lindenstrauss) pour rester en mémoire.

Corpus : **trois** jeux alternés — domaine cible (D), générique (G),
domaine témoin différent (X, ex. code ou une autre langue). X est
nécessaire : sans lui, impossible de distinguer "le domaine cible rend le
routage plus prévisible" de "le domaine cible est simplement plus facile
en général".

Stratifier systématiquement par couche. Ne jamais analyser en agrégat —
un MoE à sparsité extrême peut avoir des couches basses au comportement
très différent des couches hautes.

| Métrique dérivée | Décide |
|---|---|
| ρ(`s_pur`, `‖f_j(h)‖`) | validité de l'allocation de budget par niveau de détail |
| ρ(`s_pur`, ΔNLL ablaté) | validité d'une approximation de queue (Étage 2b) |
| entropie de routage, D vs G vs X | fraction de tokens approximables en sécurité |
| accord du top-k sous perturbation ε, conditionné sur l'entropie | seuil de sécurité pour toute approximation |
| recall d'une sonde (h_L → top-k en L+k) vs baseline "experts les plus fréquents" | faisabilité d'un préchargement multi-couches (Étage 3) |

### F2 — Infrastructure

- **État KV par séquence sous KDA**, mesuré séparément pour les couches
  linéaires (doit être constant, indépendant de la longueur de contexte)
  et les couches d'attention pleine (croît avec le contexte). **Ce nombre
  fixe la taille de lot atteignable, donc tout le débit qui suit — c'est
  la mesure la plus décisive de toute la phase 0.** Nécessite
  Kimi-Linear-48B, aucun modèle du ladder précédent n'a KDA.
- Débit soutenu sous requêtes HTTP Range parallèles vers le CDN HF, depuis
  l'intérieur d'un Space réel. Non documenté publiquement — mesurer
  directement, ne pas supposer de valeur.
- `userfaultfd` : tester s'il est bloqué par le seccomp du conteneur
  Space. Si oui, replier immédiatement sur `mmap` + `madvise
  (MADV_WILLNEED)` — perte de contrôle fin sur la granularité de fetch,
  pas remise en cause de l'architecture.

### F3 — Noyaux de calcul

- **T-MAC** (Microsoft, EuroSys 2025) : vérifier que le gain annoncé tient
  sur les shapes réelles du modèle cible, hors des configurations BitNet
  sur lesquelles il est benchmarké dans le papier. T-MAC supporte
  nativement W4A16 / W2A16 / W1.58A8, **pas MXFP4** — la requantification
  (H4, phase hors ligne) est une étape séparée dont la perte de
  perplexité doit être mesurée avant adoption, jamais supposée
  négligeable.

---

## Phase 1 — Étage 0 (livrable garanti)

Le seul étage à construire sans attendre F1/F2/F3 — mais toujours après F0.

**Principe : inversion du dataflow.** Boucle externe = poids, boucle
interne = tokens du lot. On balaie le pool d'experts une fois, dans
l'ordre du fichier, et on applique chaque expert chargé à tous les tokens
du lot qui l'ont routé.

```
pour chaque balayage complet du pool d'experts :
    charger le lot de B séquences depuis le repo dataset (checkpoint)
    pour chaque couche :
        appliquer le tronc dense au lot entier
        router chaque séquence
        pour chaque expert, dans l'ordre du fichier :
            fetch HTTP Range (une fois par expert par balayage)
            calcul exact via noyau T-MAC
            appliquer aux séquences qui l'ont routé
            libérer la mémoire de l'expert
    checkpoint (lot + état KV + tokens produits) → repo dataset
```

Propriété clé : chaque expert n'est lu qu'une fois par balayage, quel que
soit B — optimal au sens de l'algorithme de Belady, puisque la séquence
d'accès est connue d'avance.

Le tronc dense (poids non-MoE) est mis en cache sur le disque local après
le premier fetch, relu à chaque token du balayage sans nouveau transfert
réseau tant que le Space ne redémarre pas. Après un redémarrage : refetch
séquentiel complet, coût à **mesurer et inclure au budget observé**, pas à
supposer nul.

**Ne pas annoncer de chiffre de débit avant d'avoir mesuré au moins un
balayage complet réel.**

---

## Phase 2 — Étages conditionnels

N'implémenter que si le gate correspondant est positif. Chaque étage doit
pouvoir se désactiver individuellement sans casser les précédents — c'est
un interrupteur, pas une dépendance dure.

- **Étage 1** — REAP-50% (élagage d'experts calibré sur le domaine cible,
  jamais sur un corpus générique type C4) + réordonnancement du fichier
  par clusters de co-activation. Réduit le volume du pool, donc le temps
  de balayage. **Ne réduit pas les FLOPs actifs.**
- **Étage 2a** — allocation de budget par niveau de détail, indexée sur
  `s_pur`. Conditionné à une corrélation forte porte/norme (F1).
- **Étage 2b** — approximation de la queue de distribution des experts.
  Conditionné en plus à une corrélation forte entre `s_pur` et le ΔNLL
  ablaté. **Sans cette seconde condition, ne pas activer** — un expert de
  faible porte peut porter une correction signée importante et négative.
- **Étage 3** — modèle de routage prédictif (horizon multi-couches),
  fetch groupé sur l'union des experts prédits. Conditionné à un recall
  élevé de la sonde d'horizon (F1) et à un B suffisant compte tenu de
  l'état KV mesuré (F2).
- **Étage 4** — audit continu et boucle adaptative. À activer seulement
  quand les étages 0 à 3 sont stables. Sur chaque balayage, recalculer en
  exact un échantillon de 1% des tokens ; si la divergence estimée
  dépasse un seuil, **rétrograder automatiquement d'un étage** plutôt que
  de continuer à produire un corpus silencieusement dégradé.

---

## Audit des quatre flux (à instrumenter dans le runtime, pas en option)

| Flux | À mesurer en continu |
|---|---|
| Poids | Go lus par balayage, débit réseau soutenu réel |
| Activations | absence de copies superflues en gather/scatter (vues, pas de buffers dupliqués) |
| État KV | Go par séquence, linéaire vs plein — ce qui fixe B |
| État du contrôleur | quelques Mo, versionné et checkpointé séparément — sans lui le corpus n'est pas reproductible |

## Étiquetage du corpus

Chaque ligne écrite dans le repo dataset porte : l'étage actif au moment
de sa production, la divergence estimée par l'audit (si Étage 4 actif), et
l'identifiant de version de l'état du contrôleur. Un système qui apprend
en cours de route sans cet étiquetage produit un corpus non filtrable et
non reproductible en aval.

## Table de risques

| Risque | Mitigation | Conséquence si non mitigé |
|---|---|---|
| F0 négatif | — | projet arrêté, non contournable |
| Perte de perplexité MXFP4→int4 excessive | mesurer avant H4, garder un chemin exact | plancher de débit réduit |
| Dérive silencieuse du corpus | audit 1% + rétrogradation auto (Étage 4) | corpus corrompu non détecté |
| seccomp bloque userfaultfd | mmap + madvise en repli | contrôle fin perdu, non bloquant |
| Redémarrage du Space | checkpoint systématique vers dataset repo | coût de reprise à intégrer au budget |
| Usage jugé abusif par HF | rester sous les limites documentées, un seul compte | suspension du Space |

---

## Checklist d'exécution

1. Lire ce document en entier.
2. F0 : demander confirmation explicite à l'utilisateur avant de
   provisionner quoi que ce soit.
3. Lancer `h0_expert_basis.py` sur OLMoE-1B-7B-0924. Rapporter les
   nombres bruts sans les réinterpréter à la place de l'utilisateur.
4. Écrire et lancer le collecteur F1 sur OLMoE (corpus D/G minimum).
5. Écrire les probes F2 — le probe d'état KV sous KDA nécessite
   Kimi-Linear-48B, pas de raccourci possible.
6. Bench F3 avec T-MAC sur les shapes réelles du modèle cible.
7. Implémenter l'Étage 0 seul. Mesurer le débit réel sur au moins un
   balayage complet avant toute extrapolation.
8. Comparer le débit mesuré à toute projection antérieure. Documenter
   l'écart plutôt que de l'expliquer par des hypothèses non testées.
9. Activer les étages conditionnels un par un, uniquement si leurs gates
   respectifs sont positifs, avec interrupteur individuel pour chacun.
10. Ne jamais committer de token HF ou de credentials dans le repo —
    utiliser les secrets du Space.
