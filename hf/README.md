# `hf/` — intégration Hugging Face

Ce dossier contient le travail de la Phase 0 d'`ARCHITECTURE.md` : les gates
mesurés avant toute construction.

- **`GATES.md`** — le rapport. À lire en premier.
- **`ARCHITECTURE.md`** — le brief d'origine, archivé tel quel pour référence.
- **`gates/`** — les scripts et leurs sorties. Chaque chiffre de `GATES.md` sort
  d'un de ces scripts ; aucun ne télécharge de poids de modèle.

| script | ce qu'il mesure |
|---|---|
| `h0_expert_basis.py` | H0 : base commune de rang faible dans les experts (fourni, non modifié) |
| `probe_k3_layout.py` | répartition exacte des 1,56 To de K3, via en-têtes safetensors en HTTP Range |
| `etage0_budget.py` | coût d'un balayage complet de l'Étage 0 sous les contraintes HF mesurées |
| `http_engine_budget.py` | coût par token du moteur de ce repo si le checkpoint vivait sur le Hub |

## État des gates

| gate | verdict |
|---|---|
| F0 — contractuel | **négatif** : un compte gratuit ne peut pas créer de Space compute |
| H0 — base de rang faible | **réfuté** : 9/9, `R90` ≥ contrôle aléatoire, gain 0,14× |
| Étage 0 | **fermé** par trois limites indépendantes |

Détail et chiffres bruts dans `GATES.md`.
