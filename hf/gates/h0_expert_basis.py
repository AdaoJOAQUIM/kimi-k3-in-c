#!/usr/bin/env python3
"""
H0 — Base commune + résidu de rang faible dans les experts d'un MoE.

QUESTION
--------
Les E matrices d'experts d'une couche s'écrivent-elles
    W_j = W_base + sum_r c_jr * B_r
avec R = nb de composantes de base << E ?

POURQUOI CA COMPTE
------------------
Les k experts routes voient le MEME vecteur d'entree h. Donc :

    sum_j g_j W_j h  =  (sum_j g_j) W_base h  +  sum_r (sum_j g_j c_jr) B_r h

=> R+1 produits matriciels au lieu de k.  Gain = k / (R+1).
Idem pour down_proj en sommant les intermediaires ponderes avant projection.
C'est le seul mecanisme qui reduit les FLOPs actifs SANS approximer.

METHODE
-------
Pour chaque (couche, projection) :
  1. Empiler les E matrices d'experts aplaties      -> X  (E x D)
  2. Gram G = X X^T                                  (E x E, peu couteux)
  3. Double-centrage de G == Gram des residus (W_j - W_moyen), sans former les residus
  4. Spectre propre du Gram centre -> energie par composante
  5. R(90/95/99%) + rang effectif (entropie spectrale)
  6. CONTROLE : meme pipeline sur des matrices aleatoires de normes appariees.
     Si R_reel ~ R_aleatoire, il n'y a pas de structure : H0 est refute.

USAGE
-----
    pip install torch safetensors huggingface_hub numpy

    python h0_expert_basis.py --model allenai/OLMoE-1B-7B-0924 --layers 0,7,15
    python h0_expert_basis.py --model Qwen/Qwen3-30B-A3B --layers 0,10,20,30,40
    python h0_expert_basis.py --model moonshotai/Kimi-Linear-48B-A3B-Instruct --layers 0,12,24

Ne telecharge que les shards contenant les couches demandees.
"""

import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

try:
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
except ImportError:
    sys.exit("pip install safetensors huggingface_hub numpy")


# Capture (couche, expert, projection) dans les schemas de nommage courants :
#   model.layers.{L}.mlp.experts.{E}.gate_proj.weight        (OLMoE, Qwen-MoE, DeepSeek)
#   model.layers.{L}.block_sparse_moe.experts.{E}.w1.weight  (Mixtral)
EXPERT_RE = re.compile(
    r"\.layers\.(?P<layer>\d+)\..*?experts\.(?P<expert>\d+)\.(?P<proj>[A-Za-z0-9_]+)\.weight$"
)


def load_index(model_id, revision, token):
    """Retourne (weight_map, is_sharded). Gere le cas mono-fichier."""
    try:
        path = hf_hub_download(model_id, "model.safetensors.index.json",
                               revision=revision, token=token)
        with open(path) as f:
            return json.load(f)["weight_map"], True
    except Exception:
        path = hf_hub_download(model_id, "model.safetensors",
                               revision=revision, token=token)
        with safe_open(path, framework="pt") as f:
            return {k: "model.safetensors" for k in f.keys()}, False


def discover(weight_map):
    """-> {layer: {proj: {expert: tensor_name}}}"""
    out = defaultdict(lambda: defaultdict(dict))
    for name in weight_map:
        m = EXPERT_RE.search(name)
        if m:
            out[int(m["layer"])][m["proj"]][int(m["expert"])] = name
    return out


def stack_experts(names_by_expert, weight_map, shard_cache, model_id, revision, token):
    """Empile les matrices d'experts en float32 -> (E, D) et la forme (d_out, d_in)."""
    experts = sorted(names_by_expert)
    rows, shape = [], None
    for e in experts:
        name = names_by_expert[e]
        shard = weight_map[name]
        if shard not in shard_cache:
            shard_cache[shard] = hf_hub_download(model_id, shard,
                                                 revision=revision, token=token)
        with safe_open(shard_cache[shard], framework="pt") as f:
            t = f.get_tensor(name)
        if shape is None:
            shape = tuple(t.shape)
        elif tuple(t.shape) != shape:
            raise ValueError(f"formes incoherentes: {t.shape} vs {shape}")
        rows.append(t.float().reshape(-1).numpy())
    return np.stack(rows), shape


def spectrum(X):
    """
    Spectre d'energie des residus (W_j - W_moyen), via double-centrage du Gram.
    Retourne (part d'energie commune, energies des composantes du residu, decroissantes).
    """
    G = X @ X.T                                   # (E, E)
    total = float(np.trace(G))
    E = G.shape[0]
    shared = float(G.sum()) / E / total if total > 0 else 0.0

    # double-centrage : Gram des residus, sans jamais former les residus
    rm = G.mean(axis=0, keepdims=True)
    cm = G.mean(axis=1, keepdims=True)
    Gc = G - rm - cm + G.mean()

    ev = np.linalg.eigvalsh((Gc + Gc.T) / 2)[::-1]
    return shared, np.clip(ev, 0.0, None)


def rank_at(energy, frac):
    """Nb de composantes portant `frac` de l'energie residuelle."""
    tot = energy.sum()
    if tot <= 0:
        return 0
    return int(np.searchsorted(np.cumsum(energy) / tot, frac) + 1)


def effective_rank(energy):
    """exp(entropie spectrale) — mesure continue, sans seuil arbitraire."""
    p = energy[energy > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def random_control(X, rng):
    """Meme pipeline sur des residus aleatoires de normes par expert appariees."""
    mean = X.mean(axis=0, keepdims=True)
    res_norms = np.linalg.norm(X - mean, axis=1, keepdims=True)
    R = rng.standard_normal(X.shape).astype(np.float32)
    R *= res_norms / np.maximum(np.linalg.norm(R, axis=1, keepdims=True), 1e-12)
    return spectrum(mean + R)


def main():
    ap = argparse.ArgumentParser(description="H0 — base commune des experts MoE")
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", default="0",
                    help="indices separes par des virgules, ou 'all'")
    ap.add_argument("--projections", default="all",
                    help="ex: gate_proj,up_proj,down_proj — defaut: toutes")
    ap.add_argument("--topk", type=int, default=16,
                    help="k du modele cible, pour le gain implique k/(R+1)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="h0_results.json")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    print(f"[H0] index de {args.model} ...", flush=True)
    weight_map, _ = load_index(args.model, args.revision, args.token)
    layers = discover(weight_map)
    if not layers:
        sys.exit("Aucun tenseur d'expert trouve. Experts fusionnes en un seul "
                 "tenseur ? Adapter EXPERT_RE ou desempiler d'abord.")

    if args.layers == "all":
        want = sorted(layers)
    else:
        want = [int(x) for x in args.layers.split(",") if x.strip()]

    shard_cache, results = {}, []
    hdr = f"{'couche':>6} {'proj':>12} {'E':>4} {'commun':>8} " \
          f"{'R90':>5} {'R95':>5} {'R99':>5} {'r_eff':>7} {'R90_alea':>9} {'gain':>7}"

    print(f"\n{hdr}\n{'-' * len(hdr)}", flush=True)

    for L in want:
        if L not in layers:
            print(f"  (couche {L} absente ou dense — ignoree)")
            continue
        projs = sorted(layers[L])
        if args.projections != "all":
            keep = {p.strip() for p in args.projections.split(",")}
            projs = [p for p in projs if p in keep]

        for proj in projs:
            try:
                X, shape = stack_experts(layers[L][proj], weight_map, shard_cache,
                                         args.model, args.revision, args.token)
            except Exception as exc:
                print(f"{L:>6} {proj:>12}   erreur: {exc}")
                continue

            shared, energy = spectrum(X)
            _, energy_rand = random_control(X, rng)

            r90, r95, r99 = (rank_at(energy, f) for f in (0.90, 0.95, 0.99))
            reff = effective_rank(energy)
            r90_rand = rank_at(energy_rand, 0.90)
            gain = args.topk / (r90 + 1)

            print(f"{L:>6} {proj:>12} {X.shape[0]:>4} {shared:>7.1%} "
                  f"{r90:>5} {r95:>5} {r99:>5} {reff:>7.1f} {r90_rand:>9} "
                  f"{gain:>6.2f}x", flush=True)

            results.append(dict(
                layer=L, projection=proj, n_experts=int(X.shape[0]),
                matrix_shape=list(shape), shared_energy_fraction=shared,
                R90=r90, R95=r95, R99=r99, effective_rank=reff,
                R90_random_control=r90_rand,
                implied_flop_gain=gain, topk=args.topk,
                residual_spectrum=[float(v) for v in energy[:64]],
            ))
            del X

    with open(args.out, "w") as f:
        json.dump(dict(model=args.model, revision=args.revision,
                       topk=args.topk, results=results), f, indent=2)

    print(f"\n[H0] ecrit dans {args.out}")
    if results:
        gains = [r["implied_flop_gain"] for r in results]
        sep = [r["R90"] < 0.5 * r["R90_random_control"] for r in results]
        print(f"[H0] gain implique : mediane {np.median(gains):.2f}x  "
              f"min {min(gains):.2f}x  max {max(gains):.2f}x")
        print(f"[H0] structure vs controle aleatoire : "
              f"{sum(sep)}/{len(sep)} (couche, projection) sous la moitie du controle")

    print("""
LECTURE
  R90 >= R90_alea         -> pas de structure. H0 REFUTE, retirer du blueprint.
  gain < 1.5x             -> vrai mais negligeable, ne pas implementer.
  gain > 3x avec R90 bien
  sous le controle        -> reel. Revoir a la hausse le budget de tous les etages,
                             et verifier si le rang faible degrade Gamma_util
                             (les sorties d'experts se rapprochent).

  La part 'commun' seule ne suffit pas : une part elevee avec R90 grand
  signifie un biais partage sans base partagee — aucun gain en FLOPs.
""")


if __name__ == "__main__":
    main()
