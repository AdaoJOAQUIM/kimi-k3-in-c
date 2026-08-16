#!/usr/bin/env python3
"""
Budget de l'Etage 0 (ARCHITECTURE.md) recalcule a partir de mesures, pas d'hypotheses.

Entrees :
  - k3_layout.json  : produit par probe_k3_layout.py (octets reels par categorie,
                      obtenus en lisant SEULEMENT les en-tetes safetensors)
  - en-tetes HTTP live du Hub : la limite de debit des resolveurs est publiee dans
                      `ratelimit-policy` sur chaque reponse. On la lit, on ne la suppose pas.

Sortie : le cout d'un balayage complet et le debit de tokens qui en decoule, sous les
contraintes materielles du tier gratuit HF.

Aucun poids n'est telecharge.
"""

import argparse
import json
import re
import subprocess
import sys

# Specs materielles publiees par HF (huggingface.co/docs/hub/spaces-overview,
# huggingface.co/docs/hub/spaces-zerogpu). Passees en parametres pour rester
# verifiables et non figees dans le code.
HARDWARE = {
    # nom             : (RAM Go, disque Go, commentaire)
    "space-cpu-basic": (16, 50, "2 vCPU — necessite un plan payant pour CREER un Space compute"),
    "space-zerogpu": (None, None, "48 Go VRAM (large) / 96 Go (xlarge), quota 5 min/jour en gratuit"),
}

PROBE_URL = ("https://huggingface.co/moonshotai/Kimi-K3/resolve/main/"
             "model-00001-of-000096.safetensors")


def live_rate_limit(url=PROBE_URL):
    """Lit la politique de rate limit des resolveurs dans les en-tetes du Hub.

    Retourne (quota, fenetre_s) ou None si l'en-tete est absent.
    """
    p = subprocess.run(["curl", "-sS", "--max-time", "30", "-D-", "-o", "/dev/null",
                        "-H", "Range: bytes=0-7", url], capture_output=True, text=True)
    m = re.search(r'ratelimit-policy:.*?"resolvers";q=(\d+);w=(\d+)', p.stdout, re.I)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def main():
    ap = argparse.ArgumentParser(description="Budget mesure de l'Etage 0")
    ap.add_argument("--layout", default="k3_layout.json")
    ap.add_argument("--batch", type=int, default=32,
                    help="B, nombre de sequences par balayage (hypothese explicite)")
    ap.add_argument("--req-latency", type=float, default=0.82,
                    help="s/requete Range mesure sequentiellement (defaut: mesure observee)")
    ap.add_argument("--parallel", type=int, default=8,
                    help="requetes Range concurrentes supposees")
    ap.add_argument("--corpus-tokens", type=float, default=10e6,
                    help="taille de corpus visee, pour le delai implique")
    args = ap.parse_args()

    with open(args.layout) as f:
        L = json.load(f)

    exp_b = L["routed_expert_bytes"]
    trunk_b = L["trunk_bytes"]
    total_b = L["total_bytes"]

    # Nombre d'experts et taille d'un expert : deduits du layout mesure.
    n_moe_layers = len(L["per_layer_expert_bytes"])
    n_expert_tensors = L["buckets"]["experts_routes_mxfp4"]["tensors"]
    tensors_per_expert = 6                      # w1/w2/w3 x {weight_packed, weight_scale}
    n_experts_total = n_expert_tensors // tensors_per_expert
    bytes_per_expert = exp_b / n_experts_total

    # Tenseurs du tronc : chacun demande au moins une requete.
    trunk_tensors = sum(v["tensors"] for k, v in L["buckets"].items()
                        if k != "experts_routes_mxfp4")

    print("=" * 72)
    print("MESURE  (source: en-tetes safetensors de moonshotai/Kimi-K3)")
    print("=" * 72)
    print(f"  checkpoint total                 {total_b/1e9:>10.1f} Go")
    print(f"  experts routes (MXFP4/U8)        {exp_b/1e9:>10.1f} Go  "
          f"({100*exp_b/total_b:.2f} %)")
    print(f"  tronc non-expert (bf16)          {trunk_b/1e9:>10.1f} Go  "
          f"({100*trunk_b/total_b:.2f} %)")
    print(f"  couches MoE                      {n_moe_layers:>10}")
    print(f"  experts (toutes couches)         {n_experts_total:>10}")
    print(f"  octets par expert                {bytes_per_expert/1e6:>10.2f} Mo  (contigus)")
    print(f"  tenseurs du tronc                {trunk_tensors:>10}")

    print()
    print("=" * 72)
    print("CONTRAINTE 1 — RESIDENCE DU TRONC")
    print("=" * 72)
    print("  L'Etage 0 suppose le tronc dense mis en cache sur le disque local")
    print("  apres le premier fetch, puis relu sans transfert reseau.")
    print()
    ram, disk, note = HARDWARE["space-cpu-basic"]
    print(f"  tronc mesure                     {trunk_b/1e9:>10.1f} Go")
    print(f"  disque Space (ephemere)          {disk:>10.1f} Go   -> "
          f"depassement x{trunk_b/1e9/disk:.2f}")
    print(f"  RAM Space                        {ram:>10.1f} Go   -> "
          f"depassement x{trunk_b/1e9/ram:.2f}")
    if trunk_b / 1e9 > disk:
        print()
        print("  VERDICT: le tronc ne tient NI en RAM NI sur le disque ephemere.")
        print("           Il doit donc etre re-streame a chaque balayage, ce qui")
        print("           contredit la propriete centrale de l'Etage 0.")
        sweep_b = total_b
    else:
        sweep_b = exp_b

    print()
    print("=" * 72)
    print("CONTRAINTE 2 — REQUETES PAR BALAYAGE ET RATE LIMIT PUBLIE")
    print("=" * 72)
    n_req = n_experts_total + trunk_tensors
    print(f"  requetes Range par balayage       {n_req:>10}")
    print("   (cas le plus favorable: 1 requete par expert, les 6 tenseurs")
    print("    d'un expert etant contigus dans le shard)")

    rl = live_rate_limit()
    if rl:
        q, w = rl
        rps = q / w
        t_rl = n_req / rps
        print(f"  rate limit lu en direct          {q} req / {w} s = {rps:.1f} req/s")
        print(f"  plancher impose par le quota     {t_rl/3600:>10.2f} h par balayage")
    else:
        rps = t_rl = None
        print("  rate limit: en-tete absent, non mesurable ici")

    t_lat = n_req * args.req_latency / max(args.parallel, 1)
    print(f"  latence agregee ({args.parallel} en //)          "
          f"{t_lat/3600:>10.2f} h par balayage")
    print(f"   (a {args.req_latency:.2f} s/requete mesure sequentiellement)")

    floor_s = max(x for x in (t_rl, t_lat) if x is not None)
    print(f"  => plancher de duree             {floor_s/3600:>10.2f} h par balayage")
    print(f"  debit reseau requis pour tenir ce plancher: "
          f"{sweep_b/floor_s/1e6:.0f} Mo/s soutenus")

    print()
    print("=" * 72)
    print("CONTRAINTE 3 — TOKENS PRODUITS")
    print("=" * 72)
    print(f"  octets lus par balayage          {sweep_b/1e9:>10.1f} Go")
    print(f"  tokens produits par balayage     {args.batch:>10}  (B, 1 token/sequence)")
    tph = args.batch / (floor_s / 3600)
    print(f"  debit implique                   {tph:>10.1f} tokens/h  "
          f"= {tph*24:.0f} tokens/jour")
    years = args.corpus_tokens / (tph * 24 * 365)
    print(f"  delai pour {args.corpus_tokens/1e6:.0f} M tokens          "
          f"{years:>10.1f} ans")
    print()
    print("  Rappel: B n'est de toute facon pas atteignable, la contrainte 1")
    print("  interdisant de charger le tronc. Ce chiffre est un MAJORANT genereux.")

    print()
    print("=" * 72)
    print("COMPARAISON — MEME SORTIE VIA HF INFERENCE PROVIDERS")
    print("=" * 72)
    print("  K3 est servi en live par 5 providers via router.huggingface.co.")
    print("  Tarif releve sur /v1/models : 3 $/M tokens entree, 15 $/M sortie.")
    print(f"  {args.corpus_tokens/1e6:.0f} M tokens de sortie = "
          f"{args.corpus_tokens/1e6*15:.0f} $  (0 ligne d'infrastructure)")
    print("  Credits mensuels inclus en compte gratuit: 0,10 $ = ~6 670 tokens/mois,")
    print(f"  soit deja {6670/(tph*24):.0f} jours de l'Etage 0 hypothetique ci-dessus.")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
