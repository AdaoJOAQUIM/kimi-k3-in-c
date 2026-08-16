#!/usr/bin/env python3
"""
Ce que couterait le moteur de CE repo si le checkpoint vivait sur le Hub HF
au lieu d'un disque local, lu par requetes HTTP Range.

Croise deux sources de mesures, aucune hypothese inventee :

  1. Les traces du repo lui-meme
     - docs/data/expert-cache-capacity.txt : 1 472 requetes d'expert par token,
       taux de hit LRU reel par capacite de cache, Go lus par token.
     - README / docs : tronc empaquete a 109 Go, 93 couches, une lecture chacune.

  2. Les contraintes HF mesurees par hf/gates/probe_k3_layout.py et lues en
     direct dans les en-tetes du Hub
     - 17,55 Mo par expert, 6 tenseurs contigus -> 1 requete Range par expert.
     - rate limit des resolveurs publie dans `ratelimit-policy`.
     - latence par requete Range observee.

Le point de comparaison est le chiffre publie par le repo : 32,69 s/token en
preset laptop, 8,24 Go de RSS, depuis un disque local.
"""

import argparse
import re
import subprocess
import sys

# --- Mesures du repo (docs/data/expert-cache-capacity.txt) -------------------
REQ_PER_TOKEN = 1472            # 16 experts x 92 couches MoE
GB_PER_TOKEN_UNCACHED = 25.83
# capacite de cache -> (hit LRU, Go lus par token) tel que rejoue par sim_cache.py
LRU_TABLE = {
    8:   (0.3624, 16.47),
    16:  (0.3624, 16.47),
    32:  (0.3624, 16.47),
    64:  (0.3624, 16.47),
    128: (0.4919, 13.12),
    192: (0.9000, 2.58),
}
TRUNK_GB_PACKED = 109.0         # tronc empaquete, README etape 5
TRUNK_READS_PER_TOKEN = 93      # une lecture par couche
LOCAL_SEC_PER_TOKEN = 32.69     # preset laptop publie, disque local
LOCAL_DISK_MBPS = 1234          # taux random-cold mesure par le repo

# --- Contraintes HF ---------------------------------------------------------
SPACE_RAM_GB = 16
SPACE_DISK_GB = 50
PROBE_URL = ("https://huggingface.co/moonshotai/Kimi-K3/resolve/main/"
             "model-00001-of-000096.safetensors")


def live_rate_limit(url=PROBE_URL):
    p = subprocess.run(["curl", "-sS", "--max-time", "30", "-D-", "-o", "/dev/null",
                        "-H", "Range: bytes=0-7", url], capture_output=True, text=True)
    m = re.search(r'ratelimit-policy:.*?"resolvers";q=(\d+);w=(\d+)', p.stdout, re.I)
    return (int(m.group(1)), int(m.group(2))) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-gb", type=int, default=8,
                    help="RAM allouee au cache d'experts (defaut: preset laptop)")
    ap.add_argument("--net-mbps", type=float, default=None,
                    help="debit reseau soutenu suppose, en Mo/s. Non mesurable "
                         "hors d'un vrai Space : a fournir explicitement.")
    ap.add_argument("--req-latency", type=float, default=0.82)
    ap.add_argument("--parallel", type=int, default=8)
    args = ap.parse_args()

    if args.cache_gb not in LRU_TABLE:
        sys.exit(f"--cache-gb doit etre dans {sorted(LRU_TABLE)}")
    hit, gb_tok_experts = LRU_TABLE[args.cache_gb]
    miss_reqs = REQ_PER_TOKEN * (1 - hit)

    print("=" * 74)
    print("SOURCE 1 — traces du repo (docs/data/expert-cache-capacity.txt)")
    print("=" * 74)
    print(f"  requetes d'expert par token            {REQ_PER_TOKEN:>10}")
    print(f"  sans aucun cache                       {GB_PER_TOKEN_UNCACHED:>10.2f} Go/token")
    print(f"  cache {args.cache_gb} Go, hit LRU reel            "
          f"{100*hit:>10.2f} %")
    print(f"  -> experts lus par token               {gb_tok_experts:>10.2f} Go")
    print(f"  -> requetes d'expert manquees/token    {miss_reqs:>10.0f}")
    print(f"  reference publiee, disque local        {LOCAL_SEC_PER_TOKEN:>10.2f} s/token")

    print()
    print("=" * 74)
    print("SOURCE 2 — le tronc, et pourquoi il ne peut pas etre mis en cache")
    print("=" * 74)
    print(f"  tronc empaquete                        {TRUNK_GB_PACKED:>10.1f} Go")
    print(f"  disque Space ephemere                  {SPACE_DISK_GB:>10.1f} Go  -> "
          f"depassement x{TRUNK_GB_PACKED/SPACE_DISK_GB:.2f}")
    print(f"  RAM Space                              {SPACE_RAM_GB:>10.1f} Go  -> "
          f"depassement x{TRUNK_GB_PACKED/SPACE_RAM_GB:.2f}")
    print("  Le moteur streame deja le tronc depuis le disque a chaque token.")
    print("  Sur le Hub, ce disque devient le reseau : 109 Go par token, sans")
    print("  possibilite de cache local, le tronc depassant le disque de 2,2x.")
    trunk_gb_tok = TRUNK_GB_PACKED

    total_gb_tok = trunk_gb_tok + gb_tok_experts
    total_reqs_tok = miss_reqs + TRUNK_READS_PER_TOKEN

    print()
    print("=" * 74)
    print("BUDGET PAR TOKEN EN HTTP")
    print("=" * 74)
    print(f"  octets par token   tronc {trunk_gb_tok:>7.2f} + experts "
          f"{gb_tok_experts:>6.2f} = {total_gb_tok:>7.2f} Go")
    print(f"  requetes par token experts {miss_reqs:>5.0f} + tronc "
          f"{TRUNK_READS_PER_TOKEN:>3} = {total_reqs_tok:>7.0f}")

    rl = live_rate_limit()
    floors = []
    if rl:
        q, w = rl
        rps = q / w
        t_rl = total_reqs_tok / rps
        floors.append(("rate limit publie", t_rl))
        print(f"  rate limit lu en direct                {q} req/{w}s = {rps:.1f} req/s")
        print(f"    -> plancher                          {t_rl:>10.1f} s/token")
    t_lat = total_reqs_tok * args.req_latency / max(args.parallel, 1)
    floors.append((f"latence, {args.parallel} en //", t_lat))
    print(f"  latence agregee a {args.req_latency:.2f} s/req, {args.parallel} en //   "
          f"{t_lat:>10.1f} s/token")

    if args.net_mbps:
        t_bw = total_gb_tok * 1000 / args.net_mbps
        floors.append((f"bande passante {args.net_mbps:.0f} Mo/s", t_bw))
        print(f"  transfert a {args.net_mbps:.0f} Mo/s                    "
              f"{t_bw:>10.1f} s/token")

    name, worst = max(floors, key=lambda x: x[1])
    print()
    print(f"  >>> plancher dominant : {name}")
    print(f"  >>> {worst:.0f} s/token = {worst/60:.1f} min/token")
    print(f"  >>> soit x{worst/LOCAL_SEC_PER_TOKEN:.0f} le chiffre publie sur disque local "
          f"({LOCAL_SEC_PER_TOKEN:.1f} s/token)")

    if not args.net_mbps:
        print()
        print("  Aucun debit reseau n'a ete fourni : le plancher ci-dessus ne compte")
        print("  que les requetes, pas les octets. Le debit soutenu depuis l'interieur")
        print("  d'un Space n'est pas documente par HF et n'est pas mesurable d'ici ;")
        print("  c'est la mesure F2 a faire si un Space compute devient disponible.")
        print("  Pour situer : tenir le plancher de requetes exigerait")
        print(f"  {total_gb_tok*1000/worst:.0f} Mo/s soutenus, contre "
              f"{LOCAL_DISK_MBPS} Mo/s mesures sur le disque local du repo.")

    print()
    print("=" * 74)
    print("MAIS D'ABORD (F0)")
    print("=" * 74)
    print("  Un compte HF gratuit ne peut pas creer de Space compute : Gradio et")
    print("  Docker exigent un plan payant. Le seul acces gratuit est ZeroGPU,")
    print("  en Gradio uniquement, 5 minutes de GPU par jour, sans etat persistant")
    print("  entre les appels. Un binaire C qui streame 109 Go par token n'y a pas")
    print("  sa place, quel que soit le budget calcule ci-dessus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
