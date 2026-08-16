#!/usr/bin/env python3
"""Repartition exacte des octets de Kimi-K3 via les en-tetes safetensors (HTTP Range).
Ne telecharge aucun poids. Mesure au passage le debit CDN -> element de F2."""
import json, re, subprocess, sys, time
from collections import defaultdict

REPO, N = "moonshotai/Kimi-K3", 96
BASE = f"https://huggingface.co/{REPO}/resolve/main"
KDA = {1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,21,22,23,25,26,27,29,30,31,33,34,35,
       37,38,39,41,42,43,45,46,47,49,50,51,53,54,55,57,58,59,61,62,63,65,66,67,69,
       70,71,73,74,75,77,78,79,81,82,83,85,86,87,89,90,91}
IGNORE = [re.compile(p) for p in [
    r".*self_attn.*", r".*shared_experts.*", r".*mlp\.(gate|up|gate_up|down)_proj.*",
    r".*lm_head.*", r".*vision_tower.*", r".*mm_projector.*"]]

def fetch(url, s, e, tries=6, want_json=False):
    for a in range(tries):
        p = subprocess.run(["curl", "-sSL", "--max-time", "180", "-r", f"{s}-{e}", url],
                           capture_output=True)
        if p.returncode == 0 and p.stdout and len(p.stdout) == e - s + 1:
            if not want_json:
                return p.stdout
            try:
                return json.loads(p.stdout)
            except Exception:
                pass
        time.sleep(min(2 ** a, 20))
    sys.exit(f"echec definitif {url} [{s}-{e}]")

def classify(name):
    m = re.search(r"\.layers\.(\d+)\.", name)
    L = int(m.group(1)) if m else None
    if ".experts." in name and not any(p.match(name) for p in IGNORE):
        return "experts_routes_mxfp4", L
    if "shared_expert" in name:                          return "experts_partages_bf16", L
    if "self_attn" in name:
        return ("attention_KDA_bf16" if L in KDA else "attention_MLA_bf16"), L
    if "vision_tower" in name or "mm_projector" in name:  return "vision_bf16", L
    if "embed_tokens" in name or "lm_head" in name:       return "embeddings_bf16", L
    if re.search(r"\.mlp\.(gate|up|gate_up|down)_proj", name): return "mlp_dense_bf16", L
    return "autre_tronc_bf16", L

buckets, dtypes = defaultdict(lambda: [0, 0]), defaultdict(int)
per_layer_expert, hdr_bytes, t0 = defaultdict(int), 0, time.time()

for i in range(1, N + 1):
    url = f"{BASE}/model-{i:05d}-of-{N:06d}.safetensors"
    n = int.from_bytes(fetch(url, 0, 7), "little")
    hdr = fetch(url, 8, 8 + n - 1, want_json=True)
    hdr_bytes += 8 + n
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        s, e = meta["data_offsets"]
        nb = e - s
        dtypes[meta["dtype"]] += nb
        cat, L = classify(name)
        buckets[cat][0] += nb
        buckets[cat][1] += 1
        if cat == "experts_routes_mxfp4" and L is not None:
            per_layer_expert[L] += nb
    if i % 24 == 0 or i == N:
        print(f"  ... {i}/{N} shards | {hdr_bytes/1e6:.1f} Mo en-tetes | "
              f"{time.time()-t0:.0f}s", flush=True)

el, tot = time.time() - t0, sum(v[0] for v in buckets.values())
print(f"\n{'categorie':<24} {'Go':>9} {'%':>7} {'n tenseurs':>11}")
print("-" * 54)
for k, (b, c) in sorted(buckets.items(), key=lambda x: -x[1][0]):
    print(f"{k:<24} {b/1e9:>9.1f} {100*b/tot:>6.2f}% {c:>11}")
print("-" * 54)
print(f"{'TOTAL':<24} {tot/1e9:>9.1f} {100.0:>6.2f}%")
exp = buckets["experts_routes_mxfp4"][0]
trunk = tot - exp
print(f"\n>>> TRONC NON-EXPERT (doit rester resident) : {trunk/1e9:.1f} Go ({trunk/2**30:.1f} Gio)")
print(f">>> EXPERTS ROUTES (streamables)            : {exp/1e9:.1f} Go")
if per_layer_expert:
    v = sorted(per_layer_expert.values())
    print(f">>> {len(per_layer_expert)} couches MoE, mediane {v[len(v)//2]/1e9:.2f} Go/couche")
print("\ndtypes:")
for d, b in sorted(dtypes.items(), key=lambda x: -x[1]):
    print(f"  {d:<12} {b/1e9:>9.1f} Go ({100*b/tot:.2f}%)")
print(f"\n[F2] {hdr_bytes/1e6:.1f} Mo en {2*N} requetes Range sequentielles, "
      f"{el:.0f}s -> {hdr_bytes/1e6/el:.2f} Mo/s")
json.dump({"repo": REPO, "total_bytes": tot, "trunk_bytes": trunk,
           "routed_expert_bytes": exp,
           "buckets": {k: {"bytes": v[0], "tensors": v[1]} for k, v in buckets.items()},
           "dtypes": dict(dtypes), "per_layer_expert_bytes": dict(per_layer_expert),
           "header_bytes": hdr_bytes, "elapsed_s": el, "n_range_requests": 2 * N},
          open("k3_layout.json", "w"), indent=2)
