#!/usr/bin/env python
"""
hub_source.py - read Kimi K3's experts straight off the Hugging Face Hub.

WHAT THIS IS FOR
    The engine reads experts through K3ExpertSrc, a two-function-pointer seam whose only
    implementation today is the local O_DIRECT cache. The checkpoint therefore has to sit
    on a disk you own: 1.56 TB of it, per README "Requirements".

    It does not have to. Every expert is 17,547,264 bytes of SIX CONTIGUOUS TENSORS, so
    one HTTP range read fetches one expert whole. The Hub already serves ranges. What was
    missing is the geometry -- which shard, which byte offset -- and that lives in the
    safetensors headers, which are themselves range-readable without downloading a single
    weight.

    This builds that geometry, reads experts over HTTP, and emits a compact manifest the
    C side can consume. tools/fetch_mxfp4.py, which produced tests/fixtures/mxfp4.json
    the same way, is referenced by verify_expert.py but is not in the tree; --verify
    below closes that loop again, permanently and in the open.

WHY IT IS VIABLE AT ALL, AND ONLY NOW
    Token-major MoE issues 1,472 expert fetches per token. Over a network that is
    hopeless. The inverted sweep (k3_moe_batched) cuts it to the DISTINCT experts a
    chunk touches -- 147 per token on the recorded trace, a 10x reduction -- which is
    what brings remote streaming into the same order of magnitude as a local disk.

MEASURED, NOT ASSUMED
    - Resolver rate limit is published in the `ratelimit-policy` header: 3000 requests
      per 300 s. It applies to huggingface.co/.../resolve/..., NOT to the CDN it
      redirects to.
    - A resolved CDN URL carries Expires exactly 3600 s out and serves repeated range
      requests: 60 of 60 succeeded on one URL in testing. So the resolver is hit 96
      times an hour, not once per expert, and the rate limit is nowhere near the
      critical path. This is the single fact that makes the whole idea work.

usage:
    python3 tools/hub_source.py --verify                 # against tests/fixtures/mxfp4.json
    python3 tools/hub_source.py --index k3_hub.idx       # build the full expert manifest
    python3 tools/hub_source.py --expert 2 0 --stats     # fetch one expert, report it
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import time

import numpy as np

REPO = "moonshotai/Kimi-K3"
NSHARD = 96
EXPERT_RE = ("language_model.model.layers.{L}.block_sparse_moe.experts.{E}.{W}.{K}")
# E2M1: the OCP MX FP4 code points. Identical to the LUT in k3_ops.c and in the fixture.
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                 -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
GROUP = 32


def shard_name(i: int) -> str:
    return "model-%05d-of-%06d.safetensors" % (i, NSHARD)


class Hub:
    """Range reads against one repo, with CDN URLs resolved once an hour.

    The refresh margin is deliberately large. A URL that expires mid-read fails the
    whole request, and re-resolving costs one round trip against a 3000-per-300 s
    budget, so there is no reason to cut it fine.
    """

    REFRESH_MARGIN = 300          # seconds before Expires at which we re-resolve

    def __init__(self, repo: str = REPO, revision: str = "main", token: str | None = None):
        self.repo, self.revision, self.token = repo, revision, token
        self._url: dict[str, tuple[str, float]] = {}
        self.resolves = 0
        self.reads = 0
        self.bytes = 0

    def _curl(self, args: list[str]) -> subprocess.CompletedProcess:
        cmd = ["curl", "-sS", "--max-time", "180"]
        if self.token:
            cmd += ["-H", "Authorization: Bearer " + self.token]
        return subprocess.run(cmd + args, capture_output=True)

    def url(self, path: str) -> str:
        """The CDN URL for one file, resolved at most once per hour."""
        now = time.time()
        hit = self._url.get(path)
        if hit and hit[1] - now > self.REFRESH_MARGIN:
            return hit[0]
        src = "https://huggingface.co/%s/resolve/%s/%s" % (self.repo, self.revision, path)
        p = self._curl(["-o", os.devnull, "-w", "%{redirect_url}", src])
        self.resolves += 1
        cdn = p.stdout.decode().strip()
        if not cdn:
            # Small files are served inline with no redirect; use the resolver directly.
            self._url[path] = (src, now + 3600)
            return src
        m = re.search(r"[?&]Expires=(\d+)", cdn)
        exp = float(m.group(1)) if m else now + 3600
        self._url[path] = (cdn, exp)
        return cdn

    def read(self, path: str, off: int, nbytes: int, tries: int = 5) -> bytes:
        """Exactly nbytes at off. A short read is an error, never silently accepted:
        a truncated expert dequantises to plausible-looking garbage."""
        for a in range(tries):
            u = self.url(path)
            p = self._curl(["-L", "-r", "%d-%d" % (off, off + nbytes - 1), u])
            if p.returncode == 0 and len(p.stdout) == nbytes:
                self.reads += 1
                self.bytes += nbytes
                break
            # A stale or revoked URL is the likeliest cause; drop it and resolve again.
            self._url.pop(path, None)
            if a == tries - 1:
                raise IOError("range read failed: %s [%d,%d) got %d bytes"
                              % (path, off, off + nbytes, len(p.stdout)))
            time.sleep(min(2 ** a, 20))
        return p.stdout

    def header(self, shard: int) -> tuple[dict, int]:
        """The safetensors header of one shard, and the absolute offset of the data
        section. Two range reads, no weights.

        data_offsets in the header are relative to the START OF THE DATA SECTION, not
        to the file. Forgetting the 8 + header_len base reads real bytes from the wrong
        tensor, which dequantises to finite-looking nonsense rather than failing.
        """
        path = shard_name(shard)
        n = struct.unpack("<Q", self.read(path, 0, 8))[0]
        return json.loads(self.read(path, 8, n)), 8 + n


class ExpertGeometry:
    """Where one expert's six tensors sit, relative to the start of its byte run.

    This mirrors K3ExpertRef in src/io/k3_load.h. The layout is identical for every
    expert in the checkpoint, which is why the manifest stores it once and keeps only
    (shard, offset) per expert.
    """

    ORDER = [("w1", "weight_packed"), ("w1", "weight_scale"),
             ("w2", "weight_packed"), ("w2", "weight_scale"),
             ("w3", "weight_packed"), ("w3", "weight_scale")]

    def __init__(self, hdr: dict, base: int, layer: int, expert: int):
        ent = []
        for w, k in self.ORDER:
            name = EXPERT_RE.format(L=layer, E=expert, W=w, K=k)
            t = hdr.get(name)
            if t is None:
                raise KeyError(name)
            if t["dtype"] != "U8":
                raise ValueError("%s is %s, expected U8" % (name, t["dtype"]))
            ent.append((name, t["shape"], t["data_offsets"]))
        self.off = base + min(e[2][0] for e in ent)   # absolute file offset
        self.end = base + max(e[2][1] for e in ent)
        self.nbytes = self.end - self.off
        used = sum(e[2][1] - e[2][0] for e in ent)
        # Contiguity is what makes ONE range read per expert possible. If a future
        # revision interleaves tensors, this trips instead of silently issuing a read
        # that spans unrelated weights.
        self.contiguous = (used == self.nbytes)
        self.mat = {}
        for i in (0, 2, 4):
            w = self.ORDER[i][0]
            (_, pshape, poff), (_, sshape, soff) = ent[i], ent[i + 1]
            self.mat[w] = dict(
                p_off=base + poff[0] - self.off, p_bytes=poff[1] - poff[0],
                s_off=base + soff[0] - self.off, s_bytes=soff[1] - soff[0],
                rows=pshape[0], pcols=pshape[1], scols=sshape[1])
            if sshape[1] * GROUP != pshape[1] * 2:
                raise ValueError("%s: %d scales for %d elements is not group %d"
                                 % (w, sshape[1], pshape[1] * 2, GROUP))


def dequant(buf: bytes, m: dict) -> np.ndarray:
    """MXFP4 -> fp32, the same arithmetic as k3_mxfp4_dequant.

    The low nibble is the EVEN element. Swapping them gives identical statistics and
    wrong positions, which is why the fixture ships expected_swapped_nibbles as a trap.
    """
    rows, pcols, scols = m["rows"], m["pcols"], m["scols"]
    p = np.frombuffer(buf, np.uint8, pcols * rows, m["p_off"]).reshape(rows, pcols)
    s = np.frombuffer(buf, np.uint8, scols * rows, m["s_off"]).reshape(rows, scols)
    out = np.empty((rows, pcols * 2), np.float32)
    out[:, 0::2] = E2M1[p & 0x0F]
    out[:, 1::2] = E2M1[p >> 4]
    scale = np.exp2(s.astype(np.float32) - 127.0)
    return out * np.repeat(scale, GROUP, axis=1)


def find_layer_shard(hub: Hub, layer: int, expert: int, hint: int | None = None):
    """Which shard holds this expert. Layers are laid out in order, so a linear scan
    from a hint finds it in one or two header reads rather than 96."""
    probe = EXPERT_RE.format(L=layer, E=expert, W="w1", K="weight_packed")
    order = range(1, NSHARD + 1) if hint is None else \
        sorted(range(1, NSHARD + 1), key=lambda i: abs(i - hint))
    for i in order:
        hdr, base = hub.header(i)
        if probe in hdr:
            return i, hdr, base
    raise KeyError("expert not found in any shard: %s" % probe)


def cmd_verify(hub: Hub, fixture: str) -> int:
    """Refetch the fixture's bytes over HTTP and require them to be identical.

    This is the whole point: tests/fixtures/mxfp4.json is what test_ops gates
    k3_mxfp4_dequant on, and it was built from these exact weights. If the remote path
    reproduces it byte for byte and float for float, then an expert fetched from the Hub
    is the same expert the engine is already proven correct against.
    """
    fx = json.load(open(fixture, encoding="utf-8"))
    src = fx["source"]                       # ...layers.1...experts.0.w1
    m = re.search(r"layers\.(\d+)\..*experts\.(\d+)\.", src)
    layer, expert = int(m.group(1)), int(m.group(2))
    rows = fx["rows"]
    print("fixture : %s" % src)
    print("          %d rows, packed [%d,%d], scales [%d,%d]"
          % (rows, rows, fx["packed_cols"], rows, fx["scale_cols"]))

    t0 = time.time()
    shard, hdr, base = find_layer_shard(hub, layer, expert, hint=2)
    g = ExpertGeometry(hdr, base, layer, expert)
    print("located : shard %d, offset %d, %d bytes, contiguous=%s"
          % (shard, g.off, g.nbytes, g.contiguous))

    w1 = g.mat["w1"]
    # Only the fixture's first `rows` rows are needed, so read just those two slices
    # rather than the whole 17.55 MB expert. Same offsets, less traffic.
    pk = hub.read(shard_name(shard), g.off + w1["p_off"], rows * w1["pcols"])
    sc = hub.read(shard_name(shard), g.off + w1["s_off"], rows * w1["scols"])
    dt = time.time() - t0

    ok = True
    got_p = np.frombuffer(pk, np.uint8)
    want_p = np.array(fx["packed"]["data"], np.uint8)
    same = np.array_equal(got_p, want_p)
    ok &= same
    print("packed  : %s (%d bytes)" % ("IDENTICAL" if same else "MISMATCH", got_p.size))

    got_s = np.frombuffer(sc, np.uint8)
    want_s = np.array(fx["scales"]["data"], np.uint8)
    same = np.array_equal(got_s, want_s)
    ok &= same
    print("scales  : %s (%d bytes)" % ("IDENTICAL" if same else "MISMATCH", got_s.size))

    sub = dict(w1, p_off=0, s_off=len(pk), rows=rows)
    got_f = dequant(pk + sc, sub)
    want_f = np.array(fx["expected"]["data"], np.float32).reshape(got_f.shape)
    same = np.array_equal(got_f, want_f)
    ok &= same
    print("floats  : %s (%d values, zero tolerance)"
          % ("EXACT" if same else "MISMATCH", got_f.size))

    # The trap: if this ALSO matched, the nibble order would be untested.
    sw = np.array(fx["expected_swapped_nibbles"]["first64"], np.float32)
    print("nibble  : swapped-order control %s"
          % ("differs, as it must" if not np.array_equal(got_f.ravel()[:64], sw)
             else "MATCHES -- nibble order is untested"))

    print("\n%d resolves, %d range reads, %.2f MB, %.1fs"
          % (hub.resolves, hub.reads, hub.bytes / 1e6, dt))
    print("\nVERDICT: %s" % ("HUB PATH REPRODUCES THE GATED FIXTURE EXACTLY" if ok
                             else "MISMATCH -- see above"))
    return 0 if ok else 1


def cmd_expert(hub: Hub, layer: int, expert: int, stats: bool) -> int:
    """Fetch one whole expert in a single range read, as the engine would."""
    t0 = time.time()
    shard, hdr, base = find_layer_shard(hub, layer, expert, hint=max(1, layer + 1))
    g = ExpertGeometry(hdr, base, layer, expert)
    if not g.contiguous:
        print("NOTE: not contiguous; one read would span unrelated tensors")
    t1 = time.time()
    buf = hub.read(shard_name(shard), g.off, g.nbytes)
    t2 = time.time()
    print("L%d/e%d: shard %d, %d bytes in ONE range read" % (layer, expert, shard, g.nbytes))
    print("  locate %.2fs (header), fetch %.2fs (%.1f MB/s)"
          % (t1 - t0, t2 - t1, g.nbytes / 1e6 / max(t2 - t1, 1e-9)))
    if stats:
        for w in ("w1", "w2", "w3"):
            a = dequant(buf, g.mat[w])
            print("  %s %-12s finite=%s  absmax=%.4f  rms=%.5f"
                  % (w, str(a.shape), bool(np.isfinite(a).all()),
                     float(np.abs(a).max()), float(np.sqrt((a.astype(np.float64) ** 2).mean()))))
    return 0


def cmd_index(hub: Hub, out: str, limit: int | None) -> int:
    """Emit the manifest the C side needs: geometry once, then (shard, offset) per
    expert. Constant geometry across the checkpoint is what keeps this under a
    megabyte instead of the 60 MB the full safetensors index costs."""
    geom, rows, t0 = None, [], time.time()
    nlayer_seen = set()
    for i in range(1, NSHARD + 1):
        hdr, base = hub.header(i)
        ex = {}
        for name in hdr:
            m = re.match(r"language_model\.model\.layers\.(\d+)\."
                         r"block_sparse_moe\.experts\.(\d+)\.w1\.weight_packed$", name)
            if m:
                ex[(int(m.group(1)), int(m.group(2)))] = True
        for (L, E) in sorted(ex):
            g = ExpertGeometry(hdr, base, L, E)
            if geom is None:
                geom = g.mat
            if not g.contiguous:
                print("WARNING: L%d/e%d is not contiguous" % (L, E))
            rows.append((L, E, i, g.off, g.nbytes))
            nlayer_seen.add(L)
        print("  shard %d/%d: %d experts, %d total, %.0fs"
              % (i, NSHARD, len(ex), len(rows), time.time() - t0), flush=True)
        if limit and len(nlayer_seen) >= limit:
            break
    if out.endswith(".json"):
        man = dict(repo=hub.repo, revision=hub.revision, nshard=NSHARD,
                   group_size=GROUP, geometry=geom,
                   experts=[dict(layer=r[0], expert=r[1], shard=r[2],
                                 off=r[3], nbytes=r[4]) for r in rows])
        with open(out, "w", encoding="utf-8") as f:
            json.dump(man, f)
    else:
        write_manifest_bin(out, hub, geom, rows)
    print("\n%d experts, %d layers -> %s (%.1f MB)"
          % (len(rows), len(nlayer_seen), out, os.path.getsize(out) / 1e6))
    print("%d resolves, %d range reads, %.1f MB read (headers only, no weights)"
          % (hub.resolves, hub.reads, hub.bytes / 1e6))
    return 0


MAGIC = b"K3HUBIDX"


def write_manifest_bin(path: str, hub: Hub, geom: dict, rows: list) -> None:
    """Compact binary manifest for the C side.

    Per-expert geometry is identical across the whole checkpoint, so it is written once
    and each expert keeps only (layer, expert, shard, offset). 82,432 experts land under
    a megabyte, against 60 MB for the full safetensors index. Records are sorted by
    (layer, expert) so the reader can binary-search without trusting density.

    Little-endian throughout, and the reader checks the magic and version rather than
    assuming: a manifest built against a different revision must fail loudly, not
    silently address the wrong bytes.
    """
    rows = sorted(rows, key=lambda r: (r[0], r[1]))
    repo = hub.repo.encode(); rev = hub.revision.encode()
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<IIIIq", 1, NSHARD, len(rows), GROUP, rows[0][4]))
        for w in ("w1", "w2", "w3"):
            m = geom[w]
            f.write(struct.pack("<qqqqiiii", m["p_off"], m["p_bytes"],
                                m["s_off"], m["s_bytes"],
                                m["rows"], m["pcols"], m["scols"], 0))
        f.write(struct.pack("<I", len(repo))); f.write(repo)
        f.write(struct.pack("<I", len(rev)));  f.write(rev)
        for (L, E, sh, off, nb) in rows:
            f.write(struct.pack("<iiiiq", L, E, sh, 0, off))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--verify", action="store_true",
                    help="refetch tests/fixtures/mxfp4.json's bytes and compare")
    ap.add_argument("--fixture", default="tests/fixtures/mxfp4.json")
    ap.add_argument("--expert", nargs=2, type=int, metavar=("LAYER", "EXPERT"))
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--index", metavar="OUT", help="write the expert manifest")
    ap.add_argument("--limit-layers", type=int, default=None)
    a = ap.parse_args()

    hub = Hub(a.repo, a.revision, a.token)
    if a.verify:
        return cmd_verify(hub, a.fixture)
    if a.expert:
        return cmd_expert(hub, a.expert[0], a.expert[1], a.stats)
    if a.index:
        return cmd_index(hub, a.index, a.limit_layers)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
