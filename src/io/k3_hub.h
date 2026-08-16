/* k3_hub.h - experts read straight off the Hugging Face Hub, over HTTP range reads.
 *
 * WHAT THIS REPLACES
 *   K3ExpertSrc has exactly one implementation today: the local O_DIRECT cache in
 *   k3_cache.c, which needs the 1.56 TB checkpoint on a disk you own. This is a second
 *   implementation of the same two-function seam, backed by the Hub instead. Nothing in
 *   the engine changes: k3_moe already calls src->get() and src->getmany() and does not
 *   care where the bytes come from.
 *
 * WHY IT WORKS
 *   One expert is 17,547,264 bytes of SIX CONTIGUOUS tensors, so one range read fetches
 *   one whole. The geometry -- which shard, which byte offset -- comes from a manifest
 *   built once by tools/hub_source.py from the safetensors headers, which are themselves
 *   range-readable without pulling a weight.
 *
 * WHY IT IS ONLY VIABLE NOW
 *   Token-major MoE issued 1,472 expert fetches per token, which over a network is
 *   hopeless. The inverted sweep in k3_moe_batched cuts that to the DISTINCT experts a
 *   chunk touches, 147 per token on the recorded trace. That 10x is the difference.
 *
 * TWO MEASURED FACTS THIS DEPENDS ON
 *   - The Hub publishes its resolver limit in `ratelimit-policy`: 3000 requests per
 *     300 s. It applies to huggingface.co/.../resolve/..., NOT to the CDN behind it.
 *   - A resolved CDN URL carries Expires exactly 3600 s out and serves repeated range
 *     requests; 60 of 60 succeeded on one URL in testing. So the resolver is hit once
 *     per shard per hour -- 96 requests -- not once per expert, and the rate limit is
 *     nowhere near the critical path. Without this the whole idea is dead.
 *
 * BUILD
 *   Compiled only when K3_WITH_HTTP is defined, and needs libcurl. `make` stays
 *   dependency-free; `make http` opts in.
 */
#ifndef K3_HUB_H
#define K3_HUB_H

#include <stdio.h>
#include <stdint.h>

#include "k3.h"
#include "k3_load.h"

#define K3_HUB_MAGIC "K3HUBIDX"
#define K3_HUB_VERSION 1u

/* One expert's location. The geometry is shared, so this is all that varies. */
typedef struct {
    int32_t layer, expert, shard, _pad;
    int64_t off;                    /* absolute byte offset in that shard */
} K3HubEntry;

typedef struct {
    /* MUST be first: callers pass &hub->src wherever a K3ExpertSrc is expected, exactly
     * as K3Cache does. */
    K3ExpertSrc  src;

    char        *repo, *revision, *token;
    uint32_t     nshard, nexpert, group;
    int64_t      expert_nbytes;
    K3QMat       geom[3];           /* w1, w2, w3 -- identical for every expert */
    K3HubEntry  *ent;               /* nexpert, sorted by (layer, expert)       */

    /* Resolved CDN URLs, one per shard, with their expiry. Index 0 is unused so a
     * shard number indexes directly. */
    char       **url;
    double      *url_expires;

    /* Slot arena. The inverted sweep needs very few resident at once, which is the
     * whole reason this can work over a network at all. */
    unsigned char *arena;
    int32_t       *slot_key;        /* layer*nexpert_per_layer + expert, or -1 */
    uint64_t      *slot_used;
    int            nslot;
    uint64_t       clock;

    void          *curl;            /* one reused easy handle: keeps the TLS session */

    /* stats, for the same reason k3_cache keeps them */
    uint64_t hits, misses, resolves, bytes_read, http_errors;
    double   fetch_seconds;
} K3Hub;

/* Open a hub source from a manifest built by tools/hub_source.py --index.
 * token may be NULL for public repos. Returns 0 on success. */
int  k3_hub_open(K3Hub *h, const char *manifest_path, const char *token, int nslot);
void k3_hub_close(K3Hub *h);

/* Read exactly nbytes at off from one shard. Exposed because the trunk needs the same
 * primitive, and because the test uses it directly. Returns 0 on success. */
int  k3_hub_read(K3Hub *h, int shard, int64_t off, int64_t nbytes, unsigned char *dst);

void k3_hub_report(const K3Hub *h, FILE *f);

#endif /* K3_HUB_H */
