/* k3_hub.c - see k3_hub.h. Built only when K3_WITH_HTTP is defined. */
#ifdef K3_WITH_HTTP

#include "k3_hub.h"

#include <curl/curl.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define URL_MARGIN 300.0          /* re-resolve this long before Expires */

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------- manifest ---- */
static int rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n ? 0 : -1; }

static char *rd_str(FILE *f)
{
    uint32_t n;
    if (rd(f, &n, 4) || n > (1u << 20)) return NULL;
    char *s = (char *)malloc(n + 1);
    if (!s) return NULL;
    if (rd(f, s, n)) { free(s); return NULL; }
    s[n] = 0;
    return s;
}

static int load_manifest(K3Hub *h, const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "k3_hub: cannot open %s\n", path); return -1; }

    char magic[8];
    uint32_t ver;
    if (rd(f, magic, 8) || memcmp(magic, K3_HUB_MAGIC, 8)) {
        fprintf(stderr, "k3_hub: %s is not a hub manifest\n", path);
        fclose(f); return -1;
    }
    /* Version is checked, not assumed. A manifest whose layout moved would otherwise
     * address real bytes at wrong offsets, which dequantises to finite nonsense. */
    if (rd(f, &ver, 4) || ver != K3_HUB_VERSION) {
        fprintf(stderr, "k3_hub: manifest version %u, expected %u\n", ver, K3_HUB_VERSION);
        fclose(f); return -1;
    }
    if (rd(f, &h->nshard, 4) || rd(f, &h->nexpert, 4) || rd(f, &h->group, 4)
        || rd(f, &h->expert_nbytes, 8)) { fclose(f); return -1; }

    if (h->group != K3_MXFP4_GROUP) {
        fprintf(stderr, "k3_hub: manifest group size %u, engine expects %d\n",
                h->group, K3_MXFP4_GROUP);
        fclose(f); return -1;
    }
    for (int i = 0; i < 3; i++) {
        int32_t rows, pcols, scols, pad;
        K3QMat *m = &h->geom[i];
        if (rd(f, &m->p_off, 8) || rd(f, &m->p_bytes, 8)
            || rd(f, &m->s_off, 8) || rd(f, &m->s_bytes, 8)
            || rd(f, &rows, 4) || rd(f, &pcols, 4) || rd(f, &scols, 4) || rd(f, &pad, 4)) {
            fclose(f); return -1;
        }
        m->rows = rows; m->pcols = pcols; m->scols = scols;
        if ((int64_t)scols * K3_MXFP4_GROUP != (int64_t)pcols * 2) {
            fprintf(stderr, "k3_hub: mat %d has %d scales for %d elements\n",
                    i, scols, pcols * 2);
            fclose(f); return -1;
        }
    }
    h->repo = rd_str(f);
    h->revision = rd_str(f);
    if (!h->repo || !h->revision) { fclose(f); return -1; }

    h->ent = (K3HubEntry *)malloc((size_t)h->nexpert * sizeof *h->ent);
    if (!h->ent) { fclose(f); return -1; }
    if (rd(f, h->ent, (size_t)h->nexpert * sizeof *h->ent)) {
        fprintf(stderr, "k3_hub: manifest truncated at the entry table\n");
        fclose(f); return -1;
    }
    fclose(f);
    return 0;
}

static const K3HubEntry *find(const K3Hub *h, int layer, int expert)
{
    /* Sorted by (layer, expert) at build time, so binary search rather than assuming
     * the table is dense. A checkpoint with pruned experts stays addressable. */
    uint32_t lo = 0, hi = h->nexpert;
    while (lo < hi) {
        uint32_t mid = lo + (hi - lo) / 2;
        const K3HubEntry *e = &h->ent[mid];
        if (e->layer < layer || (e->layer == layer && e->expert < expert)) lo = mid + 1;
        else hi = mid;
    }
    if (lo < h->nexpert && h->ent[lo].layer == layer && h->ent[lo].expert == expert)
        return &h->ent[lo];
    return NULL;
}

/* ------------------------------------------------------------------ HTTP ---- */
typedef struct { unsigned char *p; size_t cap, n; } Sink;

static size_t sink_write(char *ptr, size_t sz, size_t nm, void *ud)
{
    Sink *s = (Sink *)ud;
    size_t n = sz * nm;
    /* A body larger than the range we asked for means the server ignored Range and is
     * streaming the whole 17 GB shard. Refusing here turns that into a failed read
     * instead of a heap overflow. */
    if (s->n + n > s->cap) return 0;
    memcpy(s->p + s->n, ptr, n);
    s->n += n;
    return n;
}

/* The resolver answers 302 WITH a body. sink_write deliberately refuses anything
 * beyond the range asked for -- that is what stops a server ignoring Range from
 * overflowing the arena -- so the resolve needs its own sink that discards instead. */
static size_t discard_write(char *ptr, size_t sz, size_t nm, void *ud)
{
    (void)ptr; (void)ud;
    return sz * nm;
}

static void shard_path(const K3Hub *h, int shard, char *out, size_t cap)
{
    snprintf(out, cap, "model-%05d-of-%06u.safetensors", shard, h->nshard);
}

/* The CDN URL for one shard, resolved at most once an hour. */
static const char *shard_url(K3Hub *h, int shard)
{
    if (shard < 1 || (uint32_t)shard > h->nshard) return NULL;
    const double t = now_s();
    if (h->url[shard] && h->url_expires[shard] - t > URL_MARGIN) return h->url[shard];

    char file[128], src[512];
    shard_path(h, shard, file, sizeof file);
    snprintf(src, sizeof src, "https://huggingface.co/%s/resolve/%s/%s",
             h->repo, h->revision, file);

    CURL *c = (CURL *)h->curl;
    curl_easy_reset(c);
    curl_easy_setopt(c, CURLOPT_URL, src);
    curl_easy_setopt(c, CURLOPT_RANGE, "0-0");
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 0L);   /* we want the Location itself */
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, discard_write);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 120L);
    curl_easy_setopt(c, CURLOPT_USERAGENT, "kimi-k3-in-c/k3_hub");
    struct curl_slist *hdr = NULL;
    char auth[512];
    if (h->token) {
        snprintf(auth, sizeof auth, "Authorization: Bearer %s", h->token);
        hdr = curl_slist_append(hdr, auth);
        curl_easy_setopt(c, CURLOPT_HTTPHEADER, hdr);
    }
    CURLcode rc = curl_easy_perform(c);
    h->resolves++;
    char *redir = NULL;
    if (rc == CURLE_OK) curl_easy_getinfo(c, CURLINFO_REDIRECT_URL, &redir);
    if (hdr) curl_slist_free_all(hdr);
    if (rc != CURLE_OK) {
        fprintf(stderr, "k3_hub: resolve failed for shard %d: %s\n",
                shard, curl_easy_strerror(rc));
        return NULL;
    }

    free(h->url[shard]);
    if (redir && *redir) {
        h->url[shard] = strdup(redir);
        const char *e = strstr(redir, "Expires=");
        h->url_expires[shard] = e ? (double)strtoll(e + 8, NULL, 10) : t + 3600.0;
    } else {
        /* No redirect: the resolver served it inline. Use it directly. */
        h->url[shard] = strdup(src);
        h->url_expires[shard] = t + 3600.0;
    }
    return h->url[shard];
}

int k3_hub_read(K3Hub *h, int shard, int64_t off, int64_t nbytes, unsigned char *dst)
{
    char range[64];
    snprintf(range, sizeof range, "%lld-%lld",
             (long long)off, (long long)(off + nbytes - 1));

    for (int attempt = 0; attempt < 5; attempt++) {
        const char *u = shard_url(h, shard);
        if (!u) return -1;

        Sink sink = { dst, (size_t)nbytes, 0 };
        CURL *c = (CURL *)h->curl;
        curl_easy_reset(c);
        curl_easy_setopt(c, CURLOPT_URL, u);
        curl_easy_setopt(c, CURLOPT_RANGE, range);
        curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
        curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, sink_write);
        curl_easy_setopt(c, CURLOPT_WRITEDATA, &sink);
        curl_easy_setopt(c, CURLOPT_TIMEOUT, 300L);
        curl_easy_setopt(c, CURLOPT_USERAGENT, "kimi-k3-in-c/k3_hub");

        const double t0 = now_s();
        CURLcode rc = curl_easy_perform(c);
        h->fetch_seconds += now_s() - t0;

        /* A short read is an error, never quietly accepted: a truncated expert
         * dequantises to plausible-looking garbage, which is the worst outcome this
         * engine can produce. */
        if (rc == CURLE_OK && sink.n == (size_t)nbytes) {
            h->bytes_read += (uint64_t)nbytes;
            return 0;
        }
        h->http_errors++;
        /* A stale or revoked signature is the likeliest cause; drop it and re-resolve. */
        free(h->url[shard]); h->url[shard] = NULL; h->url_expires[shard] = 0.0;
        if (attempt == 4) {
            fprintf(stderr, "k3_hub: read failed shard %d [%lld,%lld) got %zu of %lld: %s\n",
                    shard, (long long)off, (long long)(off + nbytes),
                    sink.n, (long long)nbytes, curl_easy_strerror(rc));
            return -1;
        }
        struct timespec ts = { 1 << attempt, 0 };
        nanosleep(&ts, NULL);
    }
    return -1;
}

/* ------------------------------------------------------- K3ExpertSrc impl ---- */
static void fill_q(const K3Hub *h, const unsigned char *base, K3ExpertQ *out)
{
    out->p1 = base + h->geom[0].p_off; out->s1 = base + h->geom[0].s_off;
    out->p2 = base + h->geom[1].p_off; out->s2 = base + h->geom[1].s_off;
    out->p3 = base + h->geom[2].p_off; out->s3 = base + h->geom[2].s_off;
}

static int hub_get(K3ExpertSrc *self, int layer, int expert, K3ExpertQ *out)
{
    K3Hub *h = (K3Hub *)self;              /* src is the first member, by contract */
    const K3HubEntry *e = find(h, layer, expert);
    if (!e) {
        fprintf(stderr, "k3_hub: L%d expert %d is not in the manifest\n", layer, expert);
        return -1;
    }
    const int32_t key = (int32_t)(layer * 100000 + expert);

    for (int s = 0; s < h->nslot; s++)
        if (h->slot_key[s] == key) {
            h->slot_used[s] = ++h->clock;
            h->hits++;
            fill_q(h, h->arena + (size_t)s * h->expert_nbytes, out);
            return 0;
        }

    int victim = 0;
    for (int s = 1; s < h->nslot; s++)
        if (h->slot_used[s] < h->slot_used[victim]) victim = s;

    unsigned char *dst = h->arena + (size_t)victim * h->expert_nbytes;
    /* Invalidate BEFORE the read. If it fails partway the slot must not still claim to
     * hold the previous expert's bytes under the new key, nor the new expert's under
     * the old one. */
    h->slot_key[victim] = -1;
    if (k3_hub_read(h, e->shard, e->off, h->expert_nbytes, dst) != 0) return -1;
    h->slot_key[victim] = key;
    h->slot_used[victim] = ++h->clock;
    h->misses++;
    fill_q(h, dst, out);
    return 0;
}

static int hub_getmany(K3ExpertSrc *self, int layer, const int *experts, int n)
{
    /* Sequential for now, on one reused easy handle so the TLS session and connection
     * survive between fetches. Overlapping these with curl_multi is the obvious next
     * step and the one that would matter most; a short return is not fatal, since
     * get() reads whatever is missing the slow way. */
    K3Hub *h = (K3Hub *)self;
    int got = 0;
    for (int i = 0; i < n && i < h->nslot; i++) {
        K3ExpertQ q;
        if (hub_get(self, layer, experts[i], &q) == 0) got++;
    }
    return got;
}

/* ---------------------------------------------------------- open / close ---- */
int k3_hub_open(K3Hub *h, const char *manifest_path, const char *token, int nslot)
{
    memset(h, 0, sizeof *h);
    /* Zero first, then assign: K3ExpertSrc holds function pointers, and an
     * uninitialised getmany is a jump to garbage rather than a missing optimisation. */
    h->src.get = hub_get;
    h->src.getmany = hub_getmany;
    h->src.ctx = h;

    if (load_manifest(h, manifest_path) != 0) return -1;
    if (token && *token) h->token = strdup(token);

    if (nslot < 2) nslot = 2;
    h->nslot = nslot;
    h->arena = (unsigned char *)malloc((size_t)nslot * (size_t)h->expert_nbytes);
    h->slot_key = (int32_t *)malloc((size_t)nslot * sizeof *h->slot_key);
    h->slot_used = (uint64_t *)calloc((size_t)nslot, sizeof *h->slot_used);
    h->url = (char **)calloc((size_t)h->nshard + 1, sizeof *h->url);
    h->url_expires = (double *)calloc((size_t)h->nshard + 1, sizeof *h->url_expires);
    if (!h->arena || !h->slot_key || !h->slot_used || !h->url || !h->url_expires) {
        fprintf(stderr, "k3_hub: allocation failed (%d slots x %lld bytes)\n",
                nslot, (long long)h->expert_nbytes);
        k3_hub_close(h);
        return -1;
    }
    for (int s = 0; s < nslot; s++) h->slot_key[s] = -1;

    curl_global_init(CURL_GLOBAL_DEFAULT);
    h->curl = curl_easy_init();
    if (!h->curl) { fprintf(stderr, "k3_hub: curl_easy_init failed\n");
                    k3_hub_close(h); return -1; }
    return 0;
}

void k3_hub_close(K3Hub *h)
{
    if (!h) return;
    if (h->curl) curl_easy_cleanup((CURL *)h->curl);
    if (h->url) for (uint32_t i = 0; i <= h->nshard; i++) free(h->url[i]);
    free(h->url); free(h->url_expires);
    free(h->arena); free(h->slot_key); free(h->slot_used);
    free(h->ent); free(h->repo); free(h->revision); free(h->token);
    memset(h, 0, sizeof *h);
}

void k3_hub_report(const K3Hub *h, FILE *f)
{
    const uint64_t req = h->hits + h->misses;
    fprintf(f, "hub: %s@%s, %u experts, %d slots\n", h->repo, h->revision,
            h->nexpert, h->nslot);
    fprintf(f, "  %llu requests, %llu hits (%.1f%%), %llu fetched\n",
            (unsigned long long)req, (unsigned long long)h->hits,
            req ? 100.0 * (double)h->hits / (double)req : 0.0,
            (unsigned long long)h->misses);
    fprintf(f, "  %llu resolves, %.2f GB read in %.1fs (%.1f MB/s), %llu errors\n",
            (unsigned long long)h->resolves, (double)h->bytes_read / 1e9,
            h->fetch_seconds,
            h->fetch_seconds > 0 ? (double)h->bytes_read / 1e6 / h->fetch_seconds : 0.0,
            (unsigned long long)h->http_errors);
}

#endif /* K3_WITH_HTTP */
