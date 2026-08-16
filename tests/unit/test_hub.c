/* test_hub.c - the C hub source, checked against the same fixture the engine is gated on.
 *
 * WHAT THIS PROVES, AND WHY IT IS THE ONLY CHECK WORTH MAKING
 *   tests/fixtures/mxfp4.json holds real bytes from
 *     language_model.model.layers.1.block_sparse_moe.experts.0.w1
 *   and test_ops already proves k3_mxfp4_dequant reproduces it exactly. That gates the
 *   ARITHMETIC. This gates the SOURCE: it fetches the same expert through K3ExpertSrc
 *   over HTTP, dequantises the first rows with the engine's own kernel, and requires
 *   the result to be identical.
 *
 *   Identical, not close. Both sides are reading the same bytes off the same weights;
 *   there is nothing here that could legitimately differ. A statistical check would
 *   pass with the offset base wrong by 8 + header_len, which reads real bytes from the
 *   WRONG tensor and dequantises to finite-looking nonsense -- the exact bug this file
 *   exists to catch.
 *
 *   It also re-checks the nibble order against the fixture's swapped-order control. If
 *   that matched too, the low-nibble-is-even convention would be untested.
 *
 * NEEDS NETWORK, and is therefore not part of `make test`, which stays offline.
 *
 * usage: test_hub <manifest> [fixtures_dir]
 */
#include "k3.h"
#include "k3_hub.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define JSON_IMPLEMENTATION
#include "json.h"

static int g_fail = 0;

static void ck(int ok, const char *what, const char *detail)
{
    printf("  %s  %-34s %s\n", ok ? "PASS" : "FAIL", what, detail);
    if (!ok) g_fail++;
}

static char *slurp(const char *p)
{
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *b = (char *)malloc((size_t)n + 1);
    if (b && fread(b, 1, (size_t)n, f) == (size_t)n) b[n] = 0;
    else { free(b); b = NULL; }
    fclose(f);
    return b;
}

/* Pull a flat numeric array out of {"data": [...]} or a bare [...]. */
static double *arr(jval *root, const char *key, int *n)
{
    jval *o = json_get(root, key);
    if (!o) return NULL;
    jval *d = (o->t == J_OBJ) ? json_get(o, "data") : o;
    if (!d || d->t != J_ARR) return NULL;
    *n = d->len;
    double *v = (double *)malloc((size_t)d->len * sizeof *v);
    for (int i = 0; i < d->len; i++) v[i] = d->kids[i]->num;
    return v;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: test_hub <manifest> [fixtures]\n"); return 2; }
    const char *man = argv[1];
    const char *fixdir = argc > 2 ? argv[2] : "tests/fixtures";

    char p[512];
    snprintf(p, sizeof p, "%s/mxfp4.json", fixdir);
    char *txt = slurp(p);
    if (!txt) { fprintf(stderr, "cannot read %s\n", p); return 2; }
    char *ar = NULL; jval *fx = json_parse(txt, &ar);

    int rows = 0, pcols = 0, scols = 0;
    { jval *v;
      if ((v = json_get(fx, "rows")))        rows  = (int)v->num;
      if ((v = json_get(fx, "packed_cols"))) pcols = (int)v->num;
      if ((v = json_get(fx, "scale_cols")))  scols = (int)v->num; }

    /* The fixture names the expert; parse it rather than hardcoding, so a regenerated
     * fixture pointing at a different expert still tests the right thing. */
    int layer = -1, expert = -1;
    { jval *s = json_get(fx, "source");
      if (s && s->str) sscanf(strstr(s->str, "layers.") ? strstr(s->str, "layers.") : "",
                              "layers.%d.", &layer);
      const char *e = s && s->str ? strstr(s->str, "experts.") : NULL;
      if (e) sscanf(e, "experts.%d.", &expert); }
    if (layer < 0 || expert < 0) { fprintf(stderr, "cannot parse fixture source\n"); return 2; }

    printf("hub expert source, against tests/fixtures/mxfp4.json\n");
    printf("target: layer %d expert %d, w1 first %d rows [%d,%d]\n\n",
           layer, expert, rows, rows, pcols);

    K3Hub h;
    if (k3_hub_open(&h, man, getenv("HF_TOKEN"), 2) != 0) return 2;

    K3ExpertQ q;
    if (h.src.get(&h.src, layer, expert, &q) != 0) {
        fprintf(stderr, "fetch failed\n");
        k3_hub_close(&h);
        return 2;
    }

    int np = 0, ns = 0, ne = 0;
    double *wp = arr(fx, "packed", &np);
    double *ws = arr(fx, "scales", &ns);
    double *we = arr(fx, "expected", &ne);
    if (!wp || !ws || !we) { fprintf(stderr, "fixture is missing arrays\n"); return 2; }

    char d[96];
    int bad = 0;
    for (int i = 0; i < np && i < rows * pcols; i++)
        if (q.p1[i] != (unsigned char)wp[i]) bad++;
    snprintf(d, sizeof d, "%d of %d bytes differ", bad, np);
    ck(bad == 0, "packed bytes are identical", d);

    bad = 0;
    for (int i = 0; i < ns && i < rows * scols; i++)
        if (q.s1[i] != (unsigned char)ws[i]) bad++;
    snprintf(d, sizeof d, "%d of %d bytes differ", bad, ns);
    ck(bad == 0, "scale bytes are identical", d);

    /* Dequantise only the fixture's rows. Rows are contiguous in both arrays, so the
     * leading sub-block is addressable without touching the rest of the expert. */
    float *out = (float *)malloc((size_t)rows * pcols * 2 * sizeof *out);
    k3_mxfp4_dequant(out, q.p1, q.s1, rows, pcols, K3_MXFP4_GROUP);

    bad = 0;
    for (int i = 0; i < ne && i < rows * pcols * 2; i++)
        if (out[i] != (float)we[i]) bad++;
    snprintf(d, sizeof d, "%d of %d values differ, zero tolerance", bad, ne);
    ck(bad == 0, "dequantised floats are exact", d);

    /* The trap: this MUST differ, or nibble order is untested. */
    jval *sw = json_get(fx, "expected_swapped_nibbles");
    if (sw) {
        jval *f64 = json_get(sw, "first64");
        int same = 1;
        if (f64 && f64->t == J_ARR) {
            for (int i = 0; i < f64->len && i < 64; i++)
                if (out[i] != (float)f64->kids[i]->num) { same = 0; break; }
        }
        ck(!same, "swapped-nibble control differs",
           same ? "MATCHES: nibble order untested" : "as it must");
    }

    printf("\n");
    k3_hub_report(&h, stdout);
    printf("\nVERDICT: %s\n", g_fail == 0
           ? "C HUB SOURCE REPRODUCES THE GATED FIXTURE EXACTLY"
           : "MISMATCH, see above");

    free(out); free(wp); free(ws); free(we); free(txt); free(ar);
    k3_hub_close(&h);
    return g_fail == 0 ? 0 : 1;
}
