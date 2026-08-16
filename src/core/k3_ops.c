/* k3_ops.c - the numeric core of the Kimi K3 engine.
 *
 * Every routine here is gated on a JSON fixture under tests/fixtures/ops/, generated
 * by tools/emit_fixtures.py from the pure-torch reference. Per-op fixtures exist
 * alongside the full-model oracle because the oracle is pass-or-fail: it proves the
 * stack is wrong without indicating which of ~40 kernels is responsible.
 *
 * FLOATING-POINT CONTRACT. This file requires -ffp-contract=off and no -ffast-math;
 * both build systems set them. The kernels are written so that three implementations
 * of the same operation agree exactly:
 *
 *   - the scalar C99 path, which is the reference,
 *   - the OpenMP path (guarded by _OPENMP), which parallelises only over independent
 *     output rows, so it introduces no reduction and changes no arithmetic,
 *   - the AVX2 path (guarded by __AVX2__), which reproduces the scalar code's
 *     four-accumulator partition and reduction tree exactly rather than choosing a
 *     more natural one.
 *
 * That last point is the reason several loops here look hand-unrolled for no visible
 * gain: the unrolling fixes a summation ORDER that the vector path must match. Reduce
 * them to the obvious form and the paths diverge in the last bits, which shows up as
 * a fixture failure on one machine and a pass on another.
 *
 * Accumulators are double throughout. Hidden size is 7168 and expert rows are 2048
 * wide; a float32 accumulator loses precision the reference comparisons can see.
 */
#include "k3.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --------------------------------------------------------- fatal errors ---- */
/* Several kernels here need a small temporary that cannot be hoisted into caller-owned
 * scratch without changing a published signature. They are hundreds of bytes to a few
 * kilobytes, on a path where the engine has already reserved tens of gigabytes, so a
 * failure means the process is finished either way.
 *
 * What matters is HOW it finishes. These kernels return void, so a failed allocation
 * could only be handled by returning early, which leaves the output buffer holding
 * whatever was in it before, and the caller consumes it as a result. The run then
 * completes and prints a plausible token computed from uninitialised memory. That is the
 * one failure mode this engine treats as unacceptable, so allocation failure aborts
 * loudly instead.
 *
 * This is deliberately NOT how streamed experts are handled: an expert that fails to
 * load is recoverable in principle, so it is counted in k3_expert_drops and the decision
 * is left to the caller. Memory exhaustion inside a kernel is not recoverable. */
static void k3_fatal_oom(const char *what, size_t bytes)
{
    fprintf(stderr,
            "k3: FATAL, could not allocate %zu bytes for %s.\n"
            "    Aborting rather than continuing with an uninitialised buffer, which\n"
            "    would produce plausible-looking but meaningless output.\n",
            bytes, what);
    abort();
}

/* ------------------------------------------------------------- layer map ---- */
/* The released config lists full_attn_layers ONE-BASED, and
 * configuration_kimi_k3.py:152-156 tests (layer_idx + 1) in kda_layers. Getting this
 * off by one silently swaps KDA and MLA layers throughout the stack. */
int k3_is_mla(const K3Cfg *c, int layer)
{
    for (int i = 0; i < c->n_full_attn; i++)
        if (c->full_attn[i] == layer + 1) return 1;
    return 0;
}
int k3_is_kda(const K3Cfg *c, int layer)   { return !k3_is_mla(c, layer); }
int k3_is_dense(const K3Cfg *c, int layer) { return layer < c->first_dense; }

/* --------------------------------------------------------------- rmsnorm ---- */
void k3_rmsnorm(float *y, const float *x, const float *w, int n, float eps)
{
    /* double accumulator: 7168 squared terms in float32 loses real precision, and
     * every downstream comparison against the reference depends on this. */
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    const float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
    for (int i = 0; i < n; i++) y[i] = w[i] * x[i] * inv;
}

/* -------------------------------------------------------------- SiTU-GLU ---- */
static inline float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

/* See k3.h. Incremented whenever a streamed expert cannot be fetched. */
long k3_expert_drops = 0;

void k3_situ_glu(float *y, const float *x, int n, float b1, float b2)
{
    const float *gate = x;
    const float *up   = x + n;
    for (int i = 0; i < n; i++) {
        const float g = gate[i];
        /* The sigmoid takes the UNCAPPED gate. Feeding it the capped value instead
         * still yields a bounded, plausible function and is WRONG.
         * modeling_kimi_linear.py:79 */
        const float a = b1 * tanhf(g / b1) * sigmoidf_(g);
        const float u = b2 * tanhf(up[i] / b2);
        y[i] = a * u;
    }
}

/* ------------------------------------------------------------- ShortConv ---- */
/* Causal depthwise conv, SiLU fused, exactly as ShortConvolution(activation='silu').
 * state[c*(k-1) + j] holds the previous inputs for channel c, oldest first.
 * Updated in place so a decode loop can carry it forward. */
void k3_shortconv(float *y, const float *x, const float *w, float *state,
                  int channels, int k, int T)
{
    const int hist = k - 1;
    /* hist can be 0 when k == 1, and malloc(0) is permitted to return NULL. Guard on
     * hist rather than on buf, or a legitimate k == 1 configuration silently skips the
     * whole convolution and leaves y untouched. */
    float *buf = hist ? (float *)malloc((size_t)hist * sizeof(float)) : NULL;
    if (hist && !buf) k3_fatal_oom("ShortConv history", (size_t)hist * sizeof(float));

    for (int c = 0; c < channels; c++) {
        if (hist) {   /* memcpy/memset with a NULL pointer is UB even at length 0 */
            if (state) memcpy(buf, state + (size_t)c * hist, (size_t)hist * sizeof(float));
            else       memset(buf, 0, (size_t)hist * sizeof(float));
        }

        for (int t = 0; t < T; t++) {
            const float cur = x[(size_t)t * channels + c];
            /* taps are ordered oldest..newest, matching conv1d over a left-padded
             * sequence: w[k-1] multiplies the CURRENT input. */
            float acc = w[(size_t)c * k + hist] * cur;
            for (int j = 0; j < hist; j++)
                acc += w[(size_t)c * k + j] * buf[j];

            for (int j = 0; j + 1 < hist; j++) buf[j] = buf[j + 1];
            if (hist > 0) buf[hist - 1] = cur;

            y[(size_t)t * channels + c] = acc * sigmoidf_(acc);   /* SiLU, fused */
        }
        if (state && hist) memcpy(state + (size_t)c * hist, buf, (size_t)hist * sizeof(float));
    }
    free(buf);
}

/* ------------------------------------------------------------ KDA decay ----- */
void k3_kda_decay(float *g, float *alpha, const float *z, const float *A_log,
                  const float *dt_bias, int H, int D, float lb)
{
    for (int h = 0; h < H; h++) {
        /* PER HEAD. The checkpoint stores head_dim floats but only the first H are
         * nonzero. Indexing this per channel is a silent, fatal error. */
        const float a = expf(A_log[h]);
        for (int d = 0; d < D; d++) {
            const int i = h * D + d;
            const float u  = a * (z[i] + dt_bias[i]);
            const float gi = lb * sigmoidf_(u);   /* in (lb, 0] */
            g[i] = gi;
            alpha[i] = expf(gi);                  /* in (e^lb, 1] */
        }
    }
}

/* -------------------------------------------------------- KDA recurrence ---- */
void k3_kda_step(float *S, float *o, const float *q, const float *k,
                 const float *v, const float *alpha, float beta, int dk, int dv)
{
    /* 1. channel-wise decay: scale ROW i of S by alpha[i]. The gate is per key
     *    channel, not a scalar, which is what "channel-wise forget gate" means. */
    for (int i = 0; i < dk; i++) {
        float *row = S + (size_t)i * dv;
        const float a = alpha[i];
        for (int j = 0; j < dv; j++) row[j] *= a;
    }

    /* 2. read the state along k:  u = S^T k */
    /* Allocated AFTER the decay above has already modified S. Returning early here
     * would leave the recurrent state permanently scaled but never updated -- silent,
     * unrecoverable corruption of every subsequent token. */
    float *u = (float *)calloc((size_t)dv, sizeof(float));
    if (!u) k3_fatal_oom("KDA recurrence temporary", (size_t)dv * sizeof(float));
    for (int i = 0; i < dk; i++) {
        const float ki = k[i];
        if (ki == 0.0f) continue;
        const float *row = S + (size_t)i * dv;
        for (int j = 0; j < dv; j++) u[j] += ki * row[j];
    }

    /* 3. rank-one delta write. (v - u) is the prediction error: this is what makes
     *    it a DELTA rule rather than plain accumulation. */
    for (int i = 0; i < dk; i++) {
        const float ki = k[i];
        if (ki == 0.0f) continue;
        float *row = S + (size_t)i * dv;
        for (int j = 0; j < dv; j++) row[j] += ki * beta * (v[j] - u[j]);
    }

    /* 4. output from the ALREADY UPDATED state: o = S^T q */
    for (int j = 0; j < dv; j++) o[j] = 0.0f;
    for (int i = 0; i < dk; i++) {
        const float qi = q[i];
        if (qi == 0.0f) continue;
        const float *row = S + (size_t)i * dv;
        for (int j = 0; j < dv; j++) o[j] += qi * row[j];
    }
    free(u);
}

/* ---------------------------------------------------------------- matmul ---- */
/* The dominant cost in the engine: essentially all compute time is spent here or in
 * k3_matmul_mxfp4. Two properties of this kernel are load bearing.
 *
 *   1. OUTPUT ROWS ARE INDEPENDENT. Parallelising the outer loop introduces no
 *      reduction and no race, and changes no arithmetic at all, each row is summed
 *      by exactly one thread in exactly the order below. Results are therefore
 *      identical at any thread count, which the fixtures rely on.
 *
 *   2. FOUR ACCUMULATORS, PARTITIONED BY i%4, REDUCED AS (a0+a1)+(a2+a3). The split
 *      keeps the FMA pipeline full, a single accumulator serialises on the latency
 *      chain, but it is written out explicitly rather than left to the compiler
 *      because it fixes a summation ORDER. k3_matmul_bf16 and both AVX2 paths
 *      reproduce this exact partition and this exact tree, which is what makes the
 *      three implementations agree bit for bit.
 *
 * Floating-point addition is not associative, so the four-way split is a real change
 * to the arithmetic relative to a sequential sum. Keeping the accumulators in double
 * bounds the difference far below fp32 output precision; making them float would not.
 */
void k3_matmul(float *y, const float *x, const float *W, int in, int out)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
    for (int o = 0; o < out; o++) {
        const float *row = W + (size_t)o * in;
        double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
        int i = 0;
        for (; i + 3 < in; i += 4) {
            a0 += (double)row[i    ] * (double)x[i    ];
            a1 += (double)row[i + 1] * (double)x[i + 1];
            a2 += (double)row[i + 2] * (double)x[i + 2];
            a3 += (double)row[i + 3] * (double)x[i + 3];
        }
        double acc = (a0 + a1) + (a2 + a3);
        for (; i < in; i++) acc += (double)row[i] * (double)x[i];
        y[o] = (float)acc;
    }
}

/* ------------------------------------------------------------- Gated MLA ---- */
/* MLA with an optional KV cache, which is what makes incremental decode possible.
 *
 * WHY MLA IS THE ONLY PIECE THAT NEEDS ONE
 *   KDA already carries everything it needs: k3_kda_layer updates its recurrent state
 *   and its ShortConv history in place, so a decode step just declines to clear them.
 *   The attn-res block stack is per token with no cross-token dependency. MLA is the
 *   exception, because softmax attention must see every previous key and value, and
 *   this function recomputes them all from x on every call. That is what makes decode
 *   O(T^2).
 *
 * WHAT IS CACHED, AND WHY NOT THE COMPRESSED LATENT
 *   The obvious saving is to cache the 576-float compressed latent and re-expand it
 *   through kv_b each step, which is 42x smaller. It is also far slower: kv_b is
 *   24576x512, so re-expanding every cached position costs an O(T) sweep of 12.6M-MAC
 *   matmuls per layer per token. The EXPANDED per-head keys and values are cached
 *   instead: 96 heads x 256 floats = 98,304 B per position per layer, and 2.37 MB per
 *   position across the 24 MLA layers. A 64-token generation is therefore 151 MB of
 *   KV cache, small enough not to affect the memory budget at any preset.
 *
 *   That argument holds only for the NAIVE latent cache described above. It does not
 *   hold for the absorbed form, which never re-expands: kv_b folds into the query and
 *   into the output once per TOKEN instead of once per position, so the O(T) sweep it
 *   objects to does not exist. See k3_mla_cached_latent, selected by c->mla_latent_kv,
 *   which takes the 42.78x with no per-position expansion. The expanded layout stays
 *   the default because every op fixture and the oracle were built against it; the
 *   absorbed path is gated against this one by GATE 4 of the tiny-model oracle.
 *
 *   "small enough not to affect the memory budget at any preset" is true at 64 tokens
 *   and false well before the ceiling: 2.37 MB per position is 19.38 GB at 8192 and
 *   310 GB at 131072, which is what the REFUSING path in the CLI exists to catch.
 *
 *   The rope slot is cached separately because it is SHARED across heads: 64 values per
 *   position, not per head. Folding it into the per-head block would waste 96x the space
 *   and, worse, invites treating it as per-head somewhere.
 *
 * kvc == NULL selects the self-contained path, which recomputes all keys and values
 * from x and caches nothing. Both paths must produce identical output; the op fixtures
 * gate the uncached path and tests/unit/k3_model.c gates them against each other.
 */
void k3_mla_cached(float *out, const float *x, const K3MlaW *w, const K3Cfg *c,
                   int T, float *scratch,
                   float *kvc, float *ropec, int cached, int cap)
{
    const int E  = c->hidden, H = c->n_heads;
    const int qn = c->qk_nope, qr = c->qk_rope, vh = c->v_head;
    const int qh = qn + qr;                       /* 192: the FULL head width      */
    const int kvw = c->kv_lora + qr;              /* 576: latent + shared rope slot */
    const int kvd = qn + vh;                      /* 256: cached width per head    */
    const float scale = 1.0f / sqrtf((float)qh);  /* :359, over qh not qn           */
    /* The absorbed layout is a different cache shape, so it has to branch before any
     * indexing happens. Without a cache there is nothing to compress and the flag is
     * ignored: k3_mla must keep behaving exactly as the op fixtures gate it. */
    if (c->mla_latent_kv && kvc) {
        k3_mla_cached_latent(out, x, w, c, T, scratch, kvc, ropec, cached, cap);
        return;
    }
    if (!kvc) cached = 0;
    const int last = cached + T - 1;              /* highest absolute position      */
    if (kvc && last >= cap) {
        fprintf(stderr, "k3_mla: position %d exceeds KV cache capacity %d\n", last, cap);
        return;
    }

    /* Scratch layout. Every region below is DISJOINT and must stay so. Overlapping
     * any two of them can appear to work, aliasing the gate buffer onto q, say, is
     * safe only while H*vh < H*qh holds, but that is an accident of the released
     * dimensions, not an invariant, and it breaks silently the moment v_head grows.
     * Size the buffer with k3_mla_scratch_cached(); do not compute it by hand. */
    float *q    = scratch;                          /* [T][H][qh]     */
    float *ct   = q    + (size_t)T * H * qh;        /* [kvw] transient, one token */
    float *ql   = ct   + (size_t)kvw;               /* [q_lora]       */
    float *acc  = ql   + (size_t)c->q_lora;         /* [H][vh]        */
    float *gbuf = acc  + (size_t)H * vh;            /* [H][vh] gate   */
    float *sc   = gbuf + (size_t)H * vh;            /* [last+1] scores */
    /* Without a cache the keys/values live in scratch and cover only this call. */
    float *kvs  = sc   + (size_t)(last + 1);        /* [T][H][kvd]    */
    float *rps  = kvs  + (kvc ? 0 : (size_t)T * H * kvd);   /* [T][qr] */

    #define K3_KV_AT(p)   (kvc   ? kvc   + (size_t)(p) * H * kvd : kvs + (size_t)(p) * H * kvd)
    #define K3_ROPE_AT(p) (ropec ? ropec + (size_t)(p) * qr      : rps + (size_t)(p) * qr)

    /* ---- per-token projections ---- */
    for (int t = 0; t < T; t++) {
        const int p = cached + t;
        const float *xt = x + (size_t)t * E;
        k3_mmw(ql, xt, w->q_a, w->wdt, E, c->q_lora);
        k3_rmsnorm(ql, ql, w->q_a_norm, c->q_lora, c->rms_eps);
        k3_mmw(q + (size_t)t * H * qh, ql, w->q_b, w->wdt, c->q_lora, H * qh);

        /* ONE projection emits the compressed latent AND the shared rope slot */
        k3_mmw(ct, xt, w->kv_a, w->wdt, E, kvw);
        /* the norm covers the latent only, never the rope slot */
        k3_rmsnorm(ct, ct, w->kv_a_norm, c->kv_lora, c->rms_eps);
        memcpy(K3_ROPE_AT(p), ct + c->kv_lora, (size_t)qr * sizeof(float));
        k3_mmw(K3_KV_AT(p), ct, w->kv_b, w->wdt, c->kv_lora, H * kvd);
    }

    /* ---- attention, per head, causal ---- */
    for (int t = 0; t < T; t++) {
        const int p = cached + t;
        for (int h = 0; h < H; h++) {
            const float *qt = q + ((size_t)t * H + h) * qh;
            float m = -INFINITY;
            for (int s = 0; s <= p; s++) {                 /* causal: s <= p */
                const float *ks = K3_KV_AT(s) + (size_t)h * kvd;
                const float *kr = K3_ROPE_AT(s);           /* shared slot */
                double d = 0.0;
                for (int i = 0; i < qn; i++) d += (double)qt[i] * (double)ks[i];
                /* the rope slot is UNROTATED but still scored, and the SAME 64
                 * values serve every head. Dropping this term is the silent bug. */
                for (int i = 0; i < qr; i++) d += (double)qt[qn + i] * (double)kr[i];
                sc[s] = (float)d * scale;
                if (sc[s] > m) m = sc[s];
            }
            double z = 0.0;
            for (int s = 0; s <= p; s++) { sc[s] = expf(sc[s] - m); z += sc[s]; }

            float *o = acc + (size_t)h * vh;
            for (int j = 0; j < vh; j++) o[j] = 0.0f;
            for (int s = 0; s <= p; s++) {
                const float pr = (float)(sc[s] / z);
                const float *vs = K3_KV_AT(s) + (size_t)h * kvd + qn;
                for (int j = 0; j < vh; j++) o[j] += pr * vs[j];
            }
        }

        /* ---- output gate then projection. Gate BEFORE o_proj, and no norm on it,
         * unlike KDA which norms first. :470-473 ---- */
        if (w->g) {
            k3_mmw(gbuf, x + (size_t)t * E, w->g, w->wdt, E, H * vh);
            for (int i = 0; i < H * vh; i++)
                acc[i] *= 1.0f / (1.0f + expf(-gbuf[i]));
        }
        k3_mmw(out + (size_t)t * E, acc, w->o, w->wdt, H * vh, E);
    }
    #undef K3_KV_AT
    #undef K3_ROPE_AT
}

/* Accumulate the scaled ROWS of a tagged weight matrix:
 *     dst[l] = sum_r src[r] * W[(r0 + r) * ncol + l]
 *
 * This contracts over the ROW index, which is the transpose of what k3_mmw does, and
 * it is the one primitive MLA absorption needs. It stays cache friendly because each
 * step is a contiguous axpy along one row; nothing is strided.
 *
 * No zero-skipping on src[r]: a * W is not always 0 when a is 0, and dropping the term
 * would diverge from the expanded path on non-finite weights instead of matching it.
 */
static void k3_mmw_rows_t(float *dst, const float *src, const void *W, int wdt,
                          size_t r0, int nrow, int ncol)
{
    for (int l = 0; l < ncol; l++) dst[l] = 0.0f;
    if (wdt == K3_WBF16) {
        const uint16_t *wr = (const uint16_t *)W + r0 * (size_t)ncol;
        for (int r = 0; r < nrow; r++, wr += ncol) {
            const float a = src[r];
            for (int l = 0; l < ncol; l++) dst[l] += a * k3_bf16f(wr[l]);
        }
    } else {
        const float *wr = (const float *)W + r0 * (size_t)ncol;
        for (int r = 0; r < nrow; r++, wr += ncol) {
            const float a = src[r];
            for (int l = 0; l < ncol; l++) dst[l] += a * wr[l];
        }
    }
}

/* MLA with the compressed latent cached instead of the expanded per-head k and v.
 *
 * WHY THIS IS NOT THE VERSION k3_mla_cached REJECTS
 *   The comment above k3_mla_cached rejects latent caching because re-expanding every
 *   cached position through kv_b costs an O(T) sweep of 12.6M-MAC matmuls per layer
 *   per token. That is true of the naive form. This one never re-expands. kv_b splits
 *   per head into W_UK (rows 0..qk_nope) and W_UV (rows qk_nope..qk_nope+v_head), and
 *   both fold out of the O(T) loop by pure reassociation:
 *
 *     score:  q . (W_UK[h] . c)        ==  (W_UK[h]^T . q) . c
 *     output: sum_s p_s (W_UV[h] . c_s) ==  W_UV[h] . (sum_s p_s c_s)
 *
 *   So kv_b is touched twice per head per TOKEN -- once to fold into the query, once to
 *   expand the accumulated latent -- and never once per position. What is left in the
 *   O(T) loop is a 512-wide dot instead of a 128-wide one and a 512-wide accumulate
 *   instead of 128, so the per-position arithmetic rises 3.4x while the per-position
 *   MEMORY falls 42.78x. On this engine the attention path is a rounding error next to
 *   25.83 GB of expert reads per token, and the memory is the wall.
 *
 * EXACTNESS
 *   Both identities above are reassociations, not approximations: no term is dropped
 *   and no rank is truncated. Float addition is not associative, so the last bits move;
 *   the tiny-model oracle gates this path against the expanded one on TOKENS, which is
 *   the property that has to hold.
 *
 * The rope term is untouched. It is scored against the shared 64-value slot exactly as
 * the expanded path does, and skipping it remains the silent bug it always was.
 */
void k3_mla_cached_latent(float *out, const float *x, const K3MlaW *w, const K3Cfg *c,
                          int T, float *scratch,
                          float *kvc, float *ropec, int cached, int cap)
{
    const int E  = c->hidden, H = c->n_heads;
    const int qn = c->qk_nope, qr = c->qk_rope, vh = c->v_head;
    const int qh = qn + qr;                       /* 192: the FULL head width      */
    const int kvw = c->kv_lora + qr;              /* 576: latent + shared rope slot */
    const int kl  = c->kv_lora;                   /* 512: what actually gets cached */
    const int kvd = qn + vh;                      /* 256: kv_b's per-head row block */
    const float scale = 1.0f / sqrtf((float)qh);  /* over qh, not qn, as ever       */
    const int last = cached + T - 1;
    if (last >= cap) {
        fprintf(stderr, "k3_mla_latent: position %d exceeds KV cache capacity %d\n",
                last, cap);
        return;
    }

    /* Disjoint regions, same discipline as k3_mla_cached. qa and cacc replace the
     * expanded key/value scratch; size with k3_mla_scratch_cached. */
    float *q    = scratch;                          /* [T][H][qh]  */
    float *ct   = q    + (size_t)T * H * qh;        /* [kvw] transient, one token */
    float *ql   = ct   + (size_t)kvw;               /* [q_lora]    */
    float *qa   = ql   + (size_t)c->q_lora;         /* [kl] absorbed query, one head */
    float *cacc = qa   + (size_t)kl;                /* [kl] latent-space accumulator */
    float *acc  = cacc + (size_t)kl;                /* [H][vh]     */
    float *gbuf = acc  + (size_t)H * vh;            /* [H][vh] gate */
    float *sc   = gbuf + (size_t)H * vh;            /* [last+1] scores */

    /* ---- per-token projections. The latent is cached AS IS; kv_b is not applied. ---- */
    for (int t = 0; t < T; t++) {
        const int p = cached + t;
        const float *xt = x + (size_t)t * E;
        k3_mmw(ql, xt, w->q_a, w->wdt, E, c->q_lora);
        k3_rmsnorm(ql, ql, w->q_a_norm, c->q_lora, c->rms_eps);
        k3_mmw(q + (size_t)t * H * qh, ql, w->q_b, w->wdt, c->q_lora, H * qh);

        k3_mmw(ct, xt, w->kv_a, w->wdt, E, kvw);
        /* the norm covers the latent only, never the rope slot */
        k3_rmsnorm(ct, ct, w->kv_a_norm, c->kv_lora, c->rms_eps);
        memcpy(ropec + (size_t)p * qr, ct + kl, (size_t)qr * sizeof(float));
        memcpy(kvc   + (size_t)p * kl, ct,      (size_t)kl * sizeof(float));
    }

    /* ---- attention, per head, causal ---- */
    for (int t = 0; t < T; t++) {
        const int p = cached + t;
        for (int h = 0; h < H; h++) {
            const float *qt = q + ((size_t)t * H + h) * qh;
            /* fold W_UK[h] into the query, ONCE for this head and token */
            k3_mmw_rows_t(qa, qt, w->kv_b, w->wdt, (size_t)h * kvd, qn, kl);

            float m = -INFINITY;
            for (int s = 0; s <= p; s++) {                 /* causal: s <= p */
                const float *cs = kvc   + (size_t)s * kl;
                const float *kr = ropec + (size_t)s * qr;  /* shared slot */
                double d = 0.0;
                for (int i = 0; i < kl; i++) d += (double)qa[i] * (double)cs[i];
                for (int i = 0; i < qr; i++) d += (double)qt[qn + i] * (double)kr[i];
                sc[s] = (float)d * scale;
                if (sc[s] > m) m = sc[s];
            }
            double z = 0.0;
            for (int s = 0; s <= p; s++) { sc[s] = expf(sc[s] - m); z += sc[s]; }

            /* accumulate in LATENT space, then expand once through W_UV[h] */
            for (int i = 0; i < kl; i++) cacc[i] = 0.0f;
            for (int s = 0; s <= p; s++) {
                const float pr = (float)(sc[s] / z);
                const float *cs = kvc + (size_t)s * kl;
                for (int i = 0; i < kl; i++) cacc[i] += pr * cs[i];
            }

            float *o = acc + (size_t)h * vh;
            for (int j = 0; j < vh; j++) {
                const size_t row = ((size_t)h * kvd + qn + j) * (size_t)kl;
                double d = 0.0;
                if (w->wdt == K3_WBF16) {
                    const uint16_t *wr = (const uint16_t *)w->kv_b + row;
                    for (int i = 0; i < kl; i++)
                        d += (double)cacc[i] * (double)k3_bf16f(wr[i]);
                } else {
                    const float *wr = (const float *)w->kv_b + row;
                    for (int i = 0; i < kl; i++) d += (double)cacc[i] * (double)wr[i];
                }
                o[j] = (float)d;
            }
        }

        /* ---- output gate then projection. Identical to the expanded path. ---- */
        if (w->g) {
            k3_mmw(gbuf, x + (size_t)t * E, w->g, w->wdt, E, H * vh);
            for (int i = 0; i < H * vh; i++)
                acc[i] *= 1.0f / (1.0f + expf(-gbuf[i]));
        }
        k3_mmw(out + (size_t)t * E, acc, w->o, w->wdt, H * vh, E);
    }
}

void k3_mla(float *out, const float *x, const K3MlaW *w, const K3Cfg *c,
            int T, float *scratch)
{
    k3_mla_cached(out, x, w, c, T, scratch, NULL, NULL, 0, 0);
}

/* ---------------------------------------------------------------- router ---- */
void k3_router(int *idx, float *w, const float *x, const float *W,
               const float *bias, int hidden, int n_experts, int topk,
               int renorm, float routed_scale)
{
    /* Returning early here would leave idx[] and w[] untouched, and k3_moe forms
     * `w->w1 + idx[j]*I*L` from them one line later -- an arbitrary pointer built from
     * uninitialised stack. */
    float *score  = (float *)malloc((size_t)n_experts * sizeof(float));
    float *choice = (float *)malloc((size_t)n_experts * sizeof(float));
    if (!score || !choice) k3_fatal_oom("router scores", (size_t)n_experts * sizeof(float) * 2);

    /* logits in float32 with no bias, then an independent sigmoid per expert. The
     * reference upcasts both operands explicitly; a double accumulator here matches
     * it and costs nothing at this width. */
    /* PARALLEL over experts, and bit-identical because of it.
     *
     * This is 896 dot products of length 7168 = 6.4M multiply-adds, per token, per MoE
     * layer, so 590M across the 92 of them -- and it ran on ONE core while every other
     * matmul in the engine was already threaded. It is pure arithmetic with no I/O to
     * hide behind, so it sat squarely on the critical path.
     *
     * Each iteration writes only its own score[e] and choice[e], and the ACCUMULATION
     * ORDER INSIDE an expert is untouched: thread t still sums i = 0..hidden-1 in
     * sequence into its own double. Splitting the outer loop therefore cannot change a
     * single bit, which is why this needs no tolerance and no re-gating. */
#ifdef _OPENMP
#   pragma omp parallel for schedule(static)
#endif
    for (int e = 0; e < n_experts; e++) {
        const float *row = W + (size_t)e * hidden;
        double acc = 0.0;
        for (int i = 0; i < hidden; i++) acc += (double)row[i] * (double)x[i];
        score[e]  = 1.0f / (1.0f + expf(-(float)acc));
        choice[e] = score[e] + (bias ? bias[e] : 0.0f);   /* selection score only */
    }

    /* top-k by repeated max. n_experts is 896 and topk is 16, so this is 14k
     * comparisons per token per layer: cheap next to an 18 MB expert read, and it
     * avoids a sort. Marking taken entries with -INFINITY keeps ties deterministic
     * in first-index order, matching a stable selection. */
    for (int j = 0; j < topk; j++) {
        int best = -1; float bv = -INFINITY;
        for (int e = 0; e < n_experts; e++)
            if (choice[e] > bv) { bv = choice[e]; best = e; }
        if (best < 0) { idx[j] = 0; w[j] = 0.0f; continue; }
        idx[j] = best;
        w[j]   = score[best];              /* UNBIASED score, not choice[best] */
        choice[best] = -INFINITY;
    }

    if (renorm && topk > 1) {
        double s = 0.0;
        for (int j = 0; j < topk; j++) s += (double)w[j];
        const float inv = (float)(1.0 / (s + 1e-20));
        for (int j = 0; j < topk; j++) w[j] *= inv;
    }
    for (int j = 0; j < topk; j++) w[j] *= routed_scale;

    free(score); free(choice);
}

/* --------------------------------------------------------------- AttnRes ---- */
void k3_attn_res(float *out, const float *src, const float *fold,
                 int nsrc, int n, float eps)
{
    /* Returning early would leave `out` holding the previous layer's residual, which
     * the caller cannot distinguish from a computed one. */
    float *score = (float *)malloc((size_t)nsrc * sizeof(float));
    if (!score) k3_fatal_oom("AttnRes scores", (size_t)nsrc * sizeof(float));

    for (int s = 0; s < nsrc; s++) {
        const float *v = src + (size_t)s * n;
        double ss = 0.0;
        for (int i = 0; i < n; i++) ss += (double)v[i] * (double)v[i];
        const float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
        /* key is the NORMALISED source; fold already carries norm.weight*proj.weight */
        double acc = 0.0;
        for (int i = 0; i < n; i++) acc += (double)(v[i] * inv) * (double)fold[i];
        score[s] = (float)acc;
    }

    float m = score[0];
    for (int s = 1; s < nsrc; s++) if (score[s] > m) m = score[s];
    double z = 0.0;
    for (int s = 0; s < nsrc; s++) { score[s] = expf(score[s] - m); z += score[s]; }

    for (int i = 0; i < n; i++) out[i] = 0.0f;
    for (int s = 0; s < nsrc; s++) {
        const float p = (float)(score[s] / z);
        const float *v = src + (size_t)s * n;   /* the RAW source, not the key */
        for (int i = 0; i < n; i++) out[i] += p * v[i];
    }
    free(score);
}

/* Exact scratch requirement for k3_mla. Callers should use this rather than
 * duplicating the arithmetic; getting it wrong overruns silently. */
/* Scratch for the self-contained path: keys and values live here, so they scale with T.
 * `cap` is the highest position that will be attended over plus one; without a cache
 * that is just T. */
size_t k3_mla_scratch_cached(const K3Cfg *c, int T, int cap, int cached_mode)
{
    const int H = c->n_heads, qh = c->qk_nope + c->qk_rope, vh = c->v_head;
    const size_t kvd = (size_t)(c->qk_nope + vh);
    size_t n = (size_t)T * H * qh                      /* q            */
             + (size_t)(c->kv_lora + c->qk_rope)       /* ct transient */
             + (size_t)c->q_lora
             + (size_t)2 * H * vh                      /* acc, gbuf    */
             + (size_t)(cap > T ? cap : T);            /* scores       */
    if (!cached_mode) n += (size_t)T * H * kvd + (size_t)T * c->qk_rope;
    /* The absorbed path swaps the expanded key/value scratch for two latent-width
     * buffers: qa (the folded query) and cacc (the latent accumulator). Counted
     * unconditionally when the flag is set, so ONE sizing call is safe for either
     * path and a caller can never under-allocate by picking the wrong one. */
    if (c->mla_latent_kv) n += (size_t)2 * c->kv_lora;
    return n;
}

size_t k3_mla_scratch(const K3Cfg *c, int T)
{
    return k3_mla_scratch_cached(c, T, T, 0);
}

/* ------------------------------------------------------- Stable LatentMoE ---- */
/* Verified against modeling_kimi_linear.py:815-838. The ORDER is load bearing:
 *   1. route on the FULL hidden width, before any projection      :818
 *   2. down-project to the latent width                            :822
 *   3. run the selected experts IN LATENT SPACE and sum, weighted  :825
 *   4. RMSNorm the AGGREGATE, never per expert                     :831
 *   5. up-project back to hidden                                   :832
 *   6. add the shared expert computed on the ORIGINAL input,
 *      with NO routing weight and NO scaling                       :837
 *
 * Routed experts live at the latent width (latent -> moe_inter -> latent); the
 * shared expert is one wider MLP at full width with intermediate moe_inter*n_shared.
 *
 * Every scratch region below is DISJOINT and must stay so. Reusing the gate/up buffer
 * for the down-projection output is safe only while 2*moe_inter >= latent. That holds
 * for the released config and for the tiny one, but it is an accident of the
 * numbers rather than an invariant, and it is the same class of hazard documented at
 * the scratch layout in k3_mla_cached. Size with k3_moe_scratch().
 */
void k3_moe(float *out, const float *x, const K3MoeW *w, const K3Cfg *c,
            int T, int *idx, float *wt, float *scratch)
{
    const int E = c->hidden, L = c->latent, I = c->moe_inter;
    const int SI = I * c->n_shared;

    float *z    = scratch;              /* [L]    latent input              */
    float *accL = z    + L;             /* [L]    weighted expert aggregate */
    float *gu   = accL + L;             /* [2*I]  gate|up, one expert       */
    float *act  = gu   + 2 * I;         /* [I]    after SiTU                */
    float *edn  = act  + I;             /* [L]    expert down-projection    */
    float *sgu  = edn  + L;             /* [2*SI] shared gate|up            */
    float *sact = sgu  + 2 * SI;        /* [SI]   shared after SiTU         */
    float *sdn  = sact + SI;            /* [E]    shared down-projection    */

    /* More than one token in hand means the expert sweep can be inverted; see
     * k3_moe_batched. One token has nothing to amortise and takes the path below,
     * unchanged. */
    if (T > 1) {
        k3_moe_batched(out, x, w, c, T, sdn + E);
        return;
    }

    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * E;
        float *ot = out + (size_t)t * E;

        /* 1. route on the FULL width, before the down-projection */
        k3_router(idx, wt, xt, w->gate, w->bias, E, c->n_experts, c->topk,
                  c->moe_renorm, c->routed_scale);

        /* 2. down-project into the latent space */
        k3_mmw(z, xt, w->down, w->wdt, E, L);

        /* 3. the selected experts, in latent space, weighted and summed */
        for (int i = 0; i < L; i++) accL[i] = 0.0f;
        /* Hand the WHOLE top-k to the source first, so its reads can overlap. Without
         * this the loop below misses, blocks on a 17.55 MB read, computes, misses
         * again: a queue depth of one against a drive that needs depth to reach its
         * rated bandwidth. getmany is optional and may be NULL, in which case nothing
         * changes and the loop reads them one at a time exactly as before. */
        if (w->src && w->src->getmany) w->src->getmany(w->src, w->layer, idx, c->topk);
        for (int j = 0; j < c->topk; j++) {
            if (w->src) {
                /* Streamed: the expert stays MXFP4 and the matmul reads nibbles. */
                K3ExpertQ q;
                if (w->src->get(w->src, w->layer, idx[j], &q) != 0) {
                    /* Never drop an expert silently. A bare `continue` here is
                     * invisible from the outside: one transient short read or EIO
                     * leaves this token's routed output missing 1/16 of its weighted
                     * sum, the run completes, prints a plausible token, and reports
                     * success. Wrong output that looks right is the worst failure this
                     * engine can produce, so the drop is counted in the global
                     * k3_expert_drops and every caller MUST fail the run on a non-zero
                     * count (src/cli/k3_run.c does; see docs/API.md). */
                    k3_expert_drops++;
                    fprintf(stderr, "EXPERT DROP: layer %d expert %d failed to load; "
                                    "this token is CORRUPT\n", w->layer, idx[j]);
                    continue;
                }
                k3_matmul_mxfp4(gu,     z, q.p1, q.s1, L, I, K3_MXFP4_GROUP);
                k3_matmul_mxfp4(gu + I, z, q.p3, q.s3, L, I, K3_MXFP4_GROUP);
                k3_situ_glu(act, gu, I, c->situ_b1, c->situ_b2);
                k3_matmul_mxfp4(edn, act, q.p2, q.s2, I, L, K3_MXFP4_GROUP);
            } else {
                const float *e1 = w->w1 + (size_t)idx[j] * I * L;   /* gate */
                const float *e3 = w->w3 + (size_t)idx[j] * I * L;   /* up   */
                const float *e2 = w->w2 + (size_t)idx[j] * L * I;   /* down */
                k3_matmul(gu,     z, e1, L, I);
                k3_matmul(gu + I, z, e3, L, I);
                k3_situ_glu(act, gu, I, c->situ_b1, c->situ_b2);
                k3_matmul(edn, act, e2, I, L);
            }
            const float wj = wt[j];
            for (int i = 0; i < L; i++) accL[i] += wj * edn[i];
        }

        /* 4. RMSNorm the AGGREGATE (not per expert), then 5. up-project */
        if (c->latent_norm) k3_rmsnorm(accL, accL, w->latent_norm, L, c->rms_eps);
        k3_mmw(ot, accL, w->up, w->wdt, L, E);

        /* 6. shared expert on the ORIGINAL full-width input, added UNWEIGHTED */
        k3_mmw(sgu,      xt, w->sh1, w->wdt, E, SI);
        k3_mmw(sgu + SI, xt, w->sh3, w->wdt, E, SI);
        k3_situ_glu(sact, sgu, SI, c->situ_b1, c->situ_b2);
        k3_mmw(sdn, sact, w->sh2, w->wdt, SI, E);
        for (int i = 0; i < E; i++) ot[i] += sdn[i];
    }
}

/* The inverted expert sweep: route the whole chunk first, then walk the DISTINCT
 * experts once each and apply every one to all the tokens that routed it.
 *
 * WHY THIS IS THE WHOLE GAME
 *   k3_moe above is token-major: T tokens cost T*topk expert fetches even when the
 *   same expert serves several of them. Worse, in decode the reuse distance between
 *   two uses of one expert is a full sweep of the other 91 MoE layers, about 1,472
 *   intervening requests, so LRU evicts it every time no matter how big the cache is.
 *   That is why docs/data/expert-cache-capacity.txt reports only 36.24% hit at 8 GB
 *   AND at 64 GB: eight times the RAM buys nothing at all.
 *
 *   Inverting the loop collapses that distance to zero. Every use of an expert happens
 *   back to back, so the fetch count drops to the number of DISTINCT experts the chunk
 *   touches, which is the compulsory minimum. Replaying the repo's own trace
 *   (tests/fixtures/expert_trace.bin) shows what that is worth:
 *
 *       tokens per sweep     distinct experts      GB per token
 *          1                        948               16.63
 *          8                      7,026               15.41
 *         16                      8,509                9.33
 *         32                      9,021                4.95
 *         68                     10,010                2.58
 *
 *   2.58 GB/token is exactly what the LRU cache reaches at 192 GB of RAM. This path
 *   reaches it holding ONE expert at a time. The sweep is Belady-optimal by
 *   construction rather than by luck: the whole chunk's routing is computed before any
 *   weight is touched, so the access sequence is known in advance.
 *
 * WHAT IS AND IS NOT CHANGED
 *   The arithmetic is identical and every FLOP still happens: an expert applied to
 *   five tokens still runs five times. Only the ORDER of fetches changes, and with it
 *   the order in which each token's latent aggregate accumulates -- expert-id order
 *   here, descending-score order in the token-major path. Float addition is not
 *   associative, so the last bits move; GATE 1 and GATE 2 of the tiny-model oracle
 *   gate this path on TOKENS, which is the property that must hold.
 *
 *   Chunked at K3_MOE_CHUNK so scratch stays bounded for long prefills. The trace
 *   above shows the distinct count saturating well before 64 tokens, so a larger chunk
 *   would buy little and cost memory proportional to T.
 */
void k3_moe_batched(float *out, const float *x, const K3MoeW *w, const K3Cfg *c,
                    int T, float *scratch)
{
    const int E = c->hidden, L = c->latent, I = c->moe_inter;
    const int SI = I * c->n_shared, K = c->topk, NE = c->n_experts;
    const int CH = T < K3_MOE_CHUNK ? T : K3_MOE_CHUNK;

    float *zb   = scratch;                    /* [CH][L]  latent inputs        */
    float *accb = zb   + (size_t)CH * L;      /* [CH][L]  latent aggregates    */
    float *rwt  = accb + (size_t)CH * L;      /* [CH][K]  routing weights      */
    float *gu   = rwt  + (size_t)CH * K;      /* [2*I]                         */
    float *act  = gu   + 2 * I;               /* [I]                           */
    float *edn  = act  + I;                   /* [L]                           */
    float *sgu  = edn  + L;                   /* [2*SI]                        */
    float *sact = sgu  + 2 * SI;              /* [SI]                          */
    float *sdn  = sact + SI;                  /* [E]                           */
    int   *ridx = (int *)(sdn + E);           /* [CH][K]  routed expert ids    */
    int   *cnt  = ridx + (size_t)CH * K;      /* [NE+1]   counting-sort bins   */
    int   *ord  = cnt  + NE + 1;              /* [CH*K]   entries by expert    */
    int   *dist = ord  + (size_t)CH * K;      /* [CH*K]   distinct ids, sorted */
    int   *fill = dist + (size_t)CH * K;      /* [NE]     running bin offsets   */

    for (int t0 = 0; t0 < T; t0 += CH) {
        const int n = (T - t0 < CH) ? T - t0 : CH;

        /* 1. route every token of the chunk, and down-project it, BEFORE any weight
         *    is touched. This is what makes the access sequence known in advance. */
        for (int t = 0; t < n; t++) {
            const float *xt = x + (size_t)(t0 + t) * E;
            k3_router(ridx + (size_t)t * K, rwt + (size_t)t * K, xt, w->gate, w->bias,
                      E, NE, K, c->moe_renorm, c->routed_scale);
            k3_mmw(zb + (size_t)t * L, xt, w->down, w->wdt, E, L);
        }
        for (size_t i = 0; i < (size_t)n * L; i++) accb[i] = 0.0f;

        /* 2. counting sort of the n*K (expert, token) entries by expert id. Linear in
         *    the entries plus the expert count, and it needs no comparator, so there
         *    is no qsort context to smuggle through a global. */
        for (int e = 0; e <= NE; e++) cnt[e] = 0;
        for (int i = 0; i < n * K; i++) cnt[ridx[i] + 1]++;
        for (int e = 0; e < NE; e++) cnt[e + 1] += cnt[e];
        int ndist = 0;
        /* fill is its OWN [NE] buffer, not an alias of dist. dist holds at most CH*K
         * entries and NE can exceed that -- n_experts 8 with topk 2 and a chunk of 3
         * is enough -- so aliasing them writes past the end for small models. */
        for (int e = 0; e < NE; e++) fill[e] = cnt[e];
        for (int i = 0; i < n * K; i++) ord[fill[ridx[i]]++] = i;
        for (int e = 0; e < NE; e++) if (cnt[e + 1] > cnt[e]) dist[ndist++] = e;

        /* 3. one hint for the whole chunk, then one fetch per DISTINCT expert */
        if (w->src && w->src->getmany) w->src->getmany(w->src, w->layer, dist, ndist);

        for (int d = 0; d < ndist; d++) {
            const int e = dist[d];
            K3ExpertQ q;
            const float *e1 = NULL, *e3 = NULL, *e2 = NULL;
            if (w->src) {
                if (w->src->get(w->src, w->layer, e, &q) != 0) {
                    /* Same contract as the token-major path: never drop silently. Here
                     * one failed fetch corrupts EVERY token in the chunk that routed
                     * this expert, so the message says how many. */
                    k3_expert_drops++;
                    fprintf(stderr, "EXPERT DROP: layer %d expert %d failed to load; "
                                    "%d token(s) in this chunk are CORRUPT\n",
                            w->layer, e, cnt[e + 1] - cnt[e]);
                    continue;
                }
            } else {
                e1 = w->w1 + (size_t)e * I * L;
                e3 = w->w3 + (size_t)e * I * L;
                e2 = w->w2 + (size_t)e * L * I;
            }
            for (int s = cnt[e]; s < cnt[e + 1]; s++) {
                const int i = ord[s], t = i / K;
                const float *z = zb + (size_t)t * L;
                if (w->src) {
                    k3_matmul_mxfp4(gu,     z, q.p1, q.s1, L, I, K3_MXFP4_GROUP);
                    k3_matmul_mxfp4(gu + I, z, q.p3, q.s3, L, I, K3_MXFP4_GROUP);
                    k3_situ_glu(act, gu, I, c->situ_b1, c->situ_b2);
                    k3_matmul_mxfp4(edn, act, q.p2, q.s2, I, L, K3_MXFP4_GROUP);
                } else {
                    k3_matmul(gu,     z, e1, L, I);
                    k3_matmul(gu + I, z, e3, L, I);
                    k3_situ_glu(act, gu, I, c->situ_b1, c->situ_b2);
                    k3_matmul(edn, act, e2, I, L);
                }
                const float wj = rwt[i];
                float *acc = accb + (size_t)t * L;
                for (int j = 0; j < L; j++) acc[j] += wj * edn[j];
            }
        }

        /* 4-6. per token: norm the AGGREGATE, up-project, then the shared expert on
         *      the ORIGINAL full-width input, added UNWEIGHTED. Unchanged. */
        for (int t = 0; t < n; t++) {
            const float *xt = x + (size_t)(t0 + t) * E;
            float *ot = out + (size_t)(t0 + t) * E;
            float *acc = accb + (size_t)t * L;
            if (c->latent_norm) k3_rmsnorm(acc, acc, w->latent_norm, L, c->rms_eps);
            k3_mmw(ot, acc, w->up, w->wdt, L, E);

            k3_mmw(sgu,      xt, w->sh1, w->wdt, E, SI);
            k3_mmw(sgu + SI, xt, w->sh3, w->wdt, E, SI);
            k3_situ_glu(sact, sgu, SI, c->situ_b1, c->situ_b2);
            k3_mmw(sdn, sact, w->sh2, w->wdt, SI, E);
            for (int i = 0; i < E; i++) ot[i] += sdn[i];
        }
    }
}

size_t k3_moe_scratch(const K3Cfg *c)
{
    const int SI = c->moe_inter * c->n_shared;
    const size_t tokmajor =
           (size_t)2 * c->latent          /* z, accL            */
         + (size_t)3 * c->moe_inter       /* gu (2*I) + act (I) */
         + (size_t)c->latent              /* edn                */
         + (size_t)3 * SI                 /* sgu (2*SI) + sact  */
         + (size_t)c->hidden;             /* sdn                */
    /* The batched path is carved out AFTER the token-major region, so k3_moe can hand
     * it `sdn + E` and both layouts stay valid at once. Sized at the fixed chunk, not
     * at T, which is the point of chunking. */
    const size_t CH = K3_MOE_CHUNK;
    const size_t batched =
           (size_t)2 * CH * c->latent     /* zb, accb           */
         + CH * (size_t)c->topk           /* rwt                */
         + (size_t)3 * c->moe_inter + (size_t)c->latent
         + (size_t)3 * SI + (size_t)c->hidden          /* its own gu..sdn */
         + CH * (size_t)c->topk           /* ridx               */
         + (size_t)c->n_experts + 1       /* cnt                */
         + (size_t)2 * CH * c->topk       /* ord, dist          */
         + (size_t)c->n_experts;          /* fill               */
    return tokmajor + batched;
}

/* --------------------------------------------------------- KDA full layer ---- */
/* L2 normalisation over the last dimension. The reference uses the SUM of squares
 * with eps inside the rsqrt, NOT the mean: k3_ref.py l2norm(). Using the mean here
 * scales every q and k by sqrt(d_k) and quietly changes the attention temperature. */
static void l2norm_(float *v, int n, float eps)
{
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)v[i] * (double)v[i];
    const float inv = (float)(1.0 / sqrt(ss + (double)eps));
    for (int i = 0; i < n; i++) v[i] *= inv;
}

size_t k3_kda_scratch(const K3Cfg *c, int T)
{
    const size_t P = (size_t)c->kda_heads * c->kda_head_dim;
    return 3 * (size_t)T * P        /* q, k, v after conv            */
         + 2 * (size_t)T * P        /* z then alpha                  */
         + (size_t)T * c->kda_heads /* beta                          */
         + (size_t)T * P            /* recurrence output             */
         + 2 * P                    /* gate buffer and one work row  */
         + (size_t)c->kda_head_dim  /* f_a output                    */
         /* One expanded head of the recurrent matrix, for the bf16-state path. Counted
          * only when that path can run, so the fp32 default allocates nothing extra. */
         + (c->kda_state_bf16 ? (size_t)c->kda_head_dim * c->kda_head_dim : 0);
}

void k3_kda_layer(float *out, const float *x, const K3KdaW *w, const K3Cfg *c,
                  int T, float *state, float *scratch)
{
    const int E = c->hidden, H = c->kda_heads, D = c->kda_head_dim;
    const int P = H * D, K = c->conv_k, hist = K - 1;

    float *q  = scratch;                 float *k  = q + (size_t)T * P;
    float *v  = k + (size_t)T * P;       float *z  = v + (size_t)T * P;
    float *al = z + (size_t)T * P;       float *bt = al + (size_t)T * P;
    float *o  = bt + (size_t)T * H;      float *gb = o + (size_t)T * P;
    float *wr = gb + P;                  float *fa = wr + P;
    float *swork = fa + D;               /* [D*D] only used on the bf16-state path */

    /* 1. projections */
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * E;
        k3_mmw(q + (size_t)t * P, xt, w->q, w->wdt, E, P);
        k3_mmw(k + (size_t)t * P, xt, w->k, w->wdt, E, P);
        k3_mmw(v + (size_t)t * P, xt, w->v, w->wdt, E, P);
        k3_mmw(bt + (size_t)t * H, xt, w->b, w->wdt, E, H);
        /* ONE shared low-rank pair feeds every head: [E->D] then [D->H*D] */
        k3_mmw(fa, xt, w->f_a, w->wdt, E, D);
        k3_mmw(z + (size_t)t * P, fa, w->f_b, w->wdt, D, P);
    }

    /* 2. ShortConv with fused SiLU, carrying state across calls.
     * The history sits AFTER the recurrent matrix, whose size depends on whether that
     * matrix is bf16. Computing this offset by hand is how the two states end up
     * overlapping, so it comes from the same helper the callers size with. */
    const size_t smat_floats = c->kda_state_bf16
        ? ((size_t)H * D * D + 1) / 2 : (size_t)H * D * D;
    float *cs = state ? state + smat_floats : NULL;
    k3_shortconv(q, q, w->q_conv, cs ? cs : NULL, P, K, T);
    k3_shortconv(k, k, w->k_conv, cs ? cs + (size_t)P * hist : NULL, P, K, T);
    k3_shortconv(v, v, w->v_conv, cs ? cs + (size_t)2 * P * hist : NULL, P, K, T);

    /* 3. L2Norm on q and k ONLY, per head. v is deliberately left alone. */
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++) {
            l2norm_(q + (size_t)t * P + (size_t)h * D, D, 1e-6f);
            l2norm_(k + (size_t)t * P + (size_t)h * D, D, 1e-6f);
        }

    /* 4/5. beta and the decay chain */
    for (int t = 0; t < T; t++) {
        for (int h = 0; h < H; h++) bt[(size_t)t * H + h] = sigmoidf_(bt[(size_t)t * H + h]);
        k3_kda_decay(z + (size_t)t * P, al + (size_t)t * P, z + (size_t)t * P,
                     w->A_log, w->dt_bias, H, D, c->gate_lb);
    }

    /* 6. recurrence, per head, with q pre-scaled by d_k^-0.5.
     *
     * With kda_state_bf16 the matrix is stored halved and expanded into `swork` around
     * each step, leaving k3_kda_step -- which the op fixtures gate -- untouched. This
     * is NOT exact: it rounds a RECURRENT state, so error compounds across tokens
     * rather than cancelling. scale_test measures the drift at real widths; the oracle
     * gates it on tokens. Rounding is to nearest even, because a one-sided bias in a
     * state that feeds itself accumulates instead of averaging out. */
    float *S = state;
    float *Sown = NULL;                 /* declared BEFORE the branch: the goto below
                                         * must not jump past its initialisation, or
                                         * the free() at the end reads a wild pointer */
    if (c->kda_state_bf16 && state) {
        uint16_t *S16 = (uint16_t *)state;
        const float qs = 1.0f / sqrtf((float)D);
        const size_t DD = (size_t)D * D;
        for (int t = 0; t < T; t++)
            for (int h = 0; h < H; h++) {
                const size_t off = (size_t)t * P + (size_t)h * D;
                uint16_t *Sh = S16 + (size_t)h * DD;
                for (size_t i = 0; i < DD; i++) swork[i] = k3_bf16f(Sh[i]);
                for (int i = 0; i < D; i++) wr[i] = q[off + i] * qs;
                k3_kda_step(swork, o + off, wr, k + off, v + off,
                            al + off, bt[(size_t)t * H + h], D, D);
                for (size_t i = 0; i < DD; i++) Sh[i] = k3_f32bf(swork[i]);
            }
        goto kda_post;
    }

    if (!S) {
        /* Dereferenced at a computed offset immediately below; an unchecked NULL here
         * is a wild write, not a missing result. */
        Sown = (float *)calloc((size_t)H * D * D, sizeof(float));
        if (!Sown) k3_fatal_oom("KDA recurrent state", (size_t)H * D * D * sizeof(float));
        S = Sown;
    }
    const float qscale = 1.0f / sqrtf((float)D);
    for (int t = 0; t < T; t++)
        for (int h = 0; h < H; h++) {
            const size_t off = (size_t)t * P + (size_t)h * D;
            for (int i = 0; i < D; i++) wr[i] = q[off + i] * qscale;
            k3_kda_step(S + (size_t)h * D * D, o + off, wr, k + off, v + off,
                        al + off, bt[(size_t)t * H + h], D, D);
        }

kda_post:
    /* 7/8/9. head-wise RMSNorm, THEN the gate, THEN the output projection */
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * E;
        float *ot = o + (size_t)t * P;
        for (int h = 0; h < H; h++)
            k3_rmsnorm(ot + (size_t)h * D, ot + (size_t)h * D, w->o_norm, D, c->rms_eps);
        k3_mmw(gb, xt, w->g, w->wdt, E, P);
        for (int i = 0; i < P; i++) ot[i] *= sigmoidf_(gb[i]);
        k3_mmw(out + (size_t)t * E, ot, w->o, w->wdt, P, E);
    }
    free(Sown);
}

/* ----------------------------------------------------------- decoder layer ---- */
size_t k3_layer_scratch(const K3Cfg *c, int T)
{
    size_t a = k3_mla_scratch(c, T);
    size_t b = k3_kda_scratch(c, T);
    size_t m = k3_moe_scratch(c);
    size_t sub = a > b ? a : b;
    if (m > sub) sub = m;
    /* prefix_sum, tmp, fold vectors, one attn_res source stack, plus the sub-block */
    return (size_t)3 * T * c->hidden
         + (size_t)2 * c->hidden
         + (size_t)(c->n_layers / c->attn_res_block + 2) * c->hidden
         + (size_t)2 * c->dense_inter
         + sub;
}

/* The incremental form. Everything except MLA already carries its own state:
 *   - k3_kda_layer updates the recurrent matrix and the ShortConv history in place, so
 *     a decode step simply does not clear them.
 *   - The attn-res block stack is built per token from that token's own hidden states,
 *     with no dependency on earlier tokens, so T=1 needs nothing carried.
 * Only softmax attention has to see every earlier position, which is why the KV cache
 * exists and why it is threaded through here rather than hidden inside k3_mla.
 *
 * kvc == NULL gives exactly the behaviour k3_decoder_layer has always had. */
void k3_decoder_layer_inc(float *h, float *block_residual, int *n_blocks,
                          const K3LayerW *w, const K3Cfg *c, int layer_idx,
                          int T, float *state, float *scratch,
                          float *kvc, float *ropec, int cached, int cap)
{
    const int E = c->hidden;
    const int maxb = c->n_layers / c->attn_res_block + 2;

    float *pref   = scratch;                    /* [T][E] the running residual   */
    float *tmp    = pref + (size_t)T * E;       /* [T][E] module output          */
    float *hin    = tmp  + (size_t)T * E;       /* [T][E] normalised layer input */
    float *foldA  = hin  + (size_t)T * E;       /* [E] attention aggregator      */
    float *foldM  = foldA + E;                  /* [E] mlp aggregator            */
    float *src    = foldM + E;                  /* [maxb+1][E] source stack      */
    float *dgu    = src + (size_t)(maxb) * E;   /* [2*dense_inter]               */
    float *sub    = dgu + (size_t)2 * c->dense_inter;

    /* The norm gain and the scoring projection collapse to ONE vector. Folding them
     * here costs 2*hidden multiplies per layer; a real engine folds at load time. */
    for (int i = 0; i < E; i++) {
        foldA[i] = w->attn_res_norm[i] * w->attn_res_proj[i];
        foldM[i] = w->mlp_res_norm[i]  * w->mlp_res_proj[i];
    }

    memcpy(pref, h, (size_t)T * E * sizeof(float));
    int have_prefix = 1;                        /* mirrors "prefix_sum is not None" */

    /* aggregation before attention, only when snapshots already exist */
    if (*n_blocks > 0) {
        for (int t = 0; t < T; t++) {
            for (int b = 0; b < *n_blocks; b++)
                memcpy(src + (size_t)b * E,
                       block_residual + ((size_t)t * maxb + b) * E,
                       (size_t)E * sizeof(float));
            memcpy(src + (size_t)(*n_blocks) * E, pref + (size_t)t * E,
                   (size_t)E * sizeof(float));
            k3_attn_res(h + (size_t)t * E, src, foldA, *n_blocks + 1, E, c->rms_eps);
        }
    }

    /* block boundary: snapshot the running residual, then CLEAR it */
    if (layer_idx % c->attn_res_block == 0) {
        for (int t = 0; t < T; t++)
            memcpy(block_residual + ((size_t)t * maxb + *n_blocks) * E,
                   pref + (size_t)t * E, (size_t)E * sizeof(float));
        (*n_blocks)++;
        have_prefix = 0;
    }

    /* attention */
    for (int t = 0; t < T; t++)
        k3_rmsnorm(hin + (size_t)t * E, h + (size_t)t * E, w->in_norm, E, c->rms_eps);
    if (w->kda) k3_kda_layer(tmp, hin, w->kda, c, T, state, sub);
    else        k3_mla_cached(tmp, hin, w->mla, c, T, sub, kvc, ropec, cached, cap);

    if (have_prefix) for (size_t i = 0; i < (size_t)T * E; i++) pref[i] += tmp[i];
    else             { memcpy(pref, tmp, (size_t)T * E * sizeof(float)); have_prefix = 1; }

    /* aggregation before the MLP. NO emptiness guard in the reference. */
    for (int t = 0; t < T; t++) {
        for (int b = 0; b < *n_blocks; b++)
            memcpy(src + (size_t)b * E,
                   block_residual + ((size_t)t * maxb + b) * E,
                   (size_t)E * sizeof(float));
        memcpy(src + (size_t)(*n_blocks) * E, pref + (size_t)t * E,
               (size_t)E * sizeof(float));
        k3_attn_res(h + (size_t)t * E, src, foldM, *n_blocks + 1, E, c->rms_eps);
    }

    for (int t = 0; t < T; t++)
        k3_rmsnorm(hin + (size_t)t * E, h + (size_t)t * E, w->post_norm, E, c->rms_eps);

    if (w->moe) {
        int   idx[K3_MAX_TOPK]; float wt[K3_MAX_TOPK];
        k3_moe(tmp, hin, w->moe, c, T, idx, wt, sub);
    } else {
        for (int t = 0; t < T; t++) {
            k3_mmw(dgu, hin + (size_t)t * E, w->dense_gate, w->wdt, E, c->dense_inter);
            k3_mmw(dgu + c->dense_inter, hin + (size_t)t * E, w->dense_up, w->wdt,
                      E, c->dense_inter);
            k3_situ_glu(sub, dgu, c->dense_inter, c->situ_b1, c->situ_b2);
            k3_mmw(tmp + (size_t)t * E, sub, w->dense_down, w->wdt, c->dense_inter, E);
        }
    }

    for (size_t i = 0; i < (size_t)T * E; i++) pref[i] += tmp[i];
    memcpy(h, pref, (size_t)T * E * sizeof(float));
}

void k3_decoder_layer(float *h, float *block_residual, int *n_blocks,
                      const K3LayerW *w, const K3Cfg *c, int layer_idx,
                      int T, float *state, float *scratch)
{
    k3_decoder_layer_inc(h, block_residual, n_blocks, w, c, layer_idx, T, state,
                         scratch, NULL, NULL, 0, 0);
}

/* ---------------------------------------------------------------- MXFP4 ---- */
/* OCP MX E2M1: index by the 4-bit code; bit 3 is the sign. */
static const float K3_E2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* y[out] = W[out][in] . x[in], with W stored as bf16 and widened on read.
 *
 * WHY THIS EXISTS
 *   The checkpoint ships the dense trunk as bf16. Holding it as fp32 would double the
 *   resident set and double the weight traffic per token. These kernels are bandwidth
 *   bound, so halving the bytes read makes them faster, not slower, the same reason
 *   the MXFP4 path beats dequantise-then-multiply.
 *
 * WHY IT LOSES NOTHING
 *   bf16 is what the checkpoint already contains. Widening bf16 to fp32 is a pure left
 *   shift by 16 bits with no rounding, so multiplying from bf16 storage computes with
 *   exactly the values an fp32 copy would have supplied. The only difference from
 *   k3_matmul is WHERE the widening happens, not what is widened.
 *
 * The accumulator layout mirrors k3_matmul deliberately, four partial sums in double,
 * reduced in the same order, so the two kernels agree to the bit on identical input.
 *
 * THE AVX2 PATH IS BIT-IDENTICAL TO THE SCALAR PATH, not merely close. A __m256d holds
 * exactly four doubles, and loading four consecutive elements per iteration places
 * element i in lane i%4: the same partition as the scalar accumulators, with the same
 * sequential order within each lane. Reducing with (a0+a1)+(a2+a3) then reproduces the
 * scalar result exactly. Two details carry that guarantee:
 *
 *   - MUL THEN ADD, never _mm256_fmadd_pd. The build sets -ffp-contract=off, so the
 *     scalar code rounds the product and the sum separately while an FMA rounds once.
 *     Here the product happens to be exact (a bf16 widens exactly, and float x float
 *     needs 48 mantissa bits, which fits double's 53), so the two would agree anyway
 *     but that is a proof about the inputs. Mul-then-add is a proof about the code.
 *   - The scalar tail loop is reused verbatim for the in % 4 remainder.
 */
void k3_matmul_bf16(float *y, const float *x, const uint16_t *W, int in, int out)
{
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
    for (int o = 0; o < out; o++) {
        const uint16_t *row = W + (size_t)o * in;
        int i = 0;
        double acc;
#if defined(__AVX2__)
        {
            __m256d v = _mm256_setzero_pd();
            for (; i + 3 < in; i += 4) {
                /* bf16 -> f32 is a 16-bit left shift, so widen the four u16 to u32,
                 * shift, and reinterpret. No table, no rounding. */
                const __m128i h  = _mm_loadl_epi64((const __m128i *)(row + i));
                const __m128i b32 = _mm_slli_epi32(_mm_cvtepu16_epi32(h), 16);
                const __m256d wd = _mm256_cvtps_pd(_mm_castsi128_ps(b32));
                const __m256d xd = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
                v = _mm256_add_pd(v, _mm256_mul_pd(wd, xd));   /* NOT fmadd: see above */
            }
            double a[4];
            _mm256_storeu_pd(a, v);
            acc = (a[0] + a[1]) + (a[2] + a[3]);
        }
#else
        {
            double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
            for (; i + 3 < in; i += 4) {
                a0 += (double)k3_bf16f(row[i    ]) * (double)x[i    ];
                a1 += (double)k3_bf16f(row[i + 1]) * (double)x[i + 1];
                a2 += (double)k3_bf16f(row[i + 2]) * (double)x[i + 2];
                a3 += (double)k3_bf16f(row[i + 3]) * (double)x[i + 3];
            }
            acc = (a0 + a1) + (a2 + a3);
        }
#endif
        for (; i < in; i++) acc += (double)k3_bf16f(row[i]) * (double)x[i];
        y[o] = (float)acc;
    }
}

/* A whole BYTE to its two E2M1 values, so the inner loop does one 8-byte load instead
 * of masking, shifting and two separate lookups. 2 KB, built once, shared by all
 * threads after initialisation. */
static float K3_E2M1_PAIR[256][2];
static int   k3_pair_ready = 0;

static void k3_pair_init(void)
{
    for (int b = 0; b < 256; b++) {
        K3_E2M1_PAIR[b][0] = K3_E2M1[b & 0x0F];   /* low nibble  = EVEN element */
        K3_E2M1_PAIR[b][1] = K3_E2M1[b >> 4];     /* high nibble = ODD element  */
    }
    k3_pair_ready = 1;
}

/* E8M0 byte to its power of two. 255 is NaN by spec and maps to zero. Precomputed
 * because ldexpf in the group loop is a function call the compiler will not inline
 * into a vectorised body. */
static float K3_E8M0[256];
static int   k3_e8m0_ready = 0;

static void k3_e8m0_init(void)
{
    for (int b = 0; b < 256; b++) K3_E8M0[b] = (b == 255) ? 0.0f : ldexpf(1.0f, b - 127);
    k3_e8m0_ready = 1;
}

/* y[rows] = W[rows][in] . x[in], with W read straight out of packed MXFP4 and never
 * materialised as floats. This is not an optimisation; it is what makes streaming
 * experts possible at all.
 *
 * One routed expert is 33,030,144 parameters. Dequantised to fp32 that is 132 MB, so
 * the 1,472 experts a single token touches would be 194 GB of materialised weights. As
 * packed nibbles the same expert is 17.55 MB. A matrix-vector product is memory bound,
 * so reading 7.5x fewer bytes makes this kernel FASTER than dequantising first.
 *
 * The loop is structured around the 32-element group because the scale is constant
 * within one: it factors out of the inner sum and is applied once per group instead of
 * once per element. At group 32 each group is exactly 16 packed bytes.
 *
 * PRECONDITIONS, none of these are checked, and violating them corrupts memory:
 *   - group <= 64. The expanded group goes into a fixed wf[64] stack buffer.
 *   - `in` is even. The packed row stride is in/2 bytes, two elements per byte.
 *   - `packed` is rows x (in/2) bytes; `scales` is rows x ceil(in/group) bytes.
 *   - A scale byte of 255 is NaN by the OCP MX spec and zeroes its whole group.
 *
 * ACCURACY CONTRACT. This kernel is deliberately NOT bit-identical to
 * dequantise-then-k3_matmul, and no caller should assume it is. It sums each group of
 * 32 and applies that group's scale before accumulating; dequantise-then-matmul sums
 * every term of the row under one set of accumulators. The orders differ.
 *
 * The difference is bounded and tiny. Every individual product is EXACT in double, an
 * E2M1 value carries 3 mantissa bits and x carries 24, so the product needs 27 of the
 * 53 available, so only the additions round, and reassociating exact terms moves the
 * result by roughly 1 ULP of double, order 1e-16 relative. The required agreement is
 * 1e-6 against dequantise-then-matmul on real checkpoint weights, gated by
 * tests/unit/test_expert.c. The margin is nine orders of magnitude.
 */
void k3_matmul_mxfp4(float *y, const float *x, const unsigned char *packed,
                     const unsigned char *scales, int in, int rows, int group)
{
    const int pcols = in / 2;                     /* two elements per byte */
    const int ngrp  = (in + group - 1) / group;
    const int gbyte = group / 2;

    if (!k3_pair_ready)  k3_pair_init();
    if (!k3_e8m0_ready)  k3_e8m0_init();

#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows > 64)
#endif
    for (int r = 0; r < rows; r++) {
        const unsigned char *pr = packed + (size_t)r * pcols;
        const unsigned char *sr = scales + (size_t)r * ngrp;
        double acc = 0.0;

        for (int g = 0; g < ngrp; g++) {
            const unsigned char sb = sr[g];
            if (sb == 255) continue;              /* NaN scale: contribute nothing */
            const unsigned char *pb = pr + (size_t)g * gbyte;
            const float *xg = x + (size_t)g * group;

            int n = in - g * group;
            if (n > group) n = group;

            /* Expand the group to floats first, then take a plain dot product. The
             * split exists so the second loop can vectorise, which it cannot do while
             * a table lookup sits in the middle of the accumulation. */
            float wf[64];                         /* group is 32 for K3; 64 is headroom */
            const int half = n >> 1;
            for (int j = 0; j < half; j++) {
                const float *pv = K3_E2M1_PAIR[pb[j]];
                wf[2 * j]     = pv[0];
                wf[2 * j + 1] = pv[1];
            }
            if (n & 1) wf[n - 1] = K3_E2M1_PAIR[pb[half]][0];

            /* Four double lanes partitioned by i%4, reduced as (s0+s1)+(s2+s3), in BOTH
             * the scalar and the AVX2 path so the two agree bit for bit on every
             * machine. The split is written out rather than left to the compiler
             * because a sequential floating-point reduction may not be reassociated
             * without -ffast-math, which this build does not set: expressed as one
             * serial accumulator, the hottest loop in the engine compiles to scalar
             * adds no matter what the surrounding code looks like.
             *
             * The lane split changes the summation order. See the accuracy contract on
             * the function above for why that is bounded at ~1e-16 relative. */
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int i = 0;
#if defined(__AVX2__)
            {
                __m256d v = _mm256_setzero_pd();
                for (; i + 3 < n; i += 4) {
                    const __m256d wd = _mm256_cvtps_pd(_mm_loadu_ps(wf + i));
                    const __m256d xd = _mm256_cvtps_pd(_mm_loadu_ps(xg + i));
                    v = _mm256_add_pd(v, _mm256_mul_pd(wd, xd));  /* not fmadd */
                }
                double a[4];
                _mm256_storeu_pd(a, v);
                s0 = a[0]; s1 = a[1]; s2 = a[2]; s3 = a[3];
            }
#else
            for (; i + 3 < n; i += 4) {
                s0 += (double)wf[i    ] * (double)xg[i    ];
                s1 += (double)wf[i + 1] * (double)xg[i + 1];
                s2 += (double)wf[i + 2] * (double)xg[i + 2];
                s3 += (double)wf[i + 3] * (double)xg[i + 3];
            }
#endif
            double sub = (s0 + s1) + (s2 + s3);
            for (; i < n; i++) sub += (double)wf[i] * (double)xg[i];
            acc += sub * (double)K3_E8M0[sb];
        }
        y[r] = (float)acc;
    }
}

void k3_mxfp4_dequant(float *out, const unsigned char *packed,
                      const unsigned char *scales, int rows, int pcols, int group)
{
    const int width = pcols * 2;                  /* logical elements per row */
    const int ngrp  = (width + group - 1) / group;

    for (int r = 0; r < rows; r++) {
        const unsigned char *pr = packed + (size_t)r * pcols;
        const unsigned char *sr = scales + (size_t)r * ngrp;
        float *orow = out + (size_t)r * width;

        for (int g = 0; g < ngrp; g++) {
            /* E8M0: a bare biased exponent. 255 is NaN by spec; map it to zero so one
             * bad byte cannot poison the row. ldexpf is exact for powers of two. */
            const unsigned char sb = sr[g];
            const float mult = (sb == 255) ? 0.0f : ldexpf(1.0f, (int)sb - 127);

            const int lo = g * group;
            int hi = lo + group;
            if (hi > width) hi = width;

            for (int i = lo; i < hi; i++) {
                const unsigned char byte = pr[i >> 1];
                /* low nibble = EVEN element. Reversing this gives right values in
                 * wrong places, which every statistical check would pass. */
                const unsigned char nib = (i & 1) ? (byte >> 4) : (byte & 0x0F);
                orow[i] = K3_E2M1[nib] * mult;
            }
        }
    }
}
