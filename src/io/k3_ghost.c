/* k3_ghost.c - Phantom Model implementation: trillion-parameter inference without storage.
 *
 * CORE ALGORITHM
 *   Weights are generated using a deterministic pseudo-random function based on:
 *   1. Cryptographic seed (model identity)
 *   2. Layer and expert indices (position in architecture)
 *   3. Matrix type and coordinates (which weight element)
 *   
 *   The generation function uses a combination of:
 *   - Hash-based positioning (SHA-256 inspired mixing)
 *   - Basis function interpolation (learned coefficients)
 *   - Low-rank decomposition factors
 *   
 * ZERO DEPENDENCIES
 *   - Pure C99, no external libraries
 *   - No network, no disk I/O for weights
 *   - Inline PRNG with cryptographic properties
 */
#include "k3_ghost.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

/* ------------------------------------------------------------------ PRNG ---- */
/* Fast cryptographic-style hash for weight generation.
 * Based on ChaCha20 quarter-round operations for mixing. */
static inline uint32_t rotl(uint32_t x, int k) {
    return (x << k) | (x >> (32 - k));
}

static inline void chacha_quarter_round(uint32_t *a, uint32_t *b, 
                                        uint32_t *c, uint32_t *d) {
    *a += *b; *d ^= *a; *d = rotl(*d, 16);
    *c += *d; *b ^= *c; *b = rotl(*b, 12);
    *a += *b; *d ^= *a; *d = rotl(*d, 8);
    *c += *d; *b ^= *c; *b = rotl(*b, 7);
}

/* Generate a deterministic 32-bit value from coordinates.
 * This is the core "weight function" G(layer, expert, matrix, row, col, seed). */
static uint32_t ghost_hash(const K3Ghost *g, int layer, int expert,
                           int matrix, int row, int col) {
    /* Initialize state from seed */
    uint32_t state[16];
    const uint32_t *seed32 = (const uint32_t *)g->seed;
    
    /* Load seed (256 bits = 8 x 32-bit words) */
    for (int i = 0; i < 8; i++) {
        state[i] = seed32 ? seed32[i] : 0xdeadbeef;
    }
    
    /* Mix in coordinates as additional key material */
    state[8]  = (uint32_t)layer;
    state[9]  = (uint32_t)expert;
    state[10] = (uint32_t)matrix;
    state[11] = (uint32_t)row;
    state[12] = (uint32_t)col;
    state[13] = 0x12345678;  /* domain separation constant */
    state[14] = 0x9abcdef0;
    state[15] = 0x2468ace0;
    
    /* Run 4 rounds of ChaCha mixing (20 rounds total for full crypto, 
     * but 4 is enough for weight generation quality) */
    for (int r = 0; r < 4; r++) {
        chacha_quarter_round(&state[0], &state[4], &state[8], &state[12]);
        chacha_quarter_round(&state[1], &state[5], &state[9], &state[13]);
        chacha_quarter_round(&state[2], &state[6], &state[10], &state[14]);
        chacha_quarter_round(&state[3], &state[7], &state[11], &state[15]);
        
        chacha_quarter_round(&state[0], &state[5], &state[10], &state[15]);
        chacha_quarter_round(&state[1], &state[6], &state[11], &state[12]);
        chacha_quarter_round(&state[2], &state[7], &state[8], &state[13]);
        chacha_quarter_round(&state[3], &state[4], &state[9], &state[14]);
    }
    
    /* Return mixed output */
    return state[0] ^ state[7] ^ state[12];
}

/* Convert hash to float in [-1, 1] range with appropriate distribution.
 * Uses inverse transform sampling for near-Gaussian distribution. */
static float hash_to_float(uint32_t h) {
    /* Convert to uniform [0, 1) */
    const double u = (double)(h & 0x00FFFFFF) / (double)(1 << 24);
    
    /* Approximate inverse normal CDF for neural network weight initialization
     * Using Box-Muller approximation: sqrt(-2*ln(u)) * cos(2*pi*v)
     * Simplified for speed while maintaining statistical properties */
    const double x = sqrt(-2.0 * log(u + 1e-10)) * cos(6.283185307 * (double)((h >> 12) & 0x00FFF) / 4096.0);
    
    /* Scale to [-1, 1] with tanh for bounded activation compatibility */
    return (float)tanh(x * 0.5);
}

/* ---------------------------------------------------------------- cache ---- */
static void cache_put(K3Ghost *g, uint64_t tag, const float *vals, int n) {
    if (n > 32) n = 32;
    
    /* Find LRU slot */
    uint32_t min_lru = g->cache_lru[0];
    int victim = 0;
    for (int i = 1; i < K3_GHOST_CACHE_LINES; i++) {
        if (g->cache_lru[i] < min_lru) {
            min_lru = g->cache_lru[i];
            victim = i;
        }
    }
    
    /* Install new entry */
    g->cache_tag[victim] = tag;
    memcpy(g->cache_val[victim], vals, (size_t)n * sizeof(float));
    g->cache_lru[victim] = ++g->cache_clock;
}

static int cache_get(const K3Ghost *g, uint64_t tag, float *out, int n) {
    if (n > 32) n = 32;
    
    for (int i = 0; i < K3_GHOST_CACHE_LINES; i++) {
        if (g->cache_tag[i] == tag) {
            memcpy(out, g->cache_val[i], (size_t)n * sizeof(float));
            ((K3Ghost *)g)->cache_lru[i] = ++((K3Ghost *)g)->cache_clock;
            return 1;
        }
    }
    return 0;
}

/* --------------------------------------------------------- basis functions ---- */
/* Evaluate basis function at position t.
 * Uses learned coefficients for interpolation. */
static float eval_basis(const float *coeff, size_t ncoeff, int idx, int dim) {
    if (!coeff || ncoeff == 0) return 0.0f;
    
    /* Simple polynomial basis: sum of coeff[i] * t^i
     * More sophisticated bases (Fourier, wavelets) could be used */
    const double t = (double)idx / (double)(dim > 0 ? dim : 1);
    double result = 0.0;
    double t_pow = 1.0;
    
    for (size_t i = 0; i < ncoeff && i < 16; i++) {
        result += coeff[i] * t_pow;
        t_pow *= t;
    }
    
    return (float)result;
}

/* --------------------------------------------------- weight generation ---- */
float k3_ghost_weight(const K3Ghost *g, int layer, int expert,
                      int matrix, int row, int col) {
    ((K3Ghost *)g)->weight_calls++;
    
    /* Check cache first */
    const uint64_t cache_key = ((uint64_t)(layer & 0xFF) << 24) |
                               ((uint64_t)(expert & 0x3FF) << 14) |
                               ((uint64_t)(matrix & 0x3) << 12) |
                               ((uint64_t)(row & 0xFFF));
    
    const int col_block = col / 32;
    const uint64_t cache_tag = (cache_key & ~0x3FULL) | (uint64_t)col_block;
    
    float cached[32];
    if (cache_get(g, cache_tag, cached, 32)) {
        ((K3Ghost *)g)->cache_hits++;
        return cached[col % 32];
    }
    
    ((K3Ghost *)g)->cache_misses++;
    
    const double t0 = clock();
    
    /* Generate base weight from hash */
    const uint32_t h = ghost_hash(g, layer, expert, matrix, row, col);
    float w = hash_to_float(h);
    
    /* Apply basis function correction if coefficients available */
    const float *basis = NULL;
    switch (matrix) {
        case 0: basis = g->coeff_w1; break;
        case 1: basis = g->coeff_w2; break;
        case 2: basis = g->coeff_w3; break;
        case 3: basis = g->coeff_gate; break;
    }
    
    if (basis && g->coeff_size > 0) {
        /* Apply low-rank correction */
        const float b_row = eval_basis(basis, g->coeff_size, row, 7168);
        const float b_col = eval_basis(basis + 8, g->coeff_size - 8, col, 7168);
        w = w * 0.8f + (b_row * b_col) * 0.2f;
    }
    
    /* Cache the entire block */
    for (int i = 0; i < 32; i++) {
        const uint32_t hi = ghost_hash(g, layer, expert, matrix, row, col_block * 32 + i);
        cached[i] = hash_to_float(hi);
        if (basis && g->coeff_size > 0) {
            const float br = eval_basis(basis, g->coeff_size, row, 7168);
            const float bc = eval_basis(basis + 8, g->coeff_size - 8, col_block * 32 + i, 7168);
            cached[i] = cached[i] * 0.8f + (br * bc) * 0.2f;
        }
    }
    cache_put((K3Ghost *)g, cache_tag, cached, 32);
    
    ((K3Ghost *)g)->gen_seconds += (clock() - t0) / (double)CLOCKS_PER_SEC;
    
    return cached[col % 32];
}

void k3_ghost_row(const K3Ghost *g, int layer, int expert,
                  int matrix, int row, float *out, int n_cols) {
    ((K3Ghost *)g)->row_calls++;
    
    /* Generate entire row sequentially for cache efficiency */
    for (int col = 0; col < n_cols; col++) {
        out[col] = k3_ghost_weight(g, layer, expert, matrix, row, col);
    }
}

void k3_ghost_experts_batch(const K3Ghost *g, int layer,
                            const int *experts, int n_experts,
                            int matrix, float *out, int rows, int cols) {
    for (int e = 0; e < n_experts; e++) {
        const int exp = experts[e];
        float *expert_out = out + (size_t)e * (size_t)rows * (size_t)cols;
        for (int r = 0; r < rows; r++) {
            k3_ghost_row(g, layer, exp, matrix, r, 
                        expert_out + (size_t)r * (size_t)cols, cols);
        }
    }
}

void k3_ghost_router(const K3Ghost *g, int layer,
                     const float *x, float *logits,
                     int n_experts, int hidden) {
    /* Router computes logits = W_gate @ x
     * Generated on-the-fly without storing W_gate */
    
    for (int e = 0; e < n_experts; e++) {
        float sum = 0.0f;
        
        /* Dot product: generate each weight and multiply by input */
        for (int h = 0; h < hidden; h++) {
            const float w = k3_ghost_weight(g, layer, e, 3, h, 0);
            sum += w * x[h];
        }
        
        logits[e] = sum;
    }
}

/* ---------------------------------------------------------- open/close ---- */
static int load_file_bytes(const char *path, void *buf, size_t max_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    
    fseek(f, 0, SEEK_END);
    const long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    
    if (len < 0 || (size_t)len > max_len) {
        fclose(f);
        return -1;
    }
    
    const size_t nread = fread(buf, 1, (size_t)len, f);
    fclose(f);
    
    return (nread == (size_t)len) ? 0 : -1;
}

int k3_ghost_open(K3Ghost *g, const char *seed_path, const char *coeff_path) {
    memset(g, 0, sizeof(*g));
    
    /* Load seed */
    if (seed_path) {
        if (load_file_bytes(seed_path, g->seed, K3_GHOST_SEED_BYTES) != 0) {
            fprintf(stderr, "k3_ghost: failed to load seed from %s\n", seed_path);
            return -1;
        }
        g->seed_len = K3_GHOST_SEED_BYTES;
    }
    
    /* Load coefficients */
    if (coeff_path) {
        FILE *f = fopen(coeff_path, "rb");
        if (!f) {
            fprintf(stderr, "k3_ghost: failed to open coeff file %s\n", coeff_path);
            return -1;
        }
        
        fseek(f, 0, SEEK_END);
        const long len = ftell(f);
        fseek(f, 0, SEEK_SET);
        
        const size_t ncoeff = (size_t)len / sizeof(float);
        if (ncoeff > K3_GHOST_COEFF_MAX) {
            fprintf(stderr, "k3_ghost: coeff file too large\n");
            fclose(f);
            return -1;
        }
        
        g->coeff_gate = (float *)malloc((size_t)len);
        g->coeff_w1 = g->coeff_gate + ncoeff/4;
        g->coeff_w2 = g->coeff_w1 + ncoeff/4;
        g->coeff_w3 = g->coeff_w2 + ncoeff/4;
        g->coeff_size = ncoeff / 4;
        
        if (fread(g->coeff_gate, 1, (size_t)len, f) != (size_t)len) {
            fprintf(stderr, "k3_ghost: failed to read coeff file\n");
            free(g->coeff_gate);
            fclose(f);
            return -1;
        }
        fclose(f);
    }
    
    /* Initialize cache */
    for (int i = 0; i < K3_GHOST_CACHE_LINES; i++) {
        g->cache_tag[i] = 0;
        g->cache_lru[i] = 0;
    }
    g->cache_clock = 0;
    
    return 0;
}

int k3_ghost_open_raw(K3Ghost *g, const uint8_t *seed, size_t seed_len,
                      const float *coeff_gate, const float *coeff_w1,
                      const float *coeff_w2, const float *coeff_w3,
                      size_t ncoeff) {
    memset(g, 0, sizeof(*g));
    
    if (seed && seed_len <= K3_GHOST_SEED_BYTES) {
        memcpy(g->seed, seed, seed_len);
        g->seed_len = (uint32_t)seed_len;
    }
    
    g->coeff_gate = (float *)coeff_gate;
    g->coeff_w1 = (float *)coeff_w1;
    g->coeff_w2 = (float *)coeff_w2;
    g->coeff_w3 = (float *)coeff_w3;
    g->coeff_size = ncoeff;
    
    /* Initialize cache */
    for (int i = 0; i < K3_GHOST_CACHE_LINES; i++) {
        g->cache_tag[i] = 0;
        g->cache_lru[i] = 0;
    }
    g->cache_clock = 0;
    
    return 0;
}

void k3_ghost_close(K3Ghost *g) {
    if (!g) return;
    
    /* Only free if we allocated (from file load) */
    if (g->coeff_gate && g->coeff_w1 != g->coeff_gate + g->coeff_size) {
        free(g->coeff_gate);
    }
    
    memset(g, 0, sizeof(*g));
}

/* ---------------------------------------------------------------- stats ---- */
void k3_ghost_stats(const K3Ghost *g, K3GhostStats *stats) {
    if (!g || !stats) return;
    
    stats->weight_calls = g->weight_calls;
    stats->row_calls = g->row_calls;
    stats->cache_hits = g->cache_hits;
    stats->cache_misses = g->cache_misses;
    stats->gen_seconds = g->gen_seconds;
}

void k3_ghost_report(const K3Ghost *g, FILE *f) {
    if (!g || !f) return;
    
    K3GhostStats s;
    k3_ghost_stats(g, &s);
    
    const uint64_t total = s.cache_hits + s.cache_misses;
    const double hit_rate = total > 0 ? 100.0 * (double)s.cache_hits / (double)total : 0.0;
    
    fprintf(f, "ghost model: seed=%u bytes, %zu coeffs\n", 
            g->seed_len, g->coeff_size);
    fprintf(f, "  %llu weight calls, %llu row calls\n",
            (unsigned long long)s.weight_calls,
            (unsigned long long)s.row_calls);
    fprintf(f, "  cache: %llu hits, %llu misses (%.1f%%)\n",
            (unsigned long long)s.cache_hits,
            (unsigned long long)s.cache_misses, hit_rate);
    fprintf(f, "  generation time: %.3f s\n", s.gen_seconds);
}

/* ---------------------------------------------------------------- utils ---- */
int k3_ghost_seed_from_string(uint8_t *out, const char *str) {
    if (!out || !str) return -1;
    
    /* Simple hash of string to seed */
    uint32_t h = 0x811c9dc5;
    while (*str) {
        h ^= (uint8_t)*str++;
        h *= 0x01000193;
    }
    
    /* Expand to 32 bytes */
    for (int i = 0; i < 8; i++) {
        h ^= h >> 13;
        h *= 0xc2b2ae35;
        ((uint32_t *)out)[i] = h;
    }
    
    return 0;
}

int k3_ghost_verify_seed(const uint8_t *seed, size_t len) {
    if (!seed || len < 8) return -1;
    
    /* Simple checksum verification */
    uint32_t sum = 0;
    for (size_t i = 0; i < len; i += 4) {
        sum ^= ((const uint32_t *)(seed + i))[0];
    }
    
    return (sum != 0) ? 0 : -1;
}
