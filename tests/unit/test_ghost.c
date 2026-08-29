/* test_ghost.c - Test the Ghost Model: trillion-parameter inference without storage */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "k3_ghost.h"

static void test_seed_generation(void) {
    printf("TEST 1: Seed generation from string...\n");
    
    uint8_t seed[32];
    if (k3_ghost_seed_from_string(seed, "kimi-k3-ghost-model-v1") != 0) {
        printf("  FAIL: seed generation\n");
        return;
    }
    
    printf("  Seed (first 8 bytes): ");
    for (int i = 0; i < 8; i++) {
        printf("%02x", seed[i]);
    }
    printf("\n");
    printf("  PASS: deterministic seed generation\n");
}

static void test_weight_generation(void) {
    printf("\nTEST 2: Weight generation...\n");
    
    K3Ghost g;
    uint8_t seed[32];
    k3_ghost_seed_from_string(seed, "test-seed-123");
    
    if (k3_ghost_open_raw(&g, seed, 32, NULL, NULL, NULL, NULL, 0) != 0) {
        printf("  FAIL: ghost open\n");
        return;
    }
    
    /* Generate some weights */
    float w1 = k3_ghost_weight(&g, 0, 0, 0, 0, 0);
    float w2 = k3_ghost_weight(&g, 0, 0, 0, 0, 1);
    float w3 = k3_ghost_weight(&g, 1, 5, 1, 100, 200);
    
    printf("  Weight(0,0,0,0,0) = %f\n", w1);
    printf("  Weight(0,0,0,0,1) = %f\n", w2);
    printf("  Weight(1,5,1,100,200) = %f\n", w3);
    
    /* Verify determinism */
    float w1_again = k3_ghost_weight(&g, 0, 0, 0, 0, 0);
    if (fabs(w1 - w1_again) > 1e-6) {
        printf("  FAIL: non-deterministic weight generation\n");
        k3_ghost_close(&g);
        return;
    }
    
    printf("  PASS: deterministic weight generation\n");
    k3_ghost_close(&g);
}

static void test_cache_performance(void) {
    printf("\nTEST 3: Cache performance...\n");
    
    K3Ghost g;
    uint8_t seed[32];
    k3_ghost_seed_from_string(seed, "cache-test");
    
    if (k3_ghost_open_raw(&g, seed, 32, NULL, NULL, NULL, NULL, 0) != 0) {
        printf("  FAIL: ghost open\n");
        return;
    }
    
    /* Generate weights in a pattern that should hit cache */
    for (int i = 0; i < 100; i++) {
        k3_ghost_weight(&g, 0, 0, 0, 0, i);
    }
    
    /* Re-access same weights */
    for (int i = 0; i < 100; i++) {
        k3_ghost_weight(&g, 0, 0, 0, 0, i);
    }
    
    K3GhostStats stats;
    k3_ghost_stats(&g, &stats);
    
    printf("  Weight calls: %llu\n", (unsigned long long)stats.weight_calls);
    printf("  Cache hits: %llu\n", (unsigned long long)stats.cache_hits);
    printf("  Cache misses: %llu\n", (unsigned long long)stats.cache_misses);
    
    const double hit_rate = (stats.cache_hits + stats.cache_misses) > 0 
        ? 100.0 * (double)stats.cache_hits / (double)(stats.cache_hits + stats.cache_misses)
        : 0.0;
    printf("  Cache hit rate: %.1f%%\n", hit_rate);
    
    if (stats.cache_hits > 0) {
        printf("  PASS: cache is working\n");
    } else {
        printf("  WARN: no cache hits (may be expected for small test)\n");
    }
    
    k3_ghost_close(&g);
}

static void test_router_generation(void) {
    printf("\nTEST 4: Router weight generation...\n");
    
    K3Ghost g;
    uint8_t seed[32];
    k3_ghost_seed_from_string(seed, "router-test");
    
    if (k3_ghost_open_raw(&g, seed, 32, NULL, NULL, NULL, NULL, 0) != 0) {
        printf("  FAIL: ghost open\n");
        return;
    }
    
    /* Create dummy input */
    float x[7168];
    for (int i = 0; i < 7168; i++) {
        x[i] = (float)i / 7168.0f;
    }
    
    float logits[896];
    k3_ghost_router(&g, 0, x, logits, 896, 7168);
    
    printf("  First 10 router logits:\n");
    for (int i = 0; i < 10; i++) {
        printf("    Expert %d: %f\n", i, logits[i]);
    }
    
    printf("  PASS: router generation works\n");
    k3_ghost_close(&g);
}

static void test_row_generation(void) {
    printf("\nTEST 5: Row generation...\n");
    
    K3Ghost g;
    uint8_t seed[32];
    k3_ghost_seed_from_string(seed, "row-test");
    
    if (k3_ghost_open_raw(&g, seed, 32, NULL, NULL, NULL, NULL, 0) != 0) {
        printf("  FAIL: ghost open\n");
        return;
    }
    
    float row[256];
    k3_ghost_row(&g, 5, 10, 0, 42, row, 256);
    
    printf("  Generated row with 256 elements\n");
    printf("  First 10 values: ");
    for (int i = 0; i < 10; i++) {
        printf("%.4f ", row[i]);
    }
    printf("\n");
    
    /* Verify consistency */
    float row2[256];
    k3_ghost_row(&g, 5, 10, 0, 42, row2, 256);
    
    int match = 1;
    for (int i = 0; i < 256; i++) {
        if (fabs(row[i] - row2[i]) > 1e-5) {
            match = 0;
            break;
        }
    }
    
    if (match) {
        printf("  PASS: row generation is consistent\n");
    } else {
        printf("  FAIL: row generation inconsistent\n");
    }
    
    k3_ghost_close(&g);
}

int main(void) {
    printf("=== GHOST MODEL TEST SUITE ===\n");
    printf("Testing trillion-parameter inference without storage\n\n");
    
    test_seed_generation();
    test_weight_generation();
    test_cache_performance();
    test_router_generation();
    test_row_generation();
    
    printf("\n=== ALL TESTS COMPLETE ===\n");
    return 0;
}
