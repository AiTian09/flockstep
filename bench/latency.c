/* Single-thread, wall-clock timing. Excludes data generation and reporting. */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "../examples/files.h"
#include <inttypes.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double microseconds(void) {
    static LARGE_INTEGER freq;
    LARGE_INTEGER count;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&count);
    return (double)count.QuadPart * 1000000.0 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double microseconds(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) exit(EXIT_FAILURE);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}
#endif

enum { LIMIT = 50, PEERS = 8, ACTIONS = 15 };
typedef struct {
    float self[24], peers[PEERS * 12], options[ACTIONS * 16];
    uint32_t ids[ACTIONS];
    uint8_t legal[ACTIONS];
} sample;

static uint32_t seed = 8143;
static uint32_t word(void) {
    seed = seed * UINT32_C(1664525) + UINT32_C(1013904223);
    return seed;
}

static float uniform(void) {
    return (float)(word() >> 8) / 16777216.0f;
}

static void prepare(em_context *ctx, em_observation *r, sample *s) {
    check(em_agent_add(ctx, &r->agent));
    for (int i = 0; i < 24; ++i) s->self[i] = uniform();
    for (int i = 0; i < PEERS * 12; ++i) s->peers[i] = uniform();
    for (int i = 0; i < ACTIONS; ++i) {
        s->ids[i] = (uint32_t)i + 1;
        s->legal[i] = 1;
        s->options[16*i] = 0;
        for (int k = 1; k < 16; ++k) s->options[16*i+k] = uniform();
    }
    r->self = s->self;
    r->self_size = 24;
    r->peers = (em_set){s->peers, s->ids, PEERS, 12, 12};
    r->options = (em_set){s->options, s->ids, ACTIONS, 16, 16};
    r->legal = s->legal;
}

static int compare_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double percentile(const double *sorted, int n, int p) {
    return sorted[((size_t)n * p + 99) / 100 - 1];
}

static void measure(const em_model *model, int count, int phases, int runs) {
    size_t bytes = em_context_bytes((uint32_t)count);
    void *arena = malloc(bytes);
    em_context *ctx;
    check(em_context_init(arena, bytes, model, (uint32_t)count, &ctx));
    em_observation rows[LIMIT];
    sample samples[LIMIT];
    em_result results[LIMIT];
    for (int i = 0; i < count; ++i) prepare(ctx, &rows[i], &samples[i]);
    double *time = malloc((size_t)runs * sizeof *time);
    if (!time) exit(EXIT_FAILURE);
    double total = 0;
    int warmup = runs < 1000 ? runs : 1000;
    uint64_t checksum = 0;
    for (int i = 0; i < runs + warmup; ++i) {
        int phase = i % phases;
        int begin = phase * count / phases, end = (phase + 1) * count / phases;
        uint64_t now = (uint64_t)i * (50000u / (unsigned)phases);
        for (int j = begin; j < end; ++j) samples[j].self[0] = uniform();
        double start = microseconds();
        em_status rc = em_step(ctx, now, &rows[begin], (uint32_t)(end - begin), results);
        double elapsed = microseconds() - start;
        check(rc);
        if (i >= warmup) {
            time[i-warmup] = elapsed;
            total += elapsed;
            for (int j = 0; j < end-begin; ++j) checksum += results[j].id;
        }
    }
    qsort(time, (size_t)runs, sizeof *time, compare_double);
    printf("%d,%d,%d,%zu,%.2f,%.2f,%.2f,%.2f,%.2f,%" PRIu64 "\n",
           count, phases, runs, em_model_bytes(model) + bytes, total / runs,
           percentile(time, runs, 50), percentile(time, runs, 95),
           percentile(time, runs, 99), time[runs-1], checksum);
    fflush(stdout);
    free(time);
    free(arena);
}

static void stress(const em_model *model) {
    size_t bytes = em_context_bytes(1);
    void *arena = malloc(bytes);
    em_context *ctx;
    check(em_context_init(arena, bytes, model, 1, &ctx));
    em_observation row;
    sample s;
    prepare(ctx, &row, &s);
    unsigned selected = 0, forced = 0;
    for (uint32_t i = 0; i < 100000; ++i) {
        int legal = 0;
        for (int j = 0; j < ACTIONS; ++j) {
            int k = (int)(word() % (uint32_t)(j + 1));
            uint32_t tmp = s.ids[k];
            s.ids[k] = s.ids[j];
            s.ids[j] = tmp;
            s.legal[j] = i % 23 != 0 && (word() >> 30) == 0;
            legal += s.legal[j];
        }
        em_result result;
        check(em_step(ctx, (uint64_t)i * 25000, &row, 1, &result));
        int valid = !result.id;
        for (int j = 0; j < ACTIONS; ++j)
            if (s.ids[j] == result.id && s.legal[j]) valid = 1;
        if (!valid) {
            fprintf(stderr, "Illegal action at iteration %u\n", i);
            exit(EXIT_FAILURE);
        }
        selected += result.id != 0;
        forced += legal == 0;
    }
    printf("100000 decisions, %u non-wait, %u forced waits, 0 illegal\n", selected, forced);
    if (!selected || !forced) exit(EXIT_FAILURE);
    free(arena);
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "usage: edge_bench warehouse.emrl [iterations|stress]\n");
        return 2;
    }
    em_model *model = load_file(argv[1], WAREHOUSE_SCHEMA);
    if (argc == 3 && strcmp(argv[2], "stress") == 0) {
        stress(model);
    } else {
        long samples = argc == 3 ? strtol(argv[2], NULL, 10) : 10000;
        if (samples < 1 || samples > 1000000) return 2;
        const int sizes[] = {1, 2, 4, 20, 50};
        puts("agents,phases,batches,bytes,mean_us,p50_us,p95_us,p99_us,max_us,checksum");
        for (int i = 0; i < 5; ++i) measure(model, sizes[i], 1, (int)samples);
        measure(model, 20, 4, (int)samples);
        measure(model, 50, 4, (int)samples);
    }
    em_model_free(model);
    return 0;
}
