/* A fixed observation snapshot isolates scheduling from world dynamics.
   The full closed-loop environments live in examples/worlds.py. */
#include "files.h"
#include <math.h>
#include <string.h>

static void warehouse(float *own, float options[][16], int agent) {
    static const float positions[] = {0.1f, 0.5f, 0.9f};
    static const float jobs[] = {0.2f, 0.45f, 0.83f};
    float x = positions[agent];
    own[0] = own[20] = x;
    own[1] = own[21] = 0.5f;
    own[10] = 1.0f;
    own[11] = 3.0f / 8.0f;
    own[12] = 0.5f;
    own[14] = 1.0f;
    own[16] = 0.5f;
    own[19] = 0.75f;
    own[22] = 0.5f - x;
    for (int j = 0; j < 3; ++j) {
        float *v = options[j];
        v[1] = jobs[j] - x;
        v[3] = fabsf(v[1]) / sqrtf(2.0f);
        v[4] = 0.5f;
        v[6] = v[7] = 1.0f;
        v[8] = 1.0f - v[3]; /* no visible idle peer */
        v[10] = ceilf(14.0f * v[3]) / 16.0f;
        v[11] = 1.0f - v[10] * (16.0f / 24.0f);
        v[12] = fabsf(v[1]);
        v[14] = fabsf(jobs[j] - 0.5f);
        v[15] = (j < 2 ? 2.0f : 1.0f) / 8.0f;
        own[13] += v[3] / 3;
        own[14] = fminf(own[14], v[3]);
    }
}

static void patrol(float *own, float options[][16], int agent) {
    own[0] = own[1] = 0.5f;
    own[4] = own[5] = 1.0f;
    own[7] = 0.75f;
    for (int i = 8; i <= 11; ++i) own[i] = 0.5f;
    for (int j = 0; j < 3; ++j) {
        float *v = options[j];
        v[1] = (float)(j - 1);
        v[2] = j == 1 ? 1.0f : 0.0f;
        v[3] = j == agent ? 1.0f : 0.0f;
        v[4] = 0.5f;
        v[5] = 0.2f;
        v[6] = 1.0f;
    }
}

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "warehouse") && strcmp(argv[1], "patrol"))) {
        fprintf(stderr, "usage: edge_demo warehouse|patrol path/to/model.emrl\n");
        return 2;
    }
    int is_patrol = strcmp(argv[1], "patrol") == 0;
    em_model *model = load_file(argv[2], is_patrol ? PATROL_SCHEMA : WAREHOUSE_SCHEMA);
    size_t bytes = em_context_bytes(3);
    void *arena = malloc(bytes);
    em_context *ctx;
    check(em_context_init(arena, bytes, model, 3, &ctx));

    em_agent agents[3];
    float own[3][24] = {0}, options[3][3][16] = {0};
    const uint32_t ids[3] = {1, 2, 3};
    for (int i = 0; i < 3; ++i) {
        check(em_agent_add(ctx, &agents[i]));
        if (is_patrol) patrol(own[i], options[i], i);
        else warehouse(own[i], options[i], i);
    }
    printf("%s | model %zu bytes | 3-agent arena %zu bytes\n", argv[1],
           em_model_bytes(model), bytes);
    for (unsigned tick = 0; tick <= 4; ++tick) {
        em_observation rows[3] = {0};
        em_result results[3];
        uint32_t n = 0;
        for (unsigned i = 0; i < 3; ++i) {
            if (tick % (1u << i)) continue;
            em_observation *r = &rows[n++];
            r->agent = agents[i];
            r->self = own[i];
            r->self_size = is_patrol ? 18u : 24u;
            r->options = (em_set){options[i][0], ids, 3, is_patrol ? 10u : 16u, 16};
        }
        check(em_step(ctx, tick * 25000u, rows, n, results));
        printf("%3u ms", tick * 25);
        for (uint32_t j = 0; j < n; ++j)
            printf("  %c -> %u", (int)('A' + rows[j].agent.slot), results[j].id);
        putchar('\n');
    }
    free(arena);
    em_model_free(model);
    return 0;
}
