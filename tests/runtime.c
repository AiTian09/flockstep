/* Keep checks active in Release builds. */
#include "../examples/files.h"
#include <float.h>
#include <math.h>
#include <string.h>

#define REQUIRE(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "line %d: %s\n", __LINE__, #condition); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

static int same_state(const em_state *a, const em_state *b) {
    return a->last_us == b->last_us && a->initialized == b->initialized &&
           !memcmp(a->hidden, b->hidden, sizeof a->hidden);
}

static void file_tests(const char *path) {
    FILE *f = fopen(path, "rb");
    REQUIRE(f && fseek(f, 0, SEEK_END) == 0);
    long size = ftell(f);
    REQUIRE(size > 64 && size <= EM_MAX_FILE);
    size_t n = (size_t)size;
    unsigned char *buf = malloc(n + 1);
    rewind(f);
    REQUIRE(buf && fread(buf, 1, n, f) == n);
    fclose(f);
    em_model *m = NULL;
    REQUIRE(em_model_load(buf, n, PATROL_SCHEMA, &m) == EM_SCHEMA && !m);
    REQUIRE(em_model_load(buf, 63, WAREHOUSE_SCHEMA, &m) == EM_FORMAT);
    REQUIRE(em_model_load(buf, n - 1, WAREHOUSE_SCHEMA, &m) == EM_FORMAT);
    REQUIRE(em_model_load(buf, n + 1, WAREHOUSE_SCHEMA, &m) == EM_FORMAT);
    unsigned char first = buf[0];
    buf[0] = 0;
    REQUIRE(em_model_load(buf, n, WAREHOUSE_SCHEMA, &m) == EM_FORMAT);
    buf[0] = first;
    buf[n-1] ^= 1;
    REQUIRE(em_model_load(buf, n, WAREHOUSE_SCHEMA, &m) == EM_FORMAT && !m);
    free(buf);
}

static void state_tests(const em_model *m) {
    size_t size = em_context_bytes(3);
    void *arena = malloc(size), *other = malloc(size);
    em_context *ctx, *ctx2;
    REQUIRE(em_context_bytes(0) == 0 && em_context_bytes(UINT32_MAX) == 0);
    REQUIRE(em_context_init(arena, size-1, m, 3, &ctx) == EM_MEMORY);
    check(em_context_init(arena, size, m, 3, &ctx));
    check(em_context_init(other, size, m, 3, &ctx2));
    em_agent a[3], extra;
    for (int i = 0; i < 3; ++i) check(em_agent_add(ctx, &a[i]));
    check(em_agent_add(ctx2, &extra));
    REQUIRE(em_agent_reset(ctx, extra) == EM_HANDLE);
    REQUIRE(em_agent_add(ctx, &extra) == EM_CAPACITY);
    REQUIRE(em_model_bytes(m) + em_context_bytes(50) <= 2u * 1024 * 1024);

    float x[24] = {0};
    em_observation row[3] = {0};
    em_result result[3] = {0};
    for (int i = 0; i < 3; ++i) {
        row[i].agent = a[i];
        row[i].self = x;
        row[i].self_size = 24;
    }
    check(em_step(ctx, 0, row, 3, result));
    REQUIRE(result[0].flags == EM_FIRST && result[0].id == 0);
    em_state initial, later, unchanged;
    check(em_agent_read(ctx, a[0], &initial));
    check(em_step(ctx, 25000, row, 1, result));
    REQUIRE(result[0].flags == 0);
    check(em_agent_read(ctx, a[1], &unchanged));
    REQUIRE(same_state(&initial, &unchanged));
    REQUIRE(em_step(ctx, 24000, row + 1, 1, result) == EM_TIME);
    REQUIRE(em_step(ctx, 25000, row, 1, result) == EM_TIME);

    /* Reject a bad final row without modifying earlier outputs or memory. */
    result[0].id = 42;
    row[2].self_size = 25;
    REQUIRE(em_step(ctx, 50000, row, 3, result) == EM_INVALID);
    row[2].self_size = 24;
    row[2].agent = a[0];
    REQUIRE(em_step(ctx, 50000, row, 3, result) == EM_DUPLICATE);
    row[2].agent = a[2];
    REQUIRE(result[0].id == 42);
    check(em_agent_read(ctx, a[0], &later));
    REQUIRE(later.last_us == 25000);
    check(em_step(ctx, 50000, row, 3, result));
    check(em_agent_read(ctx, a[1], &later));
    check(em_agent_read(ctx, a[2], &unchanged));
    REQUIRE(same_state(&later, &unchanged));

    check(em_step(ctx, 450000, row, 1, result));
    REQUIRE(!result[0].flags);
    check(em_step(ctx, 450001, row + 1, 1, result));
    REQUIRE(result[0].flags == EM_GAP);
    check(em_agent_read(ctx, a[1], &later));
    REQUIRE(!memcmp(later.hidden, initial.hidden, sizeof initial.hidden));
    check(em_agent_remove(ctx, a[1]));
    REQUIRE(em_agent_read(ctx, a[1], &later) == EM_HANDLE);
    check(em_agent_add(ctx, &extra));
    REQUIRE(extra.slot == a[1].slot && extra.generation != a[1].generation);
    REQUIRE(em_step(ctx, 500000, row, 3, result) == EM_HANDLE);
    check(em_agent_read(ctx, extra, &later));
    REQUIRE(!later.initialized);
    em_context_reset(ctx);
    check(em_step(ctx, 0, row, 1, result));
    REQUIRE(result[0].flags == EM_FIRST);
    free(arena);
    free(other);
}

static void set_tests(const em_model *m) {
    size_t bytes = em_context_bytes(2);
    void *arena = malloc(bytes);
    em_context *ctx;
    check(em_context_init(arena, bytes, m, 2, &ctx));
    float own[24] = {0};
    float options[3][16] = {{0, .25f}, {0, .75f}, {0, -.25f}};
    float reversed[3][16];
    for (int i = 0; i < 3; ++i) memcpy(reversed[i], options[2-i], sizeof options[i]);
    uint32_t ids[] = {13, 11, 19}, rev[] = {19, 11, 13};
    uint8_t legal[] = {1, 0, 1};
    em_observation rows[2] = {0};
    for (int i = 0; i < 2; ++i) {
        check(em_agent_add(ctx, &rows[i].agent));
        rows[i].self = own;
        rows[i].self_size = 24;
        rows[i].options = (em_set){i ? reversed[0] : options[0], i ? rev : ids, 3, 16, 16};
        rows[i].peers = (em_set){i ? reversed[0] : options[0], i ? rev : ids, 3, 12, 16};
        rows[i].legal = legal;
    }
    em_result r[2];
    check(em_step(ctx, 0, rows, 2, r));
    REQUIRE(r[0].id == r[1].id && r[0].id != 11);
    REQUIRE(r[0].scores[1] == r[1].scores[3]);
    REQUIRE(r[0].scores[2] == -FLT_MAX);
    em_state a, b;
    check(em_agent_read(ctx, rows[0].agent, &a));
    check(em_agent_read(ctx, rows[1].agent, &b));
    REQUIRE(!memcmp(a.hidden, b.hidden, sizeof a.hidden));

    ids[1] = 13;
    REQUIRE(em_step(ctx, 1, rows, 1, r) == EM_DUPLICATE);
    ids[1] = 11;
    rows[0].options.count = 16;
    REQUIRE(em_step(ctx, 1, rows, 1, r) == EM_CAPACITY);
    rows[0].options.count = 3;
    legal[0] = 2;
    REQUIRE(em_step(ctx, 1, rows, 1, r) == EM_INVALID);
    legal[0] = 1;
    own[0] = NAN;
    REQUIRE(em_step(ctx, 1, rows, 1, r) == EM_NUMERIC);
    own[0] = 0;
    rows[0].peers.count = 0;
    legal[0] = legal[2] = 0;
    check(em_step(ctx, 1, rows, 1, r));
    REQUIRE(r[0].id == 0);
    free(arena);
}

static void resolution_tests(void) {
    const uint32_t ids[] = {7, 4, 2};
    const float scores[] = {0, 9, 8, 1};
    em_intent rows[3] = {
        {9, 3, ids, NULL, scores, NULL},
        {2, 3, ids, NULL, scores, NULL},
        {4, 3, ids, NULL, scores, NULL}
    };
    uint32_t out[3];
    em_resolution stats;
    check(em_resolve(rows, 3, 1, out, &stats));
    REQUIRE(out[0] == 0 && out[1] == 7 && out[2] == 4);
    REQUIRE(stats.initial_conflicts == 2 && stats.retries == 1 && stats.forced_waits == 1);
    check(em_resolve(rows, 3, 3, out, &stats));
    REQUIRE(out[0] == 2 && out[1] == 7 && out[2] == 4);
    REQUIRE(stats.retries == 2 && stats.forced_waits == 0);
    rows[1].agent_id = 4;
    REQUIRE(em_resolve(rows, 3, 0, out, &stats) == EM_DUPLICATE);
    REQUIRE(out[0] == 2 && stats.retries == 2);
}

int main(int argc, char **argv) {
    REQUIRE(argc == 2);
    file_tests(argv[1]);
    em_model *model = load_file(argv[1], WAREHOUSE_SCHEMA);
    state_tests(model);
    set_tests(model);
    resolution_tests();
    em_model_free(model);
    puts("Model, context, rollback, clock, mask, permutation and resolution checks passed.");
    return 0;
}
