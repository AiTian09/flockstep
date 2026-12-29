/* Example host utilities. The runtime accepts in-memory files only. */
#ifndef EXAMPLE_FILES_H
#define EXAMPLE_FILES_H

#include "edge_marl.h"
#include <stdio.h>
#include <stdlib.h>

#define WAREHOUSE_SCHEMA UINT64_C(0xdec55e4f34fa501f)
#define PATROL_SCHEMA UINT64_C(0x0dbb9afadb661165)

static void check(em_status rc) {
    if (rc == EM_OK) return;
    fprintf(stderr, "edge-marl: %s\n", em_status_string(rc));
    exit(EXIT_FAILURE);
}

static em_model *load_file(const char *path, uint64_t schema) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        exit(EXIT_FAILURE);
    }
    if (fseek(file, 0, SEEK_END) != 0) exit(EXIT_FAILURE);
    long size = ftell(file);
    if (size < 64 || size > EM_MAX_FILE) {
        fprintf(stderr, "Unexpected model size\n");
        exit(EXIT_FAILURE);
    }
    rewind(file);
    unsigned char *data = malloc((size_t)size);
    if (!data || fread(data, 1, (size_t)size, file) != (size_t)size) exit(EXIT_FAILURE);
    fclose(file);
    em_model *model = NULL;
    check(em_model_load(data, (size_t)size, schema, &model));
    free(data);
    const em_config *c = em_model_config(model);
    int patrol = schema == PATROL_SCHEMA;
    if (c->self_size != (patrol ? 18u : 24u) || c->peer_size != (patrol ? 8u : 12u) ||
        c->option_size != (patrol ? 10u : 16u) || c->max_peers != (patrol ? 4u : 8u) ||
        c->max_options != (patrol ? 9u : 16u) ||
        c->period_us != 50000 || c->reset_us != 400000) {
        em_model_free(model);
        check(EM_SCHEMA);
    }
    return model;
}

#endif
