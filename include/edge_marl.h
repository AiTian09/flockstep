/* SPDX-License-Identifier: MIT */
#ifndef EDGE_MARL_H
#define EDGE_MARL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    EM_HIDDEN = 128,
    EM_MAX_FEATURES = 256,
    EM_MAX_PEERS = 32,
    EM_MAX_OPTIONS = 32,       /* includes the implicit wait action */
    EM_MAX_TEAM = 64,          /* one resource namespace per resolution */
    EM_MAX_RETRIES = 3,
    EM_MAX_FILE = 5000064,     /* 5 MB of weights plus the header */
    EM_FIRST = 1,              /* first decision after add or reset */
    EM_GAP = 2                 /* context discarded after a long gap */
};

typedef enum {
    EM_OK, EM_INVALID, EM_FORMAT, EM_SCHEMA, EM_CAPACITY,
    EM_HANDLE, EM_TIME, EM_DUPLICATE, EM_NUMERIC, EM_MEMORY
} em_status;

typedef struct em_model em_model;
typedef struct em_context em_context;

typedef struct {
    uint64_t schema;
    uint32_t self_size, peer_size, option_size;
    uint32_t max_peers, max_options, period_us, reset_us;
} em_config;

typedef struct {
    const em_context *owner;
    uint32_t slot, generation;
} em_agent;

/* Stride is in floats and must lie in [width, EM_MAX_FEATURES].
   IDs must be nonzero and unique per set. Empty sets may be zero-initialized. */
typedef struct {
    const float *values;
    const uint32_t *ids;
    uint32_t count, width, stride;
} em_set;

typedef struct {
    em_agent agent;
    const float *self;
    uint32_t self_size;
    em_set peers, options;
    const uint8_t *legal;     /* one byte per option, NULL means all legal */
} em_observation;

typedef struct {
    uint32_t id;              /* zero means issue no new command */
    uint32_t flags;           /* EM_FIRST, EM_GAP or zero */
    float scores[EM_MAX_OPTIONS]; /* wait first, then in submitted order */
} em_result;

typedef struct {
    uint64_t last_us;
    uint32_t initialized;
    float hidden[EM_HIDDEN];
} em_state;

const char *em_status_string(em_status status);

/* Also compare em_model_config with the capacities and clocks of your host.
   Loading copies the weights. The immutable model
   must outlive its contexts and may be shared across threads. */
em_status em_model_load(const void *data, size_t size, uint64_t expected_schema,
                        em_model **out);
/* Load an EMH1 task head. It owns its option and output layers and
   borrows the others. Keep the full base model alive until all heads
   and their contexts have been released. A head cannot be a base. */
em_status em_model_load_head(const em_model *base, const void *data, size_t size,
                             em_model **out);
const em_config *em_model_config(const em_model *model);
/* Includes only this handle and the weights it owns. */
size_t em_model_bytes(const em_model *model);
void em_model_free(em_model *model);

/* Allocate once with malloc, or supply equivalently aligned storage.
   A context has one writer. No per-step allocation or background threads.
   Discard the arena to destroy the context and invalidate all its handles. */
size_t em_context_bytes(uint32_t capacity);
em_status em_context_init(void *arena, size_t bytes, const em_model *model,
                          uint32_t capacity, em_context **out);
void em_context_reset(em_context *ctx);
em_status em_agent_add(em_context *ctx, em_agent *out);
em_status em_agent_remove(em_context *ctx, em_agent agent);
em_status em_agent_reset(em_context *ctx, em_agent agent);
em_status em_agent_read(const em_context *ctx, em_agent agent, em_state *out);

/* Supply one snapshot and only the agents due at now_us. Time is monotonic
   for a context and strictly increasing for each active agent. Inputs, arena
   and outputs must not overlap. On error, no state or output is committed. */
em_status em_step(em_context *ctx, uint64_t now_us,
                  const em_observation *rows, uint32_t count, em_result *out);

/* Optional arbitration of simultaneous intents. Agent IDs are stable and
   unique in the team. Action IDs are local, unique and nonzero. Use the
   same positive resource ID for actions that would collide. */
typedef struct {
    uint32_t agent_id, count;       /* number of real actions, 0..31 */
    const uint32_t *action_ids, *resource_ids; /* NULL resources = action IDs */
    const float *scores;            /* count + 1, wait first */
    const uint8_t *legal;           /* count flags, NULL means all legal */
} em_intent;

typedef struct {
    uint32_t retries, initial_conflicts, forced_waits;
} em_resolution;

/* One team, one tick, 1..EM_MAX_TEAM rows. Pass 0..EM_MAX_RETRIES.
   Scores and recurrent states are untouched. On success actions contains
   one local ID per input row, or zero for wait. stats is optional.
   Inputs and outputs must not overlap. On error both outputs are untouched. */
em_status em_resolve(const em_intent *rows, uint32_t count, uint32_t max_retries,
                     uint32_t *actions, em_resolution *stats);

#ifdef __cplusplus
}
#endif
#endif
