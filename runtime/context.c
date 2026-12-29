/* SPDX-License-Identifier: MIT */
#include "internal.h"

#include <string.h>

typedef struct {
    uint32_t generation, next_free;
    int active, pending;
    em_state state;
    float next[EM_HIDDEN];
    em_result result;
} em_slot;

struct em_context {
    const em_model *model;
    uint64_t last_us;
    uint32_t capacity, first_free;
    em_slot *slots;
};

size_t em_context_bytes(uint32_t capacity) {
    if (!capacity || capacity > 65535) return 0;
    return sizeof(em_context) + capacity * sizeof(em_slot);
}

em_status em_context_init(void *arena, size_t bytes, const em_model *model,
                          uint32_t capacity, em_context **out) {
    if (!out) return EM_INVALID;
    *out = NULL;
    size_t needed = em_context_bytes(capacity);
    if (!model || !arena || !needed ||
        (uintptr_t)arena % _Alignof(em_context) != 0)
        return EM_INVALID;
    if (bytes < needed) return EM_MEMORY;
    memset(arena, 0, needed);
    em_context *ctx = arena;
    ctx->model = model;
    ctx->capacity = capacity;
    ctx->slots = (em_slot *)(ctx + 1);
    for (uint32_t i = 0; i < capacity; ++i) ctx->slots[i].next_free = i + 1;
    *out = ctx;
    return EM_OK;
}

void em_context_reset(em_context *ctx) {
    if (!ctx) return;
    ctx->last_us = 0;
    for (uint32_t i = 0; i < ctx->capacity; ++i)
        memset(&ctx->slots[i].state, 0, sizeof(em_state));
}

static int valid(const em_context *ctx, em_agent a) {
    return ctx && a.owner == ctx && a.slot < ctx->capacity &&
           ctx->slots[a.slot].active && a.generation == ctx->slots[a.slot].generation;
}

em_status em_agent_add(em_context *ctx, em_agent *out) {
    if (!ctx || !out) return EM_INVALID;
    uint32_t i = ctx->first_free;
    if (i == ctx->capacity) return EM_CAPACITY;
    em_slot *s = &ctx->slots[i];
    ctx->first_free = s->next_free;
    s->active = 1;
    out->owner = ctx;
    out->slot = i;
    out->generation = ++s->generation;
    return EM_OK;
}

em_status em_agent_reset(em_context *ctx, em_agent a) {
    if (!valid(ctx, a)) return EM_HANDLE;
    memset(&ctx->slots[a.slot].state, 0, sizeof(em_state));
    return EM_OK;
}

em_status em_agent_remove(em_context *ctx, em_agent a) {
    em_status rc = em_agent_reset(ctx, a);
    if (rc != EM_OK) return rc;
    em_slot *s = &ctx->slots[a.slot];
    s->active = 0;
    /* Retire an exhausted counter so a stale handle can never revive. */
    if (s->generation != UINT32_MAX) {
        s->next_free = ctx->first_free;
        ctx->first_free = a.slot;
    }
    return EM_OK;
}

em_status em_agent_read(const em_context *ctx, em_agent a, em_state *out) {
    if (!valid(ctx, a)) return EM_HANDLE;
    if (!out) return EM_INVALID;
    *out = ctx->slots[a.slot].state;
    return EM_OK;
}

em_status em_step(em_context *ctx, uint64_t now, const em_observation *rows,
                  uint32_t count, em_result *out) {
    if (!ctx || !count || !rows || !out) return EM_INVALID;
    if (count > ctx->capacity) return EM_CAPACITY;
    if (now < ctx->last_us) return EM_TIME;
    const em_config *c = &ctx->model->config;
    em_status rc = EM_OK;
    uint32_t staged = 0;
    for (; staged < count; ++staged) {
        const em_observation *r = &rows[staged];
        if (!valid(ctx, r->agent)) { rc = EM_HANDLE; break; }
        em_slot *s = &ctx->slots[r->agent.slot];
        if (s->pending) { rc = EM_DUPLICATE; break; }
        if (s->state.initialized && now <= s->state.last_us) { rc = EM_TIME; break; }

        uint64_t elapsed = now - s->state.last_us;
        uint32_t flags = !s->state.initialized ? EM_FIRST :
                         elapsed > c->reset_us ? EM_GAP : 0;
        float dt = flags ? 1.0f : (float)elapsed / (float)c->period_us;
        memset(&s->result, 0, sizeof s->result);
        s->result.flags = flags;
        rc = em_infer(ctx->model, r, flags ? NULL : s->state.hidden,
                      dt, s->next, &s->result);
        if (rc != EM_OK) break;
        s->pending = 1;
    }
    /* The entire batch succeeds or no observable state is advanced. */
    for (uint32_t i = 0; i < staged; ++i) {
        em_slot *s = &ctx->slots[rows[i].agent.slot];
        s->pending = 0;
        if (rc != EM_OK) continue;
        s->state.last_us = now;
        s->state.initialized = 1;
        memcpy(s->state.hidden, s->next, sizeof s->next);
        out[i] = s->result;
    }
    if (rc == EM_OK) ctx->last_us = now;
    return rc;
}
