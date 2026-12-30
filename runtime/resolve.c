/* SPDX-License-Identifier: MIT */
#include "edge_marl.h"

#include <math.h>

static uint32_t action(const em_intent *row, uint32_t slot) {
    return slot ? row->action_ids[slot - 1] : 0;
}

static uint32_t resource(const em_intent *row, uint32_t slot) {
    if (!slot) return 0;
    return row->resource_ids ? row->resource_ids[slot - 1] : action(row, slot);
}

static em_status validate(const em_intent *row) {
    if (row->count >= EM_MAX_OPTIONS) return EM_CAPACITY;
    if (!row->scores || (row->count && !row->action_ids)) return EM_INVALID;
    if (!isfinite(row->scores[0])) return EM_NUMERIC;
    for (uint32_t i = 0; i < row->count; ++i) {
        if (!row->action_ids[i]) return EM_INVALID;
        for (uint32_t j = 0; j < i; ++j)
            if (row->action_ids[i] == row->action_ids[j]) return EM_DUPLICATE;
        if (row->legal && row->legal[i] > 1) return EM_INVALID;
        if (row->legal && !row->legal[i]) continue;
        if (!resource(row, i + 1)) return EM_INVALID;
        if (!isfinite(row->scores[i + 1])) return EM_NUMERIC;
    }
    return EM_OK;
}

/* Wait is always available and wins a tie. */
static uint32_t best_free(const em_intent *row, const uint32_t *taken, uint32_t count) {
    uint32_t best = 0;
    for (uint32_t k = 1; k <= row->count; ++k) {
        if (row->legal && !row->legal[k - 1]) continue;
        if (row->scores[k] < row->scores[best] ||
            (row->scores[k] == row->scores[best] && action(row, k) > action(row, best)))
            continue;
        uint32_t key = resource(row, k), i = 0;
        while (i < count && taken[i] != key) ++i;
        if (i == count) best = k;
    }
    return best;
}

em_status em_resolve(const em_intent *rows, uint32_t count, uint32_t max_retries,
                     uint32_t *actions, em_resolution *stats) {
    if (count > EM_MAX_TEAM) return EM_CAPACITY;
    if (!rows || !actions || !count || max_retries > EM_MAX_RETRIES) return EM_INVALID;
    uint32_t slots[EM_MAX_TEAM], keys[EM_MAX_TEAM], next[EM_MAX_TEAM];
    double loss[EM_MAX_TEAM];
    em_resolution result = {0};
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t j = 0; j < i; ++j)
            if (rows[i].agent_id == rows[j].agent_id) return EM_DUPLICATE;
        em_status rc = validate(rows + i);
        if (rc != EM_OK) return rc;
        slots[i] = best_free(rows + i, NULL, 0);
    }

    for (;;) {
        uint8_t contested[EM_MAX_TEAM] = {0};
        uint32_t excess = 0;
        for (uint32_t i = 0; i < count; ++i) {
            keys[i] = resource(rows + i, slots[i]);
            if (!keys[i]) continue;
            for (uint32_t j = 0; j < i; ++j) {
                if (keys[j] != keys[i]) continue;
                contested[i] = contested[j] = 1;
                ++excess;
                break;
            }
        }
        if (!excess) break;
        if (!result.retries) result.initial_conflicts = excess;
        /* Freeze all reservations before anyone switches. An agent loses
           the difference between its current score and its best free slot. */
        for (uint32_t i = 0; i < count; ++i) {
            if (!contested[i]) continue;
            next[i] = best_free(rows + i, keys, count);
            loss[i] = (double)rows[i].scores[slots[i]] - rows[i].scores[next[i]];
        }
        int limit = result.retries == max_retries;
        for (uint32_t i = 0; i < count; ++i) {
            if (!contested[i]) continue;
            for (uint32_t j = 0; j < count; ++j) {
                if (keys[j] != keys[i]) continue;
                if (loss[j] > loss[i] ||
                    (loss[j] == loss[i] && rows[j].agent_id < rows[i].agent_id)) {
                    slots[i] = limit ? 0 : next[i];
                    break;
                }
            }
        }
        if (limit) {
            result.forced_waits = excess;
            break;
        }
        ++result.retries;
    }

    for (uint32_t i = 0; i < count; ++i) actions[i] = action(rows + i, slots[i]);
    if (stats) *stats = result;
    return EM_OK;
}
