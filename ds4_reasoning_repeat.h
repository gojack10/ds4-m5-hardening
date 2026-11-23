#ifndef DS4_REASONING_REPEAT_H
#define DS4_REASONING_REPEAT_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>

#include "ds4.h"

/* Sampler-side pressure against repeated phrases in reasoning, so a looping
 * turn moves on instead of running until it is cancelled or aborted by the
 * reasoning guard.
 *
 * This is the count term of Chen & Wang, "When Do Repetition Loops Lock?"
 * (arXiv:2610.24715), used without DRY's match-length term. Before each
 * sampling step, every earlier position in the window whose preceding 24
 * tokens equal the newest 24 votes for the token that followed it. A token
 * with c votes, c >= 2, loses 0.8 * 3^(c - 2) logits for that step: 0.8, 2.4,
 * 7.2, 21.6, 64.8. Votes need not come from adjacent copies, so paragraphs
 * recycled in a shuffled order count the same as an exact cycle, and an exact
 * cycle of up to about 2,700 tokens still reaches six votes inside the window.
 *
 * The earlier rule here withheld one token after three consecutive exact
 * copies of a period up to 256 tokens. A V4.1 turn ran 27,215 reasoning
 * tokens through shuffled recycling and then a ~900-token exact cycle without
 * matching it. Paraphrased repeats that change a word inside every 24 tokens
 * are not counted by either rule. */
enum {
    DS4_REASONING_REPEAT_WINDOW = 16384,
    DS4_REASONING_REPEAT_CONTEXT = 24,
    DS4_REASONING_REPEAT_FREE_COUNT = 2,
    /* Past this the token is excluded in practice; bounds the power. */
    DS4_REASONING_REPEAT_MAX_EXPONENT = 8
};
#define DS4_REASONING_REPEAT_SCALE 0.8f
#define DS4_REASONING_REPEAT_BASE 3.0f

typedef struct {
    int *tokens;        /* ring of the newest WINDOW reasoning tokens */
    uint64_t *contexts; /* hash of the CONTEXT tokens before each; 0 when fewer exist */
    int64_t fed;        /* reasoning tokens since the last clear */
    int penalized_steps;
    int max_count;
} ds4_reasoning_repeat;

static void reasoning_repeat_reset(ds4_reasoning_repeat *r) {
    r->fed = 0;
    r->penalized_steps = 0;
    r->max_count = 0;
}

static void reasoning_repeat_free(ds4_reasoning_repeat *r) {
    free(r->tokens);
    free(r->contexts);
    r->tokens = NULL;
    r->contexts = NULL;
}

/* Hash of the newest CONTEXT tokens; never 0 once that many exist. */
static uint64_t reasoning_repeat_context(const ds4_reasoning_repeat *r) {
    if (r->fed < DS4_REASONING_REPEAT_CONTEXT) return 0;
    uint64_t h = UINT64_C(0x9e3779b97f4a7c15);
    for (int64_t i = r->fed - DS4_REASONING_REPEAT_CONTEXT; i < r->fed; i++) {
        h ^= (uint32_t)r->tokens[i % DS4_REASONING_REPEAT_WINDOW];
        h *= UINT64_C(0xff51afd7ed558ccd);
        h ^= h >> 33;
    }
    return h ? h : 1;
}

/* Record one generated token. No prompt tokens enter this history, and any
 * token outside plain reasoning clears it, so answers and tool calls are
 * never altered. The caller supplies actual parser scope. */
static void reasoning_repeat_feed(ds4_reasoning_repeat *r, int token,
                                  bool reasoning, bool tool) {
    if (!reasoning || tool) {
        r->fed = 0;
        return;
    }
    if (!r->tokens) {
        r->tokens = malloc(DS4_REASONING_REPEAT_WINDOW * sizeof(r->tokens[0]));
        r->contexts = malloc(DS4_REASONING_REPEAT_WINDOW * sizeof(r->contexts[0]));
        if (!r->tokens || !r->contexts) {
            reasoning_repeat_free(r);
            return;
        }
    }
    const int at = (int)(r->fed % DS4_REASONING_REPEAT_WINDOW);
    r->contexts[at] = reasoning_repeat_context(r);
    r->tokens[at] = token;
    r->fed++;
}

/* Writes the penalties for the next sampling step and returns how many.
 * `out` holds DS4_MAX_LOGIT_PENALTIES entries; a context followed by more
 * distinct tokens than that is not a loop, and the surplus is not counted. */
static int reasoning_repeat_penalties(ds4_reasoning_repeat *r, ds4_logit_penalty *out) {
    const uint64_t context = reasoning_repeat_context(r);
    if (!context) return 0;
    int votes[DS4_MAX_LOGIT_PENALTIES];
    int candidates = 0;
    const int stored = r->fed < DS4_REASONING_REPEAT_WINDOW ?
        (int)r->fed : DS4_REASONING_REPEAT_WINDOW;
    for (int i = 0; i < stored; i++) {
        if (r->contexts[i] != context) continue;
        int k = 0;
        while (k < candidates && out[k].id != r->tokens[i]) k++;
        if (k == candidates) {
            if (candidates == DS4_MAX_LOGIT_PENALTIES) continue;
            out[candidates].id = r->tokens[i];
            votes[candidates++] = 0;
        }
        votes[k]++;
    }
    int count = 0;
    for (int k = 0; k < candidates; k++) {
        if (votes[k] < DS4_REASONING_REPEAT_FREE_COUNT) continue;
        int exponent = votes[k] - DS4_REASONING_REPEAT_FREE_COUNT;
        if (exponent > DS4_REASONING_REPEAT_MAX_EXPONENT)
            exponent = DS4_REASONING_REPEAT_MAX_EXPONENT;
        out[count].id = out[k].id;
        out[count].penalty = DS4_REASONING_REPEAT_SCALE *
            powf(DS4_REASONING_REPEAT_BASE, (float)exponent);
        count++;
        if (votes[k] > r->max_count) r->max_count = votes[k];
    }
    if (count) r->penalized_steps++;
    return count;
}
#endif
