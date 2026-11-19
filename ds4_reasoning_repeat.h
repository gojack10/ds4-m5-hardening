#ifndef DS4_REASONING_REPEAT_H
#define DS4_REASONING_REPEAT_H

#include <stdbool.h>
#include <string.h>

/* Sampler-side exit from an exact token cycle in reasoning, so the turn can
 * finish instead of being aborted by the reasoning guard.
 * Once the generated suffix repeats with one period for three copies and at
 * least 24 tokens, the caller withholds the token that would continue the
 * cycle for one sampling step. The check re-arms on every later step.
 * Measured on V4.1: each copy raises the cycle token's probability until
 * min-p leaves it as the only candidate, after which no exit can be sampled.
 * Inexact loops and periods above 256 tokens are not detected. */
enum {
    DS4_REASONING_REPEAT_MAX_PERIOD = 256,
    DS4_REASONING_REPEAT_COPIES = 3,
    DS4_REASONING_REPEAT_MIN_SPAN = 24,
    DS4_REASONING_REPEAT_HISTORY = DS4_REASONING_REPEAT_MAX_PERIOD * DS4_REASONING_REPEAT_COPIES
};

typedef struct {
    int ids[DS4_REASONING_REPEAT_HISTORY];
    int count;
} ds4_reasoning_repeat;

/* Record one generated token. No prompt tokens enter this history, and any
 * token outside plain reasoning clears it, so answers and tool calls are
 * never altered. The caller supplies actual parser scope. */
static void reasoning_repeat_feed(ds4_reasoning_repeat *r, int token,
                                  bool reasoning, bool tool) {
    if (!reasoning || tool) {
        r->count = 0;
        return;
    }
    if (r->count == DS4_REASONING_REPEAT_HISTORY) {
        memmove(r->ids, r->ids + 1, sizeof(r->ids) - sizeof(r->ids[0]));
        r->count--;
    }
    r->ids[r->count++] = token;
}

/* Returns the token that would extend an exact cycle, or -1 when the suffix
 * is not one. The smallest matching period is reported. */
static int reasoning_repeat_next(const ds4_reasoning_repeat *r, int *period) {
    const int n = r->count;
    for (int p = 1; p <= DS4_REASONING_REPEAT_MAX_PERIOD; p++) {
        int span = DS4_REASONING_REPEAT_COPIES * p;
        if (span < DS4_REASONING_REPEAT_MIN_SPAN) span = DS4_REASONING_REPEAT_MIN_SPAN;
        if (span > n) break;
        bool exact = true;
        for (int i = n - 1; i >= n - (span - p) && exact; i--)
            exact = r->ids[i] == r->ids[i - p];
        if (exact) {
            *period = p;
            return r->ids[n - p];
        }
    }
    return -1;
}
#endif
