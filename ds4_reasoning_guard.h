#ifndef DS4_REASONING_GUARD_H
#define DS4_REASONING_GUARD_H

#include <stdbool.h>
#include <stddef.h>
#include <string.h>

/* Fail-visible containment, not a sampler or a semantic repetition classifier.
 * Only uninterrupted short ASCII prose units in reasoning are candidates.
 * 512 tokens AND 128 cycles leaves ordinary rhetorical repeats alone.
 * ponytail: periods >16, non-exact loops and unclosed literal scopes escape;
 * extend only with incident evidence, not a speculative language parser. */
typedef struct {
    int ids[16], matches[16], count;
    bool letters[16];
    unsigned char quote, previous, mark, code;
    unsigned mark_count, code_count;
    unsigned char utf8[2];
} ds4_reasoning_guard;

static bool reasoning_guard_letter(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

static bool reasoning_guard_word(unsigned char c) {
    return reasoning_guard_letter(c) || (c >= '0' && c <= '9');
}

/* Track explicit literals across token boundaries. Unmatched delimiters exempt
 * the remaining span rather than risk cutting a quotation/code sample short. */
static bool reasoning_guard_literal(ds4_reasoning_guard *g, unsigned char c) {
    bool protected = g->quote || g->code || g->mark_count;
    if (!g->quote && (c == '`' || c == '~')) {
        if (!g->mark_count || g->mark == c) {
            g->mark = c;
            g->mark_count++;
            return true;
        }
    }
    if (g->mark_count) {
        if (!g->code) {
            g->code = g->mark;
            g->code_count = g->mark_count;
        } else if (g->code == g->mark && g->mark_count >= g->code_count) {
            g->code = 0;
        }
        g->mark_count = 0;
    }
    if (!g->code) {
        if (g->previous == '\\') {
            /* Escapes cannot open or close a literal. */
            g->previous = 0;
            return true;
        }
        if (c == '"' || c == '\'') {
            if (g->quote == c) g->quote = 0;
            else if (!g->quote && (c == '"' || !reasoning_guard_word(g->previous)))
                g->quote = c;
            protected = protected || g->quote || c == '"';
        }
        /* UTF-8 curly quotes; U+2019 within a word is an apostrophe. */
        if (g->utf8[0] == 0xe2 && g->utf8[1] == 0x80) {
            if (c == 0x9c && !g->quote) g->quote = 0x9c;
            if (c == 0x9d && g->quote == 0x9c) g->quote = 0;
            if (c == 0x98 && !g->quote) g->quote = 0x98;
            if (c == 0x99 && g->quote == 0x98) g->quote = 0;
        }
    }
    g->utf8[0] = g->utf8[1];
    g->utf8[1] = c;
    g->previous = c;
    return protected || g->quote || g->code;
}

/* Returns the exact period on failure. No prompt tokens enter this history.
 * The caller supplies actual parser scope, never guessed tool argument text. */
static int reasoning_guard_feed(ds4_reasoning_guard *g, int token,
                                const char *piece, size_t len,
                                bool reasoning, bool tool) {
    if (!reasoning || tool) {
        memset(g, 0, sizeof(*g));
        return 0;
    }
    bool eligible = len > 0, letter = false;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)piece[i];
        if (reasoning_guard_literal(g, c)) eligible = false;
        if (!reasoning_guard_word(c) && c != ' ' && c != '\'') eligible = false;
        letter |= reasoning_guard_letter(c);
    }
    if (!eligible) {
        g->count = 0;
        memset(g->matches, 0, sizeof(g->matches));
        return 0;
    }
    int period = 0;
    for (int p = 1; p <= 16; p++) {
        int index = (g->count - p + 16) % 16;
        if (g->count >= p && g->ids[index] == token) g->matches[p-1]++;
        else g->matches[p-1] = 0;
        int span = p + g->matches[p-1];
        if (!period && span >= 512 && span >= 128 * p) {
            bool has_letter = letter;
            for (int j = 1; j < p; j++)
                has_letter |= g->letters[(g->count - j + 16) % 16];
            if (has_letter) period = p;
        }
    }
    g->ids[g->count % 16] = token;
    g->letters[g->count % 16] = letter;
    /* Counters only need the bounded suffix; avoid request-length overflow. */
    if (++g->count == 4096) g->count = 2048;
    for (int p = 0; p < 16; p++)
        if (g->matches[p] > 2048) g->matches[p] = 2048;
    return period;
}
#endif
