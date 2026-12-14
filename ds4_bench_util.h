#ifndef DS4_BENCH_UTIL_H
#define DS4_BENCH_UTIL_H

#include "ds4.h"
#include "ds4_v41_intervention.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Apply a comma-separated env spec:
 *   NAME           variant != 0 sets NAME=1; variant == 0 unsets NAME.
 *   NAME=CAND:CTRL variant != 0 sets CAND; variant == 0 sets CTRL (empty unsets).
 * Bumps ds4_env_generation() so cached env readers refresh cleanly. */
static inline int ds4_bench_apply_env_spec(const char *spec, int variant) {
    char buf[2048];
    if (!spec || !spec[0]) return 0;
    if (strlen(spec) >= sizeof(buf)) return -1;
    strcpy(buf, spec);
    char *save = NULL;
    for (char *item = strtok_r(buf, ",", &save); item; item = strtok_r(NULL, ",", &save)) {
        const char *val = variant ? "1" : "";
        char *eq = strchr(item, '=');
        if (eq) {
            *eq = '\0';
            char *colon = strchr(eq + 1, ':');
            if (!colon) return -1;
            *colon = '\0';
            val = variant ? eq + 1 : colon + 1;
        }
        if ((*val ? setenv(item, val, 1) : unsetenv(item)) != 0) return -1;
    }
    ds4_env_bump_generation();
    return 0;
}

typedef struct {
    const char *file;
    float strength;
    bool strength_set;
    bool positive_only;
    uint32_t site;
    bool ready;
    unsigned char digest[32];
} ds4_bench_v41_steering;

static inline int ds4_bench_v41_steering_prepare(ds4_bench_v41_steering *s,
                                                 ds4_engine *engine,
                                                 const char *prog) {
    if (!s || !s->file) return 0;
    if (!ds4_engine_is_deepseek41(engine)) {
        fprintf(stderr, "%s: --dir-steering-file requires a V4.1 model\n", prog);
        return 1;
    }
    FILE *fp = fopen(s->file, "rb");
    if (!fp) {
        fprintf(stderr, "%s: cannot open direction file %s\n", prog, s->file);
        return 1;
    }
    unsigned char hdr[DS41_DIRECTION_HEADER];
    const bool ok_hdr = fread(hdr, 1, sizeof(hdr), fp) == sizeof(hdr) &&
                        memcmp(hdr, "DS41DIR\0", 8) == 0;
    fclose(fp);
    if (!ok_hdr) {
        fprintf(stderr, "%s: invalid DS41DIR header in %s\n", prog, s->file);
        return 1;
    }
    s->site = ds41_read_le32(hdr + 24);
    if (!s->strength_set) s->strength = 1.0f;
    if (ds4_engine_model_sha256(engine, s->digest) != 0) {
        fprintf(stderr, "%s: failed to compute model SHA256 for steering\n", prog);
        return 1;
    }
    s->ready = true;
    return 0;
}

static inline int ds4_bench_v41_steering_apply(const ds4_bench_v41_steering *s,
                                               ds4_session *session,
                                               const char *prog) {
    if (!s || !s->file) return 0;
    if (!s->ready) return 1;
    if (ds4_session_v41_configure(session, s->file, s->digest,
                                  s->site, s->strength, 0, 0) != 0) {
        fprintf(stderr, "%s: failed to configure V4.1 steering\n", prog);
        return 1;
    }
    if (s->positive_only && ds4_session_v41_writer_positive_only(session) != 0) {
        fprintf(stderr, "%s: failed to enable positive-only V4.1 steering\n", prog);
        return 1;
    }
    return 0;
}

#endif
