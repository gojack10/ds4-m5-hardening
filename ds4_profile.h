#ifndef DS4_PROFILE_H
#define DS4_PROFILE_H

/* Always-on decode recorder (Metal builds).
 *
 * With DS4_PROFILE_DIR set, every GPU command buffer, expert slice read, host
 * wait and layer boundary is timestamped in memory and written at each token
 * boundary as numeric JSONL:
 *
 *   tokens.jsonl  one line per segment (prefill or token) with where its wall
 *                 time went, plus the GPU's average clock, active share and
 *                 power over the segment (ds4_gpu_counters.h)
 *   events.jsonl  one line per event, joined to tokens.jsonl by "seg"
 *
 * Both files rotate once to NAME.1.jsonl at a size cap, so the directory stays
 * near DS4_PROFILE_MAX_MB (default 1024). No prompt or output text is written,
 * and nothing a token could be looked up from: layers that pick experts by
 * table lookup from the token are recorded without expert ids or read offsets.
 *
 * events.jsonl also carries the expert-cache trace: the experts each layer
 * selected and which of them were not resident ("pick"), the per-expert
 * selection counts of each prefill chunk ("pfill"), and every entry that left
 * the cache ("evict"). Together they are the cache's complete access stream,
 * so cache sizes, eviction rules and prefetch predictors can be replayed
 * offline.
 * Hooks cost one clock read and one array store; the write happens between
 * tokens and each segment line reports it as prof_us.
 *
 * All times share one clock: CLOCK_UPTIME_RAW nanoseconds, the base Metal uses
 * for command-buffer GPU times. */

#include <stdint.h>

#if defined(__APPLE__) && !defined(DS4_NO_GPU)

int ds4_profile_on(void);
uint64_t ds4_profile_now(void);

/* Segment boundaries, called by the thread that owns generation. */
void ds4_profile_request_begin(const char *request_id);
void ds4_profile_token(int completion, int pos);
void ds4_profile_request_end(void);

/* Engine and steering metadata written once per startup/change to tokens.jsonl. */
typedef struct {
    const char *model_path;
    const char *model_name;
    const char *backend;
    uint64_t model_bytes;
    uint32_t layers;
    uint32_t experts;
    uint32_t experts_used;
    uint64_t expert_bytes;
    int ctx;
    int power_percent;
    uint32_t prefill_chunk;
    int ssd_streaming;
    uint32_t cache_experts;
    uint32_t cache_decode_ext;
    uint32_t cache_prefill_keep;
} ds4_profile_engine_meta;

void ds4_profile_engine_info(const ds4_profile_engine_meta *meta);
void ds4_profile_steering_info(const char *path, uint32_t site, float strength, int positive_only);

/* Events, callable from any thread. Times are ds4_profile_now() values;
 * GPU and kernel times are Metal's seconds. */
void ds4_profile_batch(uint64_t commit_ns, const char *label, int keepalive,
                       double kernel_start, double kernel_end,
                       double gpu_start, double gpu_end);
void ds4_profile_read(uint64_t t0, uint64_t t1, uint64_t offset, uint64_t bytes);
void ds4_profile_wait(uint64_t t0, uint64_t t1, const char *label);
void ds4_profile_layer(uint32_t layer);
void ds4_profile_prefill_layer(uint32_t layer, uint32_t pos, uint32_t rows, int encoder_resident,
                               uint64_t t_start, uint64_t map_ns, uint64_t engram_ns,
                               uint64_t encode_ns, uint64_t drain_ns, uint64_t seed_ns);

/* Expert-cache trace, called by the thread that owns generation. missing_mask
 * bit i is set when ids[i] was not resident. frequency[e] is how many times a
 * prefill chunk selected expert e in this layer. */
void ds4_profile_pick(uint32_t layer, const int32_t *ids, uint32_t n_ids, uint32_t missing_mask);
void ds4_profile_prefill_picks(uint32_t layer, const uint32_t *frequency, uint32_t n_expert);
void ds4_profile_evict(uint32_t layer, uint32_t expert, uint32_t hotness, int counted);

/* Token-routed layers (below n_layers) pick experts by table lookup from the
 * token: their picks and evictions are written without expert ids, their
 * prefill counts are not written, and a read that starts inside a withheld
 * file range is written without its offset. Set once, before generation. */
void ds4_profile_set_token_routed_layers(uint32_t n_layers);
void ds4_profile_withhold_read_range(uint64_t offset, uint64_t bytes);

#else

typedef struct {
    const char *model_path;
    const char *model_name;
    const char *backend;
    uint64_t model_bytes;
    uint32_t layers;
    uint32_t experts;
    uint32_t experts_used;
    uint64_t expert_bytes;
    int ctx;
    int power_percent;
    uint32_t prefill_chunk;
    int ssd_streaming;
    uint32_t cache_experts;
    uint32_t cache_decode_ext;
    uint32_t cache_prefill_keep;
} ds4_profile_engine_meta;

static inline int ds4_profile_on(void) { return 0; }
static inline uint64_t ds4_profile_now(void) { return 0; }
static inline void ds4_profile_request_begin(const char *request_id) { (void)request_id; }
static inline void ds4_profile_token(int completion, int pos) { (void)completion; (void)pos; }
static inline void ds4_profile_request_end(void) {}
static inline void ds4_profile_engine_info(const ds4_profile_engine_meta *meta) { (void)meta; }
static inline void ds4_profile_steering_info(const char *path, uint32_t site, float strength, int positive_only) {
    (void)path; (void)site; (void)strength; (void)positive_only;
}
static inline void ds4_profile_read(uint64_t t0, uint64_t t1, uint64_t offset, uint64_t bytes) {
    (void)t0; (void)t1; (void)offset; (void)bytes;
}
static inline void ds4_profile_wait(uint64_t t0, uint64_t t1, const char *label) {
    (void)t0; (void)t1; (void)label;
}
static inline void ds4_profile_layer(uint32_t layer) { (void)layer; }
static inline void ds4_profile_prefill_layer(uint32_t layer, uint32_t pos, uint32_t rows, int encoder_resident,
                                             uint64_t t_start, uint64_t map_ns, uint64_t engram_ns,
                                             uint64_t encode_ns, uint64_t drain_ns, uint64_t seed_ns) {
    (void)layer; (void)pos; (void)rows; (void)encoder_resident;
    (void)t_start; (void)map_ns; (void)engram_ns; (void)encode_ns; (void)drain_ns; (void)seed_ns;
}

#endif

#ifdef DS4_PROFILE_IMPLEMENTATION

#include <CommonCrypto/CommonDigest.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <os/lock.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

extern char **environ;

#define GPU_COUNTERS_IMPLEMENTATION
#include "ds4_gpu_counters.h"

enum { DS4_PROFILE_BATCH, DS4_PROFILE_READ, DS4_PROFILE_WAIT, DS4_PROFILE_LAYER,
       DS4_PROFILE_PICK, DS4_PROFILE_EVICT, DS4_PROFILE_PREFILL_LAYER };
enum { DS4_PROFILE_EVENT_CAP = 131072, DS4_PROFILE_LABEL = 32, DS4_PROFILE_PICK_IDS = 8,
       DS4_PROFILE_PREFILL_CAP = 2048, DS4_PROFILE_EXPERT_CAP = 512,
       DS4_PROFILE_QUEUE_CAP = 8, DS4_PROFILE_INLINE_EVENTS = 2048 };

typedef struct {
    uint8_t kind, keepalive;
    uint32_t layer;
    uint32_t pos, rows;         /* prefill_layer: start pos, row count */
    uint64_t t0, t1;            /* batch: commit, completion handler; prefill_layer: t_start, map_ns */
    uint64_t gpu0, gpu1;        /* batch: GPU start, end; prefill_layer: engram_ns, encode_ns */
    uint64_t kernel0, kernel1;  /* batch: driver start, end; read: offset, bytes;
                                 * pick: missing mask; evict: expert, hotness;
                                 * prefill_layer: drain_ns, seed_ns */
    uint16_t ids[DS4_PROFILE_PICK_IDS];     /* pick: selected expert ids */
    uint8_t n_ids;
    char label[DS4_PROFILE_LABEL];
} ds4_profile_event;

/* One prefill chunk's selections in one layer. */
typedef struct {
    uint32_t layer;
    uint64_t t;
    uint16_t count[DS4_PROFILE_EXPERT_CAP];  /* saturating */
} ds4_profile_prefill;

typedef struct { uint64_t t0, t1; } ds4_profile_span;

typedef struct {
    FILE *fp;
    char path[1024], old[1024];
    uint64_t bytes, cap;
} ds4_profile_file;

typedef struct {
    ds4_profile_event *events;
    ds4_profile_event *inline_events;
    ds4_profile_prefill *prefill;
    uint32_t n, n_prefill;
    uint64_t dropped;
    int open, completion, pos;
    uint64_t seg, seg_t0, now, prof_ns;
    struct timespec ts;
    char request[128];
} ds4_profile_job;

static struct {
    int state;                      /* 0 unknown, 1 on, -1 off */
    int async_mode;                 /* 1 background writer active, 0 sync fallback */
    os_unfair_lock lock;
    os_unfair_lock segment_lock;    /* serializes segment boundaries */
    ds4_profile_event *events;      /* written by hooks under lock */
    ds4_profile_event *flush;       /* sync fallback */
    ds4_profile_span *spans;
    ds4_profile_prefill *prefill, *prefill_flush;
    uint32_t count, prefill_count;
    uint64_t dropped;
    ds4_profile_file tokens, detail;
    char request[128];
    int open;                       /* 0 none, 1 prefill, 2 token */
    int completion, pos;
    uint64_t seg, seg_t0;
    pthread_mutex_t queue_mu;
    pthread_cond_t queue_cv;
    pthread_cond_t drain_cv;
    pthread_t writer_thread;
    ds4_profile_job jobs[DS4_PROFILE_QUEUE_CAP];
    uint32_t q_head, q_tail, q_count;
    int writer_busy, writer_stop;
} g_profile;

uint64_t ds4_profile_now(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

enum { DS4_PROFILE_WITHHELD_RANGES = 16 };
static uint32_t g_profile_token_routed_layers;
static struct { uint64_t offset, bytes; } g_profile_withheld[DS4_PROFILE_WITHHELD_RANGES];
static uint32_t g_profile_withheld_count;

void ds4_profile_set_token_routed_layers(uint32_t n_layers) {
    g_profile_token_routed_layers = n_layers;
}

void ds4_profile_withhold_read_range(uint64_t offset, uint64_t bytes) {
    if (bytes == 0 || g_profile_withheld_count == DS4_PROFILE_WITHHELD_RANGES) return;
    g_profile_withheld[g_profile_withheld_count].offset = offset;
    g_profile_withheld[g_profile_withheld_count].bytes = bytes;
    g_profile_withheld_count++;
}

static void ds4_profile_text(char *dst, size_t cap, const char *src) {
    size_t n = 0;
    for (; src && src[n] && n + 1 < cap; n++) {
        const unsigned char c = (unsigned char)src[n];
        dst[n] = (c < 0x20 || c > 0x7e || c == '"' || c == '\\') ? '_' : (char)c;
    }
    dst[n] = 0;
}

static uint64_t ds4_profile_write_json_str(FILE *fp, const char *s) {
    uint64_t n = 0;
    if (!s) {
        int w = fputs("null", fp);
        return w >= 0 ? 4u : 0u;
    }
    fputc('"', fp);
    n++;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        int w = 0;
        switch (*p) {
        case '"':  w = fputs("\\\"", fp) >= 0 ? 2 : 0; break;
        case '\\': w = fputs("\\\\", fp) >= 0 ? 2 : 0; break;
        case '\b': w = fputs("\\b", fp) >= 0 ? 2 : 0; break;
        case '\f': w = fputs("\\f", fp) >= 0 ? 2 : 0; break;
        case '\n': w = fputs("\\n", fp) >= 0 ? 2 : 0; break;
        case '\r': w = fputs("\\r", fp) >= 0 ? 2 : 0; break;
        case '\t': w = fputs("\\t", fp) >= 0 ? 2 : 0; break;
        default:
            if (*p < 0x20) w = fprintf(fp, "\\u%04x", (unsigned)*p);
            else { fputc((char)*p, fp); w = 1; }
            break;
        }
        if (w > 0) n += (uint64_t)w;
    }
    fputc('"', fp);
    n++;
    return n;
}

static const char *ds4_profile_basename(const char *path) {
    if (!path) return NULL;
    const char *slash = strrchr(path, '/');
    return slash ? slash + 1 : path;
}

static int ds4_profile_env_name_sensitive(const char *name, size_t len) {
    char buf[128];
    if (len >= sizeof(buf)) len = sizeof(buf) - 1;
    memcpy(buf, name, len);
    buf[len] = '\0';
    return strstr(buf, "API_KEY") != NULL ||
           strstr(buf, "SECRET") != NULL ||
           strstr(buf, "PASSWORD") != NULL ||
           strstr(buf, "AUTH") != NULL;
}

static void ds4_profile_self_identity(char path_out[PATH_MAX], char sha_out[65]) {
    path_out[0] = '\0';
    sha_out[0] = '\0';
    char raw[PATH_MAX];
    uint32_t sz = (uint32_t)sizeof(raw);
    if (_NSGetExecutablePath(raw, &sz) != 0) return;
    if (!realpath(raw, path_out)) {
        snprintf(path_out, PATH_MAX, "%s", raw);
    }
    FILE *fp = fopen(path_out, "rb");
    if (!fp) return;
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    unsigned char buf[65536];
    size_t nr;
    while ((nr = fread(buf, 1, sizeof(buf), fp)) > 0) {
        CC_SHA256_Update(&ctx, buf, (CC_LONG)nr);
    }
    int err = ferror(fp);
    fclose(fp);
    if (err) return;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        sha_out[i * 2] = hex[digest[i] >> 4];
        sha_out[i * 2 + 1] = hex[digest[i] & 0xf];
    }
    sha_out[64] = '\0';
}

static uint64_t ds4_profile_write_ds4_env(FILE *fp) {
    uint64_t bytes = 0;
    fputc('{', fp);
    bytes++;
    int first = 1;
    if (environ) {
        for (char **ep = environ; *ep; ep++) {
            const char *entry = *ep;
            if (strncmp(entry, "DS4_", 4) != 0) continue;
            const char *eq = strchr(entry, '=');
            if (!eq) continue;
            const size_t klen = (size_t)(eq - entry);
            if (ds4_profile_env_name_sensitive(entry, klen)) continue;
            if (!first) { fputc(',', fp); bytes++; }
            first = 0;
            char key[256];
            size_t copy = klen < sizeof(key) - 1 ? klen : sizeof(key) - 1;
            memcpy(key, entry, copy);
            key[copy] = '\0';
            bytes += ds4_profile_write_json_str(fp, key);
            fputc(':', fp);
            bytes++;
            bytes += ds4_profile_write_json_str(fp, eq + 1);
        }
    }
    fputc('}', fp);
    bytes++;
    return bytes;
}

static int ds4_profile_open(ds4_profile_file *f, const char *dir, const char *name, uint64_t cap) {
    snprintf(f->path, sizeof(f->path), "%s/%s.jsonl", dir, name);
    snprintf(f->old, sizeof(f->old), "%s/%s.1.jsonl", dir, name);
    f->cap = cap;
    f->fp = fopen(f->path, "a");
    if (!f->fp) return 0;
    struct stat st;
    f->bytes = fstat(fileno(f->fp), &st) == 0 ? (uint64_t)st.st_size : 0;
    setvbuf(f->fp, NULL, _IOFBF, 1u << 20);
    return 1;
}

/* One older generation is kept, so a file pair never exceeds twice its cap. */
static void ds4_profile_rotate(ds4_profile_file *f) {
    if (!f->fp || f->bytes < f->cap) return;
    fclose(f->fp);
    rename(f->path, f->old);
    f->fp = fopen(f->path, "a");
    f->bytes = 0;
    if (f->fp) setvbuf(f->fp, NULL, _IOFBF, 1u << 20);
}

static void ds4_profile_write_job(const ds4_profile_job *job, const gpu_counters_reading *clock, int have_clock);
static void *ds4_profile_writer_main(void *arg);
static void ds4_profile_drain_locked(void);
static void ds4_profile_atexit_drain(void) {
    if (g_profile.state <= 0 || !g_profile.async_mode) return;
    pthread_mutex_lock(&g_profile.queue_mu);
    ds4_profile_drain_locked();
    g_profile.writer_stop = 1;
    pthread_cond_signal(&g_profile.queue_cv);
    pthread_mutex_unlock(&g_profile.queue_mu);
    pthread_join(g_profile.writer_thread, NULL);
    g_profile.async_mode = 0;
}

int ds4_profile_on(void) {
    if (g_profile.state) return g_profile.state > 0;
    static os_unfair_lock init = OS_UNFAIR_LOCK_INIT;
    os_unfair_lock_lock(&init);
    if (!g_profile.state) {
        const char *dir = getenv("DS4_PROFILE_DIR");
        int ok = dir && *dir;
        if (ok) {
            const char *mb_env = getenv("DS4_PROFILE_MAX_MB");
            uint64_t mb = mb_env && *mb_env ? strtoull(mb_env, NULL, 10) : 1024;
            if (mb < 16) mb = 16;
            mkdir(dir, 0755);
            g_profile.events = malloc(sizeof(ds4_profile_event) * DS4_PROFILE_EVENT_CAP);
            g_profile.flush = malloc(sizeof(ds4_profile_event) * DS4_PROFILE_EVENT_CAP);
            g_profile.spans = malloc(sizeof(ds4_profile_span) * DS4_PROFILE_EVENT_CAP);
            g_profile.prefill = malloc(sizeof(ds4_profile_prefill) * DS4_PROFILE_PREFILL_CAP);
            g_profile.prefill_flush = malloc(sizeof(ds4_profile_prefill) * DS4_PROFILE_PREFILL_CAP);
            /* 1/16 of the budget for segment lines, the rest for events; each
             * keeps one rotated generation. */
            ok = g_profile.events && g_profile.flush && g_profile.spans &&
                g_profile.prefill && g_profile.prefill_flush &&
                ds4_profile_open(&g_profile.tokens, dir, "tokens", (mb << 20) / 32) &&
                ds4_profile_open(&g_profile.detail, dir, "events", (mb << 20) * 15 / 32);
        }
        if (ok) {
            struct timespec wall;
            clock_gettime(CLOCK_REALTIME, &wall);
            /* Segment ids continue from wall-clock microseconds, so they stay
             * unique across restarts. */
            g_profile.seg = (uint64_t)wall.tv_sec * 1000000u + (uint64_t)wall.tv_nsec / 1000u;
            uint64_t t = ds4_profile_now();
            for (int i = 0; i < 1024; i++) (void)ds4_profile_now();
            const uint64_t clock_ns = (ds4_profile_now() - t) / 1024;
            char self_path[PATH_MAX], self_sha[65];
            ds4_profile_self_identity(self_path, self_sha);
            uint64_t start_bytes = 0;
            int n = fprintf(g_profile.tokens.fp,
                "{\"k\":\"start\",\"pid\":%d,\"ts\":%lld.%03ld,\"clock_ns\":%llu,\"binary\":",
                (int)getpid(), (long long)wall.tv_sec, wall.tv_nsec / 1000000,
                (unsigned long long)clock_ns);
            if (n > 0) start_bytes += (uint64_t)n;
            start_bytes += ds4_profile_write_json_str(g_profile.tokens.fp, self_path[0] ? self_path : NULL);
            n = fputs(",\"binary_sha256\":", g_profile.tokens.fp);
            if (n >= 0) start_bytes += 17u;
            start_bytes += ds4_profile_write_json_str(g_profile.tokens.fp, self_sha[0] ? self_sha : NULL);
            n = fputs(",\"git_sha\":", g_profile.tokens.fp);
            if (n >= 0) start_bytes += 11u;
#ifdef DS4_GIT_SHA
            start_bytes += ds4_profile_write_json_str(g_profile.tokens.fp, DS4_GIT_SHA);
#else
            start_bytes += ds4_profile_write_json_str(g_profile.tokens.fp, NULL);
#endif
            n = fputs(",\"ds4_env\":", g_profile.tokens.fp);
            if (n >= 0) start_bytes += 11u;
            start_bytes += ds4_profile_write_ds4_env(g_profile.tokens.fp);
            n = fputs("}\n", g_profile.tokens.fp);
            if (n >= 0) start_bytes += 2u;
            g_profile.tokens.bytes += start_bytes;
            fflush(g_profile.tokens.fp);
            const char *sync_env = getenv("DS4_PROFILE_SYNC");
            if (!(sync_env && *sync_env && strcmp(sync_env, "0") != 0)) {
                /* Prime IOReport subscription once at startup so the first decode
                 * token never waits behind libIOReport initialization. */
                gpu_counters_reading prime = {0, 0, -1, 0};
                (void)gpu_counters_read(&prime);
                int inline_ok = 1;
                for (uint32_t i = 0; i < DS4_PROFILE_QUEUE_CAP; i++) {
                    g_profile.jobs[i].inline_events =
                        malloc(sizeof(ds4_profile_event) * DS4_PROFILE_INLINE_EVENTS);
                    if (!g_profile.jobs[i].inline_events) inline_ok = 0;
                }
                if (inline_ok &&
                    pthread_mutex_init(&g_profile.queue_mu, NULL) == 0 &&
                    pthread_cond_init(&g_profile.queue_cv, NULL) == 0 &&
                    pthread_cond_init(&g_profile.drain_cv, NULL) == 0 &&
                    pthread_create(&g_profile.writer_thread, NULL, ds4_profile_writer_main, NULL) == 0) {
                    g_profile.async_mode = 1;
                    atexit(ds4_profile_atexit_drain);
                }
            }
        }
        g_profile.state = ok ? 1 : -1;
    }
    os_unfair_lock_unlock(&init);
    return g_profile.state > 0;
}

static ds4_profile_event *ds4_profile_slot(void) {
    if (g_profile.count == DS4_PROFILE_EVENT_CAP) {
        g_profile.dropped++;
        return NULL;
    }
    return &g_profile.events[g_profile.count++];
}

void ds4_profile_batch(uint64_t commit_ns, const char *label, int keepalive,
                       double kernel_start, double kernel_end,
                       double gpu_start, double gpu_end) {
    if (!ds4_profile_on()) return;
    const uint64_t done = ds4_profile_now();
    os_unfair_lock_lock(&g_profile.lock);
    ds4_profile_event *e = ds4_profile_slot();
    if (e) {
        e->kind = DS4_PROFILE_BATCH;
        e->keepalive = keepalive != 0;
        e->t0 = commit_ns;
        e->t1 = done;
        e->kernel0 = (uint64_t)(kernel_start * 1e9);
        e->kernel1 = (uint64_t)(kernel_end * 1e9);
        e->gpu0 = (uint64_t)(gpu_start * 1e9);
        e->gpu1 = (uint64_t)(gpu_end * 1e9);
        ds4_profile_text(e->label, sizeof(e->label), label);
    }
    os_unfair_lock_unlock(&g_profile.lock);
}

void ds4_profile_read(uint64_t t0, uint64_t t1, uint64_t offset, uint64_t bytes) {
    if (!ds4_profile_on()) return;
    for (uint32_t i = 0; i < g_profile_withheld_count; i++) {
        if (offset >= g_profile_withheld[i].offset &&
            offset - g_profile_withheld[i].offset < g_profile_withheld[i].bytes) {
            offset = 0;
            break;
        }
    }
    os_unfair_lock_lock(&g_profile.lock);
    ds4_profile_event *e = ds4_profile_slot();
    if (e) {
        e->kind = DS4_PROFILE_READ;
        e->t0 = t0;
        e->t1 = t1;
        e->kernel0 = offset;
        e->kernel1 = bytes;
    }
    os_unfair_lock_unlock(&g_profile.lock);
}

void ds4_profile_wait(uint64_t t0, uint64_t t1, const char *label) {
    if (!ds4_profile_on()) return;
    os_unfair_lock_lock(&g_profile.lock);
    ds4_profile_event *e = ds4_profile_slot();
    if (e) {
        e->kind = DS4_PROFILE_WAIT;
        e->t0 = t0;
        e->t1 = t1;
        ds4_profile_text(e->label, sizeof(e->label), label);
    }
    os_unfair_lock_unlock(&g_profile.lock);
}

void ds4_profile_layer(uint32_t layer) {
    if (!ds4_profile_on()) return;
    const uint64_t now = ds4_profile_now();
    os_unfair_lock_lock(&g_profile.lock);
    ds4_profile_event *e = ds4_profile_slot();
    if (e) {
        e->kind = DS4_PROFILE_LAYER;
        e->layer = layer;
        e->t0 = now;
    }
    os_unfair_lock_unlock(&g_profile.lock);
}

void ds4_profile_prefill_layer(uint32_t layer, uint32_t pos, uint32_t rows, int encoder_resident,
                               uint64_t t_start, uint64_t map_ns, uint64_t engram_ns,
                               uint64_t encode_ns, uint64_t drain_ns, uint64_t seed_ns) {
    if (!ds4_profile_on()) return;
    os_unfair_lock_lock(&g_profile.lock);
    ds4_profile_event *e = ds4_profile_slot();
    if (e) {
        e->kind = DS4_PROFILE_PREFILL_LAYER;
        e->keepalive = encoder_resident != 0;
        e->layer = layer;
        e->pos = pos;
        e->rows = rows;
        e->t0 = t_start;
        e->t1 = map_ns;
        e->gpu0 = engram_ns;
        e->gpu1 = encode_ns;
        e->kernel0 = drain_ns;
        e->kernel1 = seed_ns;
    }
    os_unfair_lock_unlock(&g_profile.lock);
}

static void ds4_profile_meta_lock(void) {
    if (g_profile.async_mode) {
        pthread_mutex_lock(&g_profile.queue_mu);
        ds4_profile_drain_locked();
    } else {
        os_unfair_lock_lock(&g_profile.segment_lock);
    }
}

static void ds4_profile_meta_unlock(void) {
    if (g_profile.async_mode) {
        pthread_mutex_unlock(&g_profile.queue_mu);
    } else {
        os_unfair_lock_unlock(&g_profile.segment_lock);
    }
}

void ds4_profile_engine_info(const ds4_profile_engine_meta *meta) {
    if (!meta || !ds4_profile_on()) return;
    struct timespec wall;
    clock_gettime(CLOCK_REALTIME, &wall);
    ds4_profile_meta_lock();
    if (g_profile.tokens.fp) {
        uint64_t bytes = 0;
        int n = fprintf(g_profile.tokens.fp,
            "{\"k\":\"engine\",\"pid\":%d,\"ts\":%lld.%03ld,\"model\":",
            (int)getpid(), (long long)wall.tv_sec, wall.tv_nsec / 1000000);
        if (n > 0) bytes += (uint64_t)n;
        bytes += ds4_profile_write_json_str(g_profile.tokens.fp, ds4_profile_basename(meta->model_path));
        n = fputs(",\"model_name\":", g_profile.tokens.fp);
        if (n >= 0) bytes += 14u;
        bytes += ds4_profile_write_json_str(g_profile.tokens.fp, meta->model_name);
        n = fputs(",\"backend\":", g_profile.tokens.fp);
        if (n >= 0) bytes += 11u;
        bytes += ds4_profile_write_json_str(g_profile.tokens.fp, meta->backend);
        n = fprintf(g_profile.tokens.fp,
            ",\"model_bytes\":%llu,\"layers\":%u,\"experts\":%u,\"experts_used\":%u,"
            "\"expert_bytes\":%llu,\"ctx\":%d,\"power\":%d,\"prefill_chunk\":%u,"
            "\"ssd_streaming\":%d,\"cache_experts\":%u,\"cache_decode_ext\":%u,"
            "\"cache_prefill_keep\":%u}\n",
            (unsigned long long)meta->model_bytes, meta->layers, meta->experts, meta->experts_used,
            (unsigned long long)meta->expert_bytes, meta->ctx, meta->power_percent,
            meta->prefill_chunk, meta->ssd_streaming ? 1 : 0, meta->cache_experts,
            meta->cache_decode_ext, meta->cache_prefill_keep);
        if (n > 0) bytes += (uint64_t)n;
        g_profile.tokens.bytes += bytes;
        fflush(g_profile.tokens.fp);
        ds4_profile_rotate(&g_profile.tokens);
    }
    ds4_profile_meta_unlock();
}

void ds4_profile_steering_info(const char *path, uint32_t site, float strength, int positive_only) {
    if (!path || !*path || !ds4_profile_on()) return;
    static char last_path[256];
    static uint32_t last_site;
    static float last_strength;
    static int last_pos_only = -1;
    const char *base = ds4_profile_basename(path);
    struct timespec wall;
    clock_gettime(CLOCK_REALTIME, &wall);
    ds4_profile_meta_lock();
    if (last_pos_only == (positive_only ? 1 : 0) &&
        last_site == site &&
        last_strength == strength &&
        base && strcmp(last_path, base) == 0) {
        ds4_profile_meta_unlock();
        return;
    }
    snprintf(last_path, sizeof(last_path), "%s", base ? base : "");
    last_site = site;
    last_strength = strength;
    last_pos_only = positive_only ? 1 : 0;
    if (g_profile.tokens.fp) {
        uint64_t bytes = 0;
        int n = fprintf(g_profile.tokens.fp,
            "{\"k\":\"steering\",\"pid\":%d,\"ts\":%lld.%03ld,\"file\":",
            (int)getpid(), (long long)wall.tv_sec, wall.tv_nsec / 1000000);
        if (n > 0) bytes += (uint64_t)n;
        bytes += ds4_profile_write_json_str(g_profile.tokens.fp, base);
        n = fprintf(g_profile.tokens.fp,
            ",\"site\":%u,\"strength\":%.6g,\"positive_only\":%d}\n",
            site, (double)strength, positive_only ? 1 : 0);
        if (n > 0) bytes += (uint64_t)n;
        g_profile.tokens.bytes += bytes;
        fflush(g_profile.tokens.fp);
        ds4_profile_rotate(&g_profile.tokens);
    }
    ds4_profile_meta_unlock();
}

void ds4_profile_pick(uint32_t layer, const int32_t *ids, uint32_t n_ids, uint32_t missing_mask) {
    if (!ds4_profile_on() || !ids) return;
    const uint64_t now = ds4_profile_now();
    if (n_ids > DS4_PROFILE_PICK_IDS) n_ids = DS4_PROFILE_PICK_IDS;
    if (layer < g_profile_token_routed_layers) n_ids = 0;
    os_unfair_lock_lock(&g_profile.lock);
    ds4_profile_event *e = ds4_profile_slot();
    if (e) {
        e->kind = DS4_PROFILE_PICK;
        e->layer = layer;
        e->t0 = now;
        e->kernel1 = missing_mask;
        e->n_ids = (uint8_t)n_ids;
        for (uint32_t i = 0; i < n_ids; i++) e->ids[i] = (uint16_t)ids[i];
    }
    os_unfair_lock_unlock(&g_profile.lock);
}

void ds4_profile_prefill_picks(uint32_t layer, const uint32_t *frequency, uint32_t n_expert) {
    if (!ds4_profile_on() || !frequency || layer < g_profile_token_routed_layers) return;
    const uint64_t now = ds4_profile_now();
    if (n_expert > DS4_PROFILE_EXPERT_CAP) n_expert = DS4_PROFILE_EXPERT_CAP;
    os_unfair_lock_lock(&g_profile.lock);
    if (g_profile.prefill_count == DS4_PROFILE_PREFILL_CAP) {
        g_profile.dropped++;
    } else {
        ds4_profile_prefill *p = &g_profile.prefill[g_profile.prefill_count++];
        p->layer = layer;
        p->t = now;
        memset(p->count, 0, sizeof(p->count));
        for (uint32_t i = 0; i < n_expert; i++)
            p->count[i] = frequency[i] > UINT16_MAX ? UINT16_MAX : (uint16_t)frequency[i];
    }
    os_unfair_lock_unlock(&g_profile.lock);
}

void ds4_profile_evict(uint32_t layer, uint32_t expert, uint32_t hotness, int counted) {
    if (!ds4_profile_on()) return;
    const uint64_t now = ds4_profile_now();
    os_unfair_lock_lock(&g_profile.lock);
    ds4_profile_event *e = ds4_profile_slot();
    if (e) {
        e->kind = DS4_PROFILE_EVICT;
        e->keepalive = counted != 0;
        e->layer = layer;
        e->t0 = now;
        e->kernel0 = layer < g_profile_token_routed_layers ? UINT64_MAX : expert;
        e->kernel1 = hotness;
    }
    os_unfair_lock_unlock(&g_profile.lock);
}

static int ds4_profile_span_cmp(const void *a, const void *b) {
    const ds4_profile_span *x = a, *y = b;
    return x->t0 < y->t0 ? -1 : x->t0 > y->t0;
}

/* Total time covered by at least one span. */
static uint64_t ds4_profile_union(ds4_profile_span *s, uint32_t n) {
    if (!n) return 0;
    qsort(s, n, sizeof(*s), ds4_profile_span_cmp);
    uint64_t total = 0, t0 = s[0].t0, t1 = s[0].t1;
    for (uint32_t i = 1; i < n; i++) {
        if (s[i].t0 > t1) {
            total += t1 - t0;
            t0 = s[i].t0;
            t1 = s[i].t1;
        } else if (s[i].t1 > t1) {
            t1 = s[i].t1;
        }
    }
    return total + (t1 - t0);
}

static double ds4_profile_us(uint64_t t, uint64_t origin) {
    return ((double)t - (double)origin) / 1000.0;
}

static void ds4_profile_write_job(const ds4_profile_job *job, const gpu_counters_reading *clock, int have_clock) {
    if (!job->open || !g_profile.tokens.fp || !g_profile.detail.fp) return;

    const uint64_t t0 = job->seg_t0, seg = job->seg, now = job->now;
    const uint32_t n = job->n, n_prefill = job->n_prefill;
    const ds4_profile_event *ev = job->events;
    ds4_profile_span *spans = g_profile.spans;
    uint32_t batches = 0, reads = 0, waits = 0, n_gpu = 0, n_read = 0, n_any = 0;
    uint64_t gpu_sum = 0, read_sum = 0, read_bytes = 0, wait_gpu = 0, wait_other = 0, queue = 0;

    FILE *fp = g_profile.detail.fp;
    for (uint32_t i = 0; i < n; i++) {
        const ds4_profile_event *e = &ev[i];
        int w = 0;
        if (e->kind == DS4_PROFILE_BATCH) {
            if (!e->keepalive) {
                batches++;
                if (e->gpu1 > e->gpu0) {
                    gpu_sum += e->gpu1 - e->gpu0;
                    spans[n_gpu++] = (ds4_profile_span){e->gpu0, e->gpu1};
                }
                if (e->gpu0 > e->t0) queue += e->gpu0 - e->t0;
            }
            w = fprintf(fp, "{\"seg\":%llu,\"k\":\"batch\",\"label\":\"%s\",\"keepalive\":%d,"
                "\"commit\":%.1f,\"kernel0\":%.1f,\"kernel1\":%.1f,\"gpu0\":%.1f,\"gpu1\":%.1f,\"done\":%.1f}\n",
                (unsigned long long)seg, e->label, e->keepalive,
                ds4_profile_us(e->t0, t0), ds4_profile_us(e->kernel0, t0), ds4_profile_us(e->kernel1, t0),
                ds4_profile_us(e->gpu0, t0), ds4_profile_us(e->gpu1, t0), ds4_profile_us(e->t1, t0));
        } else if (e->kind == DS4_PROFILE_READ) {
            reads++;
            read_sum += e->t1 - e->t0;
            read_bytes += e->kernel1;
            w = fprintf(fp, "{\"seg\":%llu,\"k\":\"read\",\"t0\":%.1f,\"t1\":%.1f,\"offset\":%llu,\"bytes\":%llu}\n",
                (unsigned long long)seg, ds4_profile_us(e->t0, t0), ds4_profile_us(e->t1, t0),
                (unsigned long long)e->kernel0, (unsigned long long)e->kernel1);
        } else if (e->kind == DS4_PROFILE_WAIT) {
            waits++;
            if (!strcmp(e->label, "engram")) wait_other += e->t1 - e->t0;
            else wait_gpu += e->t1 - e->t0;
            w = fprintf(fp, "{\"seg\":%llu,\"k\":\"wait\",\"label\":\"%s\",\"t0\":%.1f,\"t1\":%.1f}\n",
                (unsigned long long)seg, e->label, ds4_profile_us(e->t0, t0), ds4_profile_us(e->t1, t0));
        } else if (e->kind == DS4_PROFILE_PICK) {
            char ids[DS4_PROFILE_PICK_IDS * 6 + 1];
            int len = 0;
            for (uint32_t j = 0; j < e->n_ids; j++)
                len += snprintf(ids + len, sizeof(ids) - (size_t)len, j ? ",%u" : "%u", e->ids[j]);
            ids[len] = 0;
            w = fprintf(fp, "{\"seg\":%llu,\"k\":\"pick\",\"layer\":%u,\"t\":%.1f,\"ids\":[%s],\"miss\":%llu}\n",
                (unsigned long long)seg, e->layer, ds4_profile_us(e->t0, t0), ids,
                (unsigned long long)e->kernel1);
        } else if (e->kind == DS4_PROFILE_EVICT) {
            char expert[24] = "null";
            if (e->kernel0 != UINT64_MAX)
                snprintf(expert, sizeof(expert), "%llu", (unsigned long long)e->kernel0);
            w = fprintf(fp, "{\"seg\":%llu,\"k\":\"evict\",\"layer\":%u,\"expert\":%s,\"hot\":%llu,\"counted\":%d,\"t\":%.1f}\n",
                (unsigned long long)seg, e->layer, expert,
                (unsigned long long)e->kernel1, e->keepalive, ds4_profile_us(e->t0, t0));
        } else if (e->kind == DS4_PROFILE_PREFILL_LAYER) {
            w = fprintf(fp, "{\"seg\":%llu,\"k\":\"prefill_layer\",\"layer\":%u,\"pos\":%u,\"rows\":%u,"
                "\"enc_res\":%d,\"t\":%.1f,\"map_ms\":%.3f,\"engram_ms\":%.3f,"
                "\"encode_ms\":%.3f,\"drain_ms\":%.3f,\"seed_ms\":%.3f}\n",
                (unsigned long long)seg, e->layer, e->pos, e->rows, e->keepalive,
                ds4_profile_us(e->t0, t0),
                e->t1 / 1e6, e->gpu0 / 1e6, e->gpu1 / 1e6, e->kernel0 / 1e6, e->kernel1 / 1e6);
        } else {
            w = fprintf(fp, "{\"seg\":%llu,\"k\":\"layer\",\"layer\":%u,\"t\":%.1f}\n",
                (unsigned long long)seg, e->layer, ds4_profile_us(e->t0, t0));
        }
        if (w > 0) g_profile.detail.bytes += (uint64_t)w;
    }
    for (uint32_t i = 0; i < n_prefill; i++) {
        const ds4_profile_prefill *p = &job->prefill[i];
        int w = fprintf(fp, "{\"seg\":%llu,\"k\":\"pfill\",\"layer\":%u,\"t\":%.1f,\"e\":[",
            (unsigned long long)seg, p->layer, ds4_profile_us(p->t, t0));
        for (uint32_t j = 0, first = 1; j < DS4_PROFILE_EXPERT_CAP; j++)
            if (p->count[j]) { w += fprintf(fp, first ? "%u" : ",%u", j); first = 0; }
        w += fprintf(fp, "],\"c\":[");
        for (uint32_t j = 0, first = 1; j < DS4_PROFILE_EXPERT_CAP; j++)
            if (p->count[j]) { w += fprintf(fp, first ? "%u" : ",%u", p->count[j]); first = 0; }
        w += fprintf(fp, "]}\n");
        if (w > 0) g_profile.detail.bytes += (uint64_t)w;
    }
    fflush(fp);

    /* gpu: time the GPU was executing. read: time an expert read was in
     * flight. busy: time either was true. idle: neither, so host work or
     * hand-off latency. */
    const uint64_t gpu = ds4_profile_union(spans, n_gpu);
    n_any = n_gpu;
    for (uint32_t i = 0; i < n; i++)
        if (ev[i].kind == DS4_PROFILE_READ) spans[n_any++] = (ds4_profile_span){ev[i].t0, ev[i].t1};
    const uint64_t busy = ds4_profile_union(spans, n_any);
    for (uint32_t i = 0; i < n; i++)
        if (ev[i].kind == DS4_PROFILE_READ) spans[n_read++] = (ds4_profile_span){ev[i].t0, ev[i].t1};
    const uint64_t read = ds4_profile_union(spans, n_read);
    const uint64_t wall = now - t0;

    char gpu_clock[96] = "\"gpu_mhz\":null,\"gpu_active\":null,\"gpu_w\":null";
    if (have_clock) {
        if (clock->watts >= 0)
            snprintf(gpu_clock, sizeof(gpu_clock), "\"gpu_mhz\":%.0f,\"gpu_active\":%.3f,\"gpu_w\":%.2f",
                     clock->mhz, clock->active, clock->watts);
        else
            snprintf(gpu_clock, sizeof(gpu_clock), "\"gpu_mhz\":%.0f,\"gpu_active\":%.3f,\"gpu_w\":null",
                     clock->mhz, clock->active);
    }
    const uint64_t prof = job->prof_ns ? job->prof_ns : (ds4_profile_now() - now);
    const int w = fprintf(g_profile.tokens.fp,
        "{\"seg\":%llu,\"k\":\"%s\",\"req\":\"%s\",\"completion\":%d,\"pos\":%d,\"ts\":%lld.%03ld,"
        "\"wall_ms\":%.3f,\"gpu_ms\":%.3f,\"read_ms\":%.3f,\"busy_ms\":%.3f,\"idle_ms\":%.3f,"
        "\"gpu_sum_ms\":%.3f,\"read_sum_ms\":%.3f,\"read_mb\":%.2f,\"gpu_wait_ms\":%.3f,"
        "\"engram_wait_ms\":%.3f,\"queue_ms\":%.3f,\"batches\":%u,\"reads\":%u,\"waits\":%u,"
        "\"events\":%u,\"dropped\":%llu,%s,\"prof_us\":%.1f}\n",
        (unsigned long long)seg, job->open == 2 ? "token" : "prefill", job->request,
        job->completion, job->pos, (long long)job->ts.tv_sec, job->ts.tv_nsec / 1000000,
        wall / 1e6, gpu / 1e6, read / 1e6, busy / 1e6, wall > busy ? (wall - busy) / 1e6 : 0.0,
        gpu_sum / 1e6, read_sum / 1e6, read_bytes / 1048576.0, wait_gpu / 1e6,
        wait_other / 1e6, queue / 1e6, batches, reads, waits, n,
        (unsigned long long)job->dropped, gpu_clock, prof / 1e3);
    if (w > 0) g_profile.tokens.bytes += (uint64_t)w;
    fflush(g_profile.tokens.fp);
    ds4_profile_rotate(&g_profile.tokens);
    ds4_profile_rotate(&g_profile.detail);
}

static void *ds4_profile_writer_main(void *arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&g_profile.queue_mu);
        while (g_profile.q_count == 0 && !g_profile.writer_stop) {
            pthread_cond_wait(&g_profile.queue_cv, &g_profile.queue_mu);
        }
        if (g_profile.q_count == 0 && g_profile.writer_stop) {
            pthread_mutex_unlock(&g_profile.queue_mu);
            break;
        }
        const uint32_t idx = g_profile.q_head;
        ds4_profile_job job = g_profile.jobs[idx];
        g_profile.writer_busy = 1;
        pthread_mutex_unlock(&g_profile.queue_mu);

        gpu_counters_reading clock = {0, 0, -1, 0};
        const int have_clock = gpu_counters_read(&clock);
        ds4_profile_write_job(&job, &clock, have_clock);
        if (job.events && job.events != job.inline_events) free(job.events);
        if (job.prefill) free(job.prefill);

        pthread_mutex_lock(&g_profile.queue_mu);
        g_profile.jobs[idx].events = NULL;
        g_profile.jobs[idx].prefill = NULL;
        g_profile.q_head = (g_profile.q_head + 1u) % DS4_PROFILE_QUEUE_CAP;
        g_profile.q_count--;
        g_profile.writer_busy = 0;
        pthread_cond_broadcast(&g_profile.drain_cv);
        pthread_mutex_unlock(&g_profile.queue_mu);
    }
    return NULL;
}

static void ds4_profile_drain_locked(void) {
    while (g_profile.q_count > 0 || g_profile.writer_busy) {
        pthread_cond_wait(&g_profile.drain_cv, &g_profile.queue_mu);
    }
}

/* Close the open segment at `now` and write it. Events recorded outside a
 * segment (idle keepalives) are discarded. */
static void ds4_profile_close(uint64_t now, int wait_drain) {
    if (g_profile.async_mode) {
        pthread_mutex_lock(&g_profile.queue_mu);
        while (g_profile.q_count == DS4_PROFILE_QUEUE_CAP) {
            pthread_cond_wait(&g_profile.drain_cv, &g_profile.queue_mu);
        }
        const uint32_t idx = g_profile.q_tail;
        ds4_profile_job *job = &g_profile.jobs[idx];
        os_unfair_lock_lock(&g_profile.lock);
        const uint32_t n = g_profile.count;
        const uint64_t dropped = g_profile.dropped;
        const uint32_t n_prefill = g_profile.prefill_count;
        ds4_profile_event *ev_dst = NULL;
        ds4_profile_prefill *pf_dst = NULL;
        if (g_profile.open && n) {
            ev_dst = (n <= DS4_PROFILE_INLINE_EVENTS)
                ? job->inline_events
                : malloc(sizeof(ds4_profile_event) * n);
            if (ev_dst) memcpy(ev_dst, g_profile.events, sizeof(ds4_profile_event) * n);
        }
        if (g_profile.open && n_prefill) {
            pf_dst = malloc(sizeof(ds4_profile_prefill) * n_prefill);
            if (pf_dst) memcpy(pf_dst, g_profile.prefill, sizeof(ds4_profile_prefill) * n_prefill);
        }
        g_profile.count = 0;
        g_profile.prefill_count = 0;
        g_profile.dropped = 0;
        os_unfair_lock_unlock(&g_profile.lock);

        job->events = ev_dst;
        job->prefill = pf_dst;
        job->n = ev_dst ? n : 0;
        job->n_prefill = pf_dst ? n_prefill : 0;
        job->dropped = dropped + ((g_profile.open && n && !ev_dst) ? n : 0);
        job->open = g_profile.open;
        job->completion = g_profile.completion;
        job->pos = g_profile.pos;
        job->seg = g_profile.seg;
        job->seg_t0 = g_profile.seg_t0;
        job->now = now;
        clock_gettime(CLOCK_REALTIME, &job->ts);
        memcpy(job->request, g_profile.request, sizeof(job->request));
        const uint64_t done_ns = ds4_profile_now();
        job->prof_ns = done_ns > now ? (done_ns - now) : 1u;

        g_profile.q_tail = (g_profile.q_tail + 1u) % DS4_PROFILE_QUEUE_CAP;
        g_profile.q_count++;
        pthread_cond_signal(&g_profile.queue_cv);
        if (wait_drain) ds4_profile_drain_locked();
        pthread_mutex_unlock(&g_profile.queue_mu);
        return;
    }

    /* Read at every boundary so each reading spans exactly one segment; the
     * read is inside prof_us. */
    gpu_counters_reading clock = {0, 0, -1, 0};
    const int have_clock = gpu_counters_read(&clock);
    os_unfair_lock_lock(&g_profile.lock);
    const uint32_t n = g_profile.count;
    const uint64_t dropped = g_profile.dropped;
    const uint32_t n_prefill = g_profile.prefill_count;
    if (g_profile.open) {
        memcpy(g_profile.flush, g_profile.events, sizeof(ds4_profile_event) * n);
        memcpy(g_profile.prefill_flush, g_profile.prefill, sizeof(ds4_profile_prefill) * n_prefill);
    }
    g_profile.count = 0;
    g_profile.prefill_count = 0;
    g_profile.dropped = 0;
    os_unfair_lock_unlock(&g_profile.lock);
    if (!g_profile.open || !g_profile.tokens.fp || !g_profile.detail.fp) return;

    ds4_profile_job job = {0};
    job.events = g_profile.flush;
    job.prefill = g_profile.prefill_flush;
    job.n = n;
    job.n_prefill = n_prefill;
    job.dropped = dropped;
    job.open = g_profile.open;
    job.completion = g_profile.completion;
    job.pos = g_profile.pos;
    job.seg = g_profile.seg;
    job.seg_t0 = g_profile.seg_t0;
    job.now = now;
    clock_gettime(CLOCK_REALTIME, &job.ts);
    memcpy(job.request, g_profile.request, sizeof(job.request));
    ds4_profile_write_job(&job, &clock, have_clock);
}

/* One generation at a time is assumed: a second concurrent request would
 * interleave its segments with the first. */
static void ds4_profile_begin(int open, int completion, int pos, const char *request_id) {
    const uint64_t now = ds4_profile_now();
    os_unfair_lock_lock(&g_profile.segment_lock);
    ds4_profile_close(now, open == 0);
    if (request_id) ds4_profile_text(g_profile.request, sizeof(g_profile.request), request_id);
    g_profile.open = open;
    g_profile.completion = completion;
    g_profile.pos = pos;
    g_profile.seg++;
    g_profile.seg_t0 = now;
    os_unfair_lock_unlock(&g_profile.segment_lock);
}

void ds4_profile_request_begin(const char *request_id) {
    if (ds4_profile_on()) ds4_profile_begin(1, -1, -1, request_id ? request_id : "");
}

void ds4_profile_token(int completion, int pos) {
    if (ds4_profile_on()) ds4_profile_begin(2, completion, pos, NULL);
}

void ds4_profile_request_end(void) {
    if (ds4_profile_on()) ds4_profile_begin(0, 0, 0, NULL);
}

#endif /* DS4_PROFILE_IMPLEMENTATION */
#endif
