#include "ds4_kvstore.h"

/* Shared disk KV checkpoint file support.
 *
 * The low-level file layout and payload helpers are intentionally shared.  The
 * ds4-server still owns the automatic byte-prefix cache policy built on top of
 * this file; ds4-agent uses only the same durable format for explicit sessions,
 * with its own policy in ds4_agent.c.  Protocol-specific extras, such as the
 * server's tool-id -> exact DSML trailer, are attached through trailer hooks and
 * still live with the protocol code that owns those mappings. */

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define KV_CACHE_MAGIC0 'K'
#define KV_CACHE_MAGIC1 'V'
#define KV_CACHE_MAGIC2 'C'
#define KV_CACHE_VERSION 1u
/* Header byte 20 carries the graph-payload ABI.  It is separate from the outer
 * file version because the KVC envelope can remain stable while the serialized
 * ds4_session internals become unsafe to restore across runtime changes. */
#define KV_CACHE_PAYLOAD_ABI 2u
#define KV_CACHE_DEFAULT_MIN_TOKENS 512
#define KV_CACHE_DEFAULT_COLD_MAX_TOKENS 30000
/* Tokenizers may merge text across the prompt boundary. Trimming a small tail
 * still improves the cheap token-prefix path, while text-prefix lookup handles
 * cases where canonical prompt tokenization spells the same bytes differently.
 * The 2048 alignment also matches the backend prefill chunk schedule, which
 * keeps compressor row finalization identical to a cold full prompt. */
#define KV_CACHE_DEFAULT_BOUNDARY_TRIM_TOKENS 32
#define KV_CACHE_DEFAULT_BOUNDARY_ALIGN_TOKENS 2048
#define KV_CACHE_DEFAULT_CONTINUED_INTERVAL_TOKENS 10000
/* Pressure eviction is least-recently-used. Reason and hit metadata remain in
 * the durable format for compatibility and diagnostics, but must not let an old
 * checkpoint outrank a newly saved or loaded active conversation. */

typedef struct {
    char *ptr;
    size_t len;
    size_t cap;
} kv_buf;

static void kv_die(const char *msg) {
    fprintf(stderr, "ds4-kvstore: %s\n", msg);
    exit(1);
}

static void *kv_xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) kv_die("out of memory");
    return p;
}

static void *kv_xrealloc(void *p, size_t n) {
    p = realloc(p, n ? n : 1);
    if (!p) kv_die("out of memory");
    return p;
}

static char *kv_xstrdup(const char *s) {
    size_t n = strlen(s);
    char *p = kv_xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

static void kv_buf_reserve(kv_buf *b, size_t add) {
    if (add > SIZE_MAX - b->len - 1) kv_die("buffer overflow");
    size_t need = b->len + add + 1;
    if (need <= b->cap) return;
    size_t cap = b->cap ? b->cap * 2 : 256;
    while (cap < need) cap *= 2;
    b->ptr = kv_xrealloc(b->ptr, cap);
    b->cap = cap;
}

static void kv_buf_append(kv_buf *b, const void *p, size_t n) {
    kv_buf_reserve(b, n);
    memcpy(b->ptr + b->len, p, n);
    b->len += n;
    b->ptr[b->len] = '\0';
}

static void kv_buf_putc(kv_buf *b, char c) {
    kv_buf_append(b, &c, 1);
}

static void kv_buf_puts(kv_buf *b, const char *s) {
    kv_buf_append(b, s, strlen(s));
}

static void kv_buf_printf(kv_buf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) kv_die("vsnprintf failed");
    kv_buf_reserve(b, (size_t)n);
    vsnprintf(b->ptr + b->len, b->cap - b->len, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)n;
}

static char *kv_buf_take(kv_buf *b) {
    if (!b->ptr) return kv_xstrdup("");
    char *p = b->ptr;
    memset(b, 0, sizeof(*b));
    return p;
}

static double kv_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1000000000.0;
}

static const char *kv_log_name(const ds4_kvstore *kc) {
    return kc && kc->log_name ? kc->log_name : "ds4";
}

static void kv_logf(ds4_kvstore *kc, ds4_kvstore_log_type type,
                    const char *fmt, ...) {
    if (!kc || !kc->log) return;
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n < 0) {
        va_end(ap2);
        return;
    }
    char *msg = kv_xmalloc((size_t)n + 1);
    vsnprintf(msg, (size_t)n + 1, fmt, ap2);
    va_end(ap2);
    kc->log(kc->log_ud, type, msg);
    free(msg);
}

ds4_kvstore_options ds4_kvstore_default_options(void) {
    return (ds4_kvstore_options){
        .min_tokens = KV_CACHE_DEFAULT_MIN_TOKENS,
        .cold_max_tokens = KV_CACHE_DEFAULT_COLD_MAX_TOKENS,
        .continued_interval_tokens = KV_CACHE_DEFAULT_CONTINUED_INTERVAL_TOKENS,
        .boundary_trim_tokens = KV_CACHE_DEFAULT_BOUNDARY_TRIM_TOKENS,
        .boundary_align_tokens = KV_CACHE_DEFAULT_BOUNDARY_ALIGN_TOKENS,
    };
}

uint8_t ds4_kvstore_reason_code(const char *reason) {
    if (!reason) return DS4_KVSTORE_REASON_UNKNOWN;
    if (!strcmp(reason, "cold")) return DS4_KVSTORE_REASON_COLD;
    if (!strcmp(reason, "continued")) return DS4_KVSTORE_REASON_CONTINUED;
    if (!strcmp(reason, "evict")) return DS4_KVSTORE_REASON_EVICT;
    if (!strcmp(reason, "shutdown")) return DS4_KVSTORE_REASON_SHUTDOWN;
    if (!strcmp(reason, "checkpoint")) return DS4_KVSTORE_REASON_CHECKPOINT;
    if (!strcmp(reason, "agent-system")) return DS4_KVSTORE_REASON_AGENT_SYSTEM;
    if (!strcmp(reason, "agent-session")) return DS4_KVSTORE_REASON_AGENT_SESSION;
    return DS4_KVSTORE_REASON_UNKNOWN;
}

const char *ds4_kvstore_key_kind(uint8_t ext_flags) {
    if (ext_flags & DS4_KVSTORE_EXT_RESPONSES_VISIBLE) return "responses-visible";
    if (ext_flags & DS4_KVSTORE_EXT_THINKING_VISIBLE) return "thinking-visible";
    return "token-text";
}

void ds4_kvstore_le_put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static void kv_le_put64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i));
}

uint32_t ds4_kvstore_le_get32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t kv_le_get64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | p[i];
    return v;
}

typedef struct {
    uint32_t h[5];
    uint64_t bytes;
    uint8_t block[64];
    size_t used;
} sha1_ctx;

static uint32_t rol32(uint32_t v, int n) {
    return (v << n) | (v >> (32 - n));
}

static void sha1_transform(sha1_ctx *c, const uint8_t block[64]) {
    uint32_t w[80];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)block[i * 4] << 24) |
               ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) |
               (uint32_t)block[i * 4 + 3];
    }
    for (int i = 16; i < 80; i++)
        w[i] = rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);

    uint32_t a = c->h[0], b = c->h[1], d = c->h[3], e = c->h[4];
    uint32_t cc = c->h[2];
    for (int i = 0; i < 80; i++) {
        uint32_t f, k;
        if (i < 20) {
            f = (b & cc) | ((~b) & d);
            k = 0x5a827999u;
        } else if (i < 40) {
            f = b ^ cc ^ d;
            k = 0x6ed9eba1u;
        } else if (i < 60) {
            f = (b & cc) | (b & d) | (cc & d);
            k = 0x8f1bbcdcu;
        } else {
            f = b ^ cc ^ d;
            k = 0xca62c1d6u;
        }
        uint32_t tmp = rol32(a, 5) + f + e + k + w[i];
        e = d;
        d = cc;
        cc = rol32(b, 30);
        b = a;
        a = tmp;
    }
    c->h[0] += a;
    c->h[1] += b;
    c->h[2] += cc;
    c->h[3] += d;
    c->h[4] += e;
}

static void sha1_init(sha1_ctx *c) {
    c->h[0] = 0x67452301u;
    c->h[1] = 0xefcdab89u;
    c->h[2] = 0x98badcfeu;
    c->h[3] = 0x10325476u;
    c->h[4] = 0xc3d2e1f0u;
    c->bytes = 0;
    c->used = 0;
}

static void sha1_update(sha1_ctx *c, const void *ptr, size_t len) {
    const uint8_t *p = ptr;
    c->bytes += len;
    while (len != 0) {
        size_t n = 64 - c->used;
        if (n > len) n = len;
        memcpy(c->block + c->used, p, n);
        c->used += n;
        p += n;
        len -= n;
        if (c->used == 64) {
            sha1_transform(c, c->block);
            c->used = 0;
        }
    }
}

static void sha1_final(sha1_ctx *c, uint8_t out[20]) {
    uint64_t bits = c->bytes * 8;
    uint8_t one = 0x80;
    uint8_t zero = 0;
    sha1_update(c, &one, 1);
    while (c->used != 56) sha1_update(c, &zero, 1);
    uint8_t len[8];
    for (int i = 0; i < 8; i++) len[7 - i] = (uint8_t)(bits >> (8 * i));
    sha1_update(c, len, sizeof(len));
    for (int i = 0; i < 5; i++) {
        out[i * 4] = (uint8_t)(c->h[i] >> 24);
        out[i * 4 + 1] = (uint8_t)(c->h[i] >> 16);
        out[i * 4 + 2] = (uint8_t)(c->h[i] >> 8);
        out[i * 4 + 3] = (uint8_t)c->h[i];
    }
}

static void hex20(const uint8_t in[20], char out[41]) {
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < 20; i++) {
        out[i * 2] = hex[in[i] >> 4];
        out[i * 2 + 1] = hex[in[i] & 15];
    }
    out[40] = '\0';
}

void ds4_kvstore_sha1_bytes_hex(const void *ptr, size_t len, char out[41]) {
    sha1_ctx c;
    sha1_init(&c);
    sha1_update(&c, ptr, len);
    uint8_t digest[20];
    sha1_final(&c, digest);
    hex20(digest, out);
}

bool ds4_kvstore_sha_hex_name(const char *name, char sha[41]) {
    if (strlen(name) != 43 || strcmp(name + 40, ".kv")) return false;
    for (int i = 0; i < 40; i++) {
        if (!isxdigit((unsigned char)name[i])) return false;
        sha[i] = (char)tolower((unsigned char)name[i]);
    }
    sha[40] = '\0';
    return true;
}

char *ds4_kvstore_path_join(const char *dir, const char *name) {
    kv_buf b = {0};
    kv_buf_puts(&b, dir);
    if (b.len == 0 || b.ptr[b.len - 1] != '/') kv_buf_putc(&b, '/');
    kv_buf_puts(&b, name);
    return kv_buf_take(&b);
}

char *ds4_kvstore_path_for_sha(ds4_kvstore *kc, const char sha[41]) {
    char name[44];
    memcpy(name, sha, 40);
    memcpy(name + 40, ".kv", 4);
    return ds4_kvstore_path_join(kc->dir, name);
}

static void kv_cache_cleanup_stale_temps(ds4_kvstore *kc) {
    DIR *d = opendir(kc->dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        const char *name = de->d_name;
        if (strlen(name) <= 48 || memcmp(name + 40, ".kv.tmp.", 8)) continue;
        bool valid = true;
        for (int i = 0; i < 40; i++) {
            if (!isxdigit((unsigned char)name[i])) valid = false;
        }
        char *end = NULL;
        errno = 0;
        long owner = valid ? strtol(name + 48, &end, 10) : 0;
        pid_t pid = (pid_t)owner;
        if (!valid || errno || owner <= 0 || !end || *end ||
            (long)pid != owner || kill(pid, 0) == 0 || errno != ESRCH)
        {
            continue;
        }
        char *path = ds4_kvstore_path_join(kc->dir, name);
        if (unlink(path) == 0) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: removed abandoned KV cache temp file=%s",
                    kv_log_name(kc), path);
        }
        free(path);
    }
    closedir(d);
}

static bool kv_mkdir_p(const char *path) {
    if (!path || !path[0]) return false;
    char *tmp = kv_xstrdup(path);
    for (char *p = tmp + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        if (mkdir(tmp, 0700) != 0 && errno != EEXIST) {
            free(tmp);
            return false;
        }
        *p = '/';
    }
    bool ok = mkdir(tmp, 0700) == 0 || errno == EEXIST;
    free(tmp);
    return ok;
}

void ds4_kvstore_entry_free(ds4_kvstore_entry *e) {
    free(e->path);
    memset(e, 0, sizeof(*e));
}

void ds4_kvstore_clear(ds4_kvstore *kc) {
    for (int i = 0; i < kc->len; i++) ds4_kvstore_entry_free(&kc->entry[i]);
    free(kc->entry);
    kc->entry = NULL;
    kc->len = 0;
    kc->cap = 0;
}

static void kv_cache_push(ds4_kvstore *kc, ds4_kvstore_entry e) {
    if (kc->len == kc->cap) {
        kc->cap = kc->cap ? kc->cap * 2 : 16;
        kc->entry = kv_xrealloc(kc->entry, (size_t)kc->cap * sizeof(kc->entry[0]));
    }
    kc->entry[kc->len++] = e;
}

void ds4_kvstore_fill_header(uint8_t h[DS4_KVSTORE_FIXED_HEADER],
                             uint8_t model_id, uint8_t quant_bits,
                             uint8_t reason, uint8_t ext_flags,
                             uint32_t tokens, uint32_t hits, uint32_t ctx_size,
                             uint64_t created_at, uint64_t last_used,
                             uint64_t payload_bytes) {
    memset(h, 0, DS4_KVSTORE_FIXED_HEADER);
    h[0] = KV_CACHE_MAGIC0;
    h[1] = KV_CACHE_MAGIC1;
    h[2] = KV_CACHE_MAGIC2;
    h[3] = KV_CACHE_VERSION;
    h[4] = quant_bits;
    h[5] = reason;
    h[6] = ext_flags;
    h[7] = model_id;
    ds4_kvstore_le_put32(h + 8, tokens);
    ds4_kvstore_le_put32(h + 12, hits);
    ds4_kvstore_le_put32(h + 16, ctx_size);
    h[20] = KV_CACHE_PAYLOAD_ABI;
    kv_le_put64(h + 24, created_at);
    kv_le_put64(h + 32, last_used);
    kv_le_put64(h + 40, payload_bytes);
}

bool ds4_kvstore_write_payload(FILE *fp, ds4_session *session,
                                uint64_t *payload_bytes,
                                char *err, size_t err_len) {
    const off_t start = ftello(fp);
    if (start < 0) return false;
    if (ds4_session_save_payload(session, fp, err, err_len) != 0 ||
        fflush(fp) != 0) return false;
    const off_t end = ftello(fp);
    if (end < 0) return false;
    if (end < start) {
        errno = EIO;
        return false;
    }
    const uint64_t bytes = (uint64_t)(end - start);
    uint8_t encoded[8];
    kv_le_put64(encoded, bytes);
    if (fseeko(fp, 40, SEEK_SET) != 0 ||
        fwrite(encoded, 1, sizeof(encoded), fp) != sizeof(encoded) ||
        fseeko(fp, end, SEEK_SET) != 0) return false;
    *payload_bytes = bytes;
    return true;
}

/* routed-expert quantizations whose checkpoints the store keys on */
bool ds4_kvstore_quant_bits_supported(int quant_bits) {
    return quant_bits == 2 || quant_bits == 4 || quant_bits == 5 ||
           quant_bits == 6 || quant_bits == 8;
}

bool ds4_kvstore_read_header(FILE *fp, ds4_kvstore_entry *e,
                             uint32_t *text_bytes) {
    uint8_t h[DS4_KVSTORE_FIXED_HEADER];
    if (fread(h, 1, sizeof(h), fp) != sizeof(h)) return false;
    if (h[0] != KV_CACHE_MAGIC0 || h[1] != KV_CACHE_MAGIC1 ||
        h[2] != KV_CACHE_MAGIC2 || h[3] != KV_CACHE_VERSION) return false;
    if (h[20] != KV_CACHE_PAYLOAD_ABI) return false;
    e->quant_bits = h[4];
    e->reason = h[5] <= DS4_KVSTORE_REASON_CHECKPOINT ? h[5] :
                DS4_KVSTORE_REASON_UNKNOWN;
    e->ext_flags = h[6];
    e->model_id = h[7];
    e->tokens = ds4_kvstore_le_get32(h + 8);
    e->hits = ds4_kvstore_le_get32(h + 12);
    e->ctx_size = ds4_kvstore_le_get32(h + 16);
    e->created_at = kv_le_get64(h + 24);
    e->last_used = kv_le_get64(h + 32);
    e->payload_bytes = kv_le_get64(h + 40);
    uint8_t tb[4];
    if (fread(tb, 1, sizeof(tb), fp) != sizeof(tb)) return false;
    *text_bytes = ds4_kvstore_le_get32(tb);
    e->text_bytes = *text_bytes;
    return e->tokens != 0 && ds4_kvstore_quant_bits_supported(e->quant_bits);
}

bool ds4_kvstore_read_entry_file(const char *path, const char sha[41],
                                 ds4_kvstore_entry *out) {
    struct stat st;
    if (stat(path, &st) != 0 ||
        st.st_size < (off_t)(DS4_KVSTORE_FIXED_HEADER + 4))
        return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    ds4_kvstore_entry e = {0};
    uint32_t text_bytes = 0;
    bool ok = ds4_kvstore_read_header(fp, &e, &text_bytes);
    fclose(fp);
    if (!ok) return false;
    const uint64_t fixed = DS4_KVSTORE_FIXED_HEADER + 4ull;
    if (UINT64_MAX - fixed < (uint64_t)text_bytes ||
        UINT64_MAX - fixed - (uint64_t)text_bytes < e.payload_bytes)
        return false;
    const uint64_t expected = fixed + (uint64_t)text_bytes + e.payload_bytes;
    if ((uint64_t)st.st_size < expected) return false;
    memcpy(e.sha, sha, 41);
    e.path = kv_xstrdup(path);
    e.file_size = (uint64_t)st.st_size;
    *out = e;
    return true;
}

static void kv_cache_refresh(ds4_kvstore *kc) {
    if (!kc->enabled) return;
    ds4_kvstore_clear(kc);
    DIR *d = opendir(kc->dir);
    if (!d) return;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        char sha[41];
        if (!ds4_kvstore_sha_hex_name(de->d_name, sha)) continue;
        char *path = ds4_kvstore_path_join(kc->dir, de->d_name);
        ds4_kvstore_entry e = {0};
        if (ds4_kvstore_read_entry_file(path, sha, &e)) kv_cache_push(kc, e);
        free(path);
    }
    closedir(d);
}

bool ds4_kvstore_touch_file(const char *path, uint32_t hits) {
    FILE *fp = fopen(path, "r+b");
    if (!fp) return false;
    ds4_kvstore_entry e = {0};
    uint32_t text_bytes = 0;
    bool ok = ds4_kvstore_read_header(fp, &e, &text_bytes);
    if (ok) {
        uint8_t h[DS4_KVSTORE_FIXED_HEADER];
        uint64_t now = (uint64_t)time(NULL);
        ds4_kvstore_fill_header(h, e.model_id, e.quant_bits, e.reason, e.ext_flags,
                                e.tokens, hits, e.ctx_size,
                                e.created_at, now, e.payload_bytes);
        ok = fseek(fp, 0, SEEK_SET) == 0 &&
             fwrite(h, 1, sizeof(h), fp) == sizeof(h);
    }
    fclose(fp);
    return ok;
}

static bool kv_cache_incoming_supersedes_runtime_checkpoint(
        const ds4_kvstore_entry *e,
        const ds4_kvstore_eviction_context *incoming) {
    if (!e || !incoming || !incoming->text) return false;
    /* Only a prompt-prefill checkpoint is guaranteed to remain a reusable
     * client-visible prefix. Displaced/shutdown live state may end in sampled
     * private tool syntax, so it must not delete the preceding replay point. */
    if (incoming->committed_reason != DS4_KVSTORE_REASON_CONTINUED) return false;
    if (e->reason != DS4_KVSTORE_REASON_CONTINUED &&
        e->reason != DS4_KVSTORE_REASON_SHUTDOWN)
    {
        return false;
    }
    if (e->text_bytes == 0 || e->text_bytes > SIZE_MAX) return false;
    if ((size_t)e->text_bytes >= incoming->text_len) return false;
    if (e->model_id != incoming->model_id) return false;
    if (incoming->reject_different_quant &&
        e->quant_bits != incoming->quant_bits)
        return false;
    /* A smaller-context checkpoint can be loaded by a larger context, but not
     * the reverse.  The incoming checkpoint dominates this one only if it is at
     * least as widely reusable. */
    if (incoming->ctx_size > e->ctx_size) return false;

    char prefix_sha[41];
    ds4_kvstore_sha1_bytes_hex(incoming->text, (size_t)e->text_bytes,
                               prefix_sha);
    return !strcmp(prefix_sha, e->sha);
}

static bool kv_cache_entry_is_protected(
        const ds4_kvstore_entry *e,
        const ds4_kvstore_eviction_context *incoming) {
    if (!e || !incoming) return false;
    return (incoming->protected_sha && incoming->protected_sha[0] &&
            !strcmp(e->sha, incoming->protected_sha)) ||
           (incoming->fallback_sha && incoming->fallback_sha[0] &&
            !strcmp(e->sha, incoming->fallback_sha)) ||
           (incoming->committed_sha && incoming->committed_sha[0] &&
            !strcmp(e->sha, incoming->committed_sha));
}

void ds4_kvstore_evict(ds4_kvstore *kc, const ds4_tokens *live,
                       uint64_t extra_bytes,
                       const ds4_kvstore_eviction_context *incoming) {
    if (!kc->enabled || kc->budget_bytes == 0) return;
    if (extra_bytes > kc->budget_bytes) return;
    (void)live;
    kv_cache_refresh(kc);
    uint64_t total = 0;
    for (int i = 0; i < kc->len; i++) total += kc->entry[i].file_size;
    if (incoming && incoming->committed_sha) {
        /* Keep the newest predecessor; budget LRU may still evict it below. */
        int previous = -1;
        for (int i = 0; i < kc->len; i++) {
            ds4_kvstore_entry *e = &kc->entry[i];
            if (kv_cache_incoming_supersedes_runtime_checkpoint(e, incoming) &&
                (previous < 0 || e->text_bytes > kc->entry[previous].text_bytes))
                previous = i;
        }
        for (int i = 0; i < kc->len;) {
            ds4_kvstore_entry *e = &kc->entry[i];
            if (i == previous || kv_cache_entry_is_protected(e, incoming) ||
                !kv_cache_incoming_supersedes_runtime_checkpoint(e, incoming))
            {
                i++;
                continue;
            }
            if (unlink(e->path) != 0) {
                i++;
                continue;
            }
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache evicted reason=superseded tokens=%u hits=%u size=%.2f MiB file=%s",
                    kv_log_name(kc), e->tokens, e->hits,
                    (double)e->file_size / (1024.0 * 1024.0), e->path);
            total = total >= e->file_size ? total - e->file_size : 0;
            ds4_kvstore_entry_free(e);
            memmove(kc->entry + i, kc->entry + i + 1,
                    (size_t)(kc->len - i - 1) * sizeof(kc->entry[0]));
            kc->len--;
            if (previous > i) previous--;
        }
    }
    const uint64_t target = kc->budget_bytes - extra_bytes;
    while (total > target && kc->len > 0) {
        int victim = -1;
        uint64_t victim_used_at = 0;
        for (int i = 0; i < kc->len; i++) {
            ds4_kvstore_entry *e = &kc->entry[i];
            if (kv_cache_entry_is_protected(e, incoming)) continue;
            const uint64_t used_at = e->last_used ? e->last_used : e->created_at;
            if (victim < 0 || used_at < victim_used_at ||
                (used_at == victim_used_at &&
                 e->created_at < kc->entry[victim].created_at))
            {
                victim = i;
                victim_used_at = used_at;
            }
        }
        if (victim < 0) break;
        ds4_kvstore_entry e = kc->entry[victim];
        if (unlink(e.path) == 0) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache evicted reason=disk-cache-full tokens=%u hits=%u size=%.2f MiB file=%s",
                    kv_log_name(kc),
                    e.tokens,
                    e.hits,
                    (double)e.file_size / (1024.0 * 1024.0),
                    e.path ? e.path : "?");
            if (total >= e.file_size) total -= e.file_size;
            else total = 0;
        } else {
            total = 0;
        }
        ds4_kvstore_entry_free(&e);
        memmove(kc->entry + victim, kc->entry + victim + 1,
                (size_t)(kc->len - victim - 1) * sizeof(kc->entry[0]));
        kc->len--;
    }
}

bool ds4_kvstore_open(ds4_kvstore *kc, const char *dir, uint64_t budget_mb,
                      bool reject_different_quant, ds4_kvstore_options opt,
                      const char *log_name,
                      void (*log)(void *ud, ds4_kvstore_log_type type, const char *msg),
                      void *log_ud) {
    memset(kc, 0, sizeof(*kc));
    if (!dir) return false;
    kc->log_name = log_name;
    kc->log = log;
    kc->log_ud = log_ud;
    if (!kv_mkdir_p(dir)) {
        kv_logf(kc, DS4_KVSTORE_LOG_DEFAULT,
                "%s: failed to create KV cache directory %s: %s",
                kv_log_name(kc), dir, strerror(errno));
        return false;
    }
    kc->enabled = true;
    kc->dir = kv_xstrdup(dir);
    if (budget_mb == 0) budget_mb = DS4_KVSTORE_DEFAULT_MB;
    kc->budget_bytes = budget_mb * 1024ull * 1024ull;
    kc->reject_different_quant = reject_different_quant;
    kc->opt = opt;
    kv_cache_cleanup_stale_temps(kc);
    ds4_kvstore_evict(kc, NULL, 0, NULL);
    kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
            "%s: KV disk cache %s (budget=%llu MiB, cross-quant=%s, min=%d, cold_max=%d, continued=%d, trim=%d, align=%d, eviction=lru)",
            kv_log_name(kc),
            kc->dir,
            (unsigned long long)(kc->budget_bytes / (1024ull * 1024ull)),
            reject_different_quant ? "reject" : "accept",
            kc->opt.min_tokens,
            kc->opt.cold_max_tokens,
            kc->opt.continued_interval_tokens,
            kc->opt.boundary_trim_tokens,
            kc->opt.boundary_align_tokens);
    return true;
}

void ds4_kvstore_close(ds4_kvstore *kc) {
    ds4_kvstore_clear(kc);
    free(kc->dir);
    memset(kc, 0, sizeof(*kc));
}

char *ds4_kvstore_render_tokens_text(ds4_engine *engine,
                                     const ds4_tokens *tokens,
                                     size_t *out_len) {
    kv_buf b = {0};
    for (int i = 0; i < tokens->len; i++) {
        size_t len = 0;
        char *piece = ds4_token_text(engine, tokens->v[i], &len);
        kv_buf_append(&b, piece, len);
        free(piece);
    }
    if (out_len) *out_len = b.len;
    return kv_buf_take(&b);
}

void ds4_kvstore_format_image_tag(const uint8_t fingerprint[32],
                                  uint32_t token_count,
                                  char out[DS4_KVSTORE_IMAGE_TAG_BYTES + 1]) {
    static const char hex[] = "0123456789abcdef";
    char hex_fp[65];
    for (size_t i = 0; i < 32; i++) {
        hex_fp[i * 2] = hex[fingerprint[i] >> 4];
        hex_fp[i * 2 + 1] = hex[fingerprint[i] & 15];
    }
    hex_fp[64] = '\0';
    snprintf(out, DS4_KVSTORE_IMAGE_TAG_BYTES + 1, "\x1f" "DS4IMG:%s:%010u\x1f",
             hex_fp, token_count);
}

char *ds4_kvstore_render_tokens_text_with_vision(
        ds4_engine *engine,
        const ds4_tokens *tokens,
        const ds4_vision_identity *images,
        size_t image_count,
        size_t *out_len) {
    if (out_len) *out_len = 0;
    if (!tokens) return NULL;
    if (!images || image_count == 0)
        return ds4_kvstore_render_tokens_text(engine, tokens, out_len);

    const uint64_t wrapper = (uint64_t)ds4_engine_vision_wrapper_tokens(engine);
    uint64_t prev_end = 0;
    for (size_t i = 0; i < image_count; i++) {
        if (images[i].token_count == 0 ||
            (uint64_t)images[i].token_start < wrapper) return NULL;
        const uint64_t span_start = (uint64_t)images[i].token_start - wrapper;
        const uint64_t span_end = (uint64_t)images[i].token_start +
                                  (uint64_t)images[i].token_count + wrapper;
        if (span_start < prev_end || span_end > (uint64_t)tokens->len)
            return NULL;
        prev_end = span_end;
    }

    kv_buf b = {0};
    size_t img_idx = 0;
    for (int i = 0; i < tokens->len; i++) {
        if (img_idx < image_count &&
            (uint64_t)i == (uint64_t)images[img_idx].token_start - wrapper) {
            char tag[DS4_KVSTORE_IMAGE_TAG_BYTES + 1];
            ds4_kvstore_format_image_tag(images[img_idx].fingerprint,
                                         images[img_idx].token_count, tag);
            kv_buf_append(&b, tag, DS4_KVSTORE_IMAGE_TAG_BYTES);
            const uint64_t span_end = (uint64_t)images[img_idx].token_start +
                                      (uint64_t)images[img_idx].token_count + wrapper;
            i = (int)(span_end - 1u);
            img_idx++;
            continue;
        }
        size_t len = 0;
        char *piece = ds4_token_text(engine, tokens->v[i], &len);
        kv_buf_append(&b, piece, len);
        free(piece);
    }
    if (out_len) *out_len = b.len;
    return kv_buf_take(&b);
}

bool ds4_kvstore_byte_prefix_match(const char *text, size_t text_len,
                                   const char *prefix, size_t prefix_len) {
    return prefix_len <= text_len &&
           (prefix_len == 0 || memcmp(text, prefix, prefix_len) == 0);
}

void ds4_kvstore_tokens_copy_prefix(ds4_tokens *dst, const ds4_tokens *src, int n) {
    dst->len = 0;
    if (!src) return;
    if (n > src->len) n = src->len;
    for (int i = 0; i < n; i++) ds4_tokens_push(dst, src->v[i]);
}

static void tokens_append(ds4_tokens *dst, const ds4_tokens *src) {
    if (!dst || !src) return;
    for (int i = 0; i < src->len; i++) ds4_tokens_push(dst, src->v[i]);
}

void ds4_kvstore_build_prompt_from_exact_prefix_and_text_suffix_masked(
        ds4_engine *engine,
        const ds4_tokens *exact_prefix,
        const char *suffix_text,
        const unsigned char *suffix_trusted,
        ds4_tokens *out) {
    ds4_tokens_copy(out, exact_prefix);

    ds4_tokens suffix = {0};
    /* The suffix may start with DS4 chat markers such as <｜User｜> or
     * </think>, so use the rendered-chat tokenizer, not plain text BPE.
     * Only the markers the renderer inserted are trusted. */
    ds4_tokenize_rendered_chat_masked(engine, suffix_text ? suffix_text : "",
                                      suffix_trusted, &suffix);
    tokens_append(out, &suffix);
    ds4_tokens_free(&suffix);
}

void ds4_kvstore_build_prompt_from_exact_prefix_and_text_suffix(
        ds4_engine *engine,
        const ds4_tokens *exact_prefix,
        const char *suffix_text,
        ds4_tokens *out) {
    ds4_kvstore_build_prompt_from_exact_prefix_and_text_suffix_masked(
        engine, exact_prefix, suffix_text, NULL, out);
}

int ds4_kvstore_store_len(const ds4_kvstore *kc, int tokens) {
    const int trim = kc->opt.boundary_trim_tokens;
    const int align = kc->opt.boundary_align_tokens;
    if (tokens > kc->opt.min_tokens + trim) {
        int stable = tokens - trim;
        if (align > 0) stable -= stable % align;
        if (stable >= kc->opt.min_tokens) return stable;
    }
    return tokens;
}

int ds4_kvstore_chat_anchor_pos(const ds4_kvstore *kc,
                                const ds4_tokens *prompt,
                                int user_token_id,
                                int assistant_token_id) {
    if (!prompt || user_token_id < 0 || assistant_token_id < 0) return -1;

    /* Cold checkpoints maximize reuse across independent agent sessions.  The
     * stable rendered chat prefix is everything before the user message that
     * asks this specific task.  Some clients put stable user-role scaffolding
     * first, so use the last user marker before the first assistant marker. */
    int last_user = -1;
    for (int i = 0; i < prompt->len; i++) {
        const int token = prompt->v[i];
        if (token == assistant_token_id) break;
        if (token == user_token_id) last_user = i;
    }
    return last_user >= kc->opt.min_tokens ? last_user : -1;
}

static int kv_cache_continued_step(const ds4_kvstore *kc) {
    if (!kc->enabled || kc->opt.continued_interval_tokens <= 0) return 0;
    int step = kc->opt.continued_interval_tokens;
    const int align = kc->opt.boundary_align_tokens;
    if (align > 0) {
        step = ((step + align - 1) / align) * align;
        if (step <= 0) step = align;
    }
    return step;
}

int ds4_kvstore_continued_store_target(const ds4_kvstore *kc, int live_tokens) {
    const int step = kv_cache_continued_step(kc);
    if (step <= 0) return 0;
    if (live_tokens < kc->opt.min_tokens) return 0;
    const int target = live_tokens - (live_tokens % step);
    if (target < kc->opt.min_tokens) return 0;
    if (target <= kc->continued_last_store_tokens) return 0;
    return target;
}

void ds4_kvstore_note_store(ds4_kvstore *kc, int tokens) {
    if (tokens > kc->continued_last_store_tokens) {
        kc->continued_last_store_tokens = tokens;
    }
}

int ds4_kvstore_suppress_continued_store(ds4_kvstore *kc, int tokens) {
    if (ds4_kvstore_continued_store_target(kc, tokens) != tokens) return -1;
    int old = kc->continued_last_store_tokens;
    ds4_kvstore_note_store(kc, tokens);
    return old;
}

void ds4_kvstore_restore_suppressed_continued(ds4_kvstore *kc,
                                              int old_tokens,
                                              int suppressed_tokens) {
    if (old_tokens >= 0 && kc->continued_last_store_tokens == suppressed_tokens) {
        kc->continued_last_store_tokens = old_tokens;
    }
}

static bool kv_cache_file_size_bytes(uint64_t text_bytes,
                                     uint64_t payload_bytes,
                                     uint64_t trailer_bytes,
                                     uint64_t *file_bytes) {
    const uint64_t fixed = DS4_KVSTORE_FIXED_HEADER + 4ull;
    if (UINT64_MAX - fixed < text_bytes ||
        UINT64_MAX - fixed - text_bytes < payload_bytes ||
        UINT64_MAX - fixed - text_bytes - payload_bytes < trailer_bytes)
        return false;
    if (file_bytes) *file_bytes = fixed + text_bytes + payload_bytes + trailer_bytes;
    return true;
}

static bool kv_cache_budget_required(uint64_t file_bytes,
                                     uint64_t *required_bytes) {
    /* The serialized size is deterministic for one snapshot, including the
     * optional trailer.  Reserve 1% headroom so filesystem/accounting surprises
     * cannot produce a file that is immediately removed by the budget pass. */
    uint64_t slack = file_bytes / 100u;
    if (file_bytes % 100u) slack++;
    if (UINT64_MAX - file_bytes < slack) return false;
    if (required_bytes) *required_bytes = file_bytes + slack;
    return true;
}

bool ds4_kvstore_file_size_fits(const ds4_kvstore *kc,
                                uint64_t text_bytes,
                                uint64_t payload_bytes,
                                uint64_t trailer_bytes,
                                uint64_t *file_bytes_out,
                                uint64_t *required_bytes_out) {
    uint64_t file_bytes = 0;
    if (!kv_cache_file_size_bytes(text_bytes, payload_bytes, trailer_bytes,
                                  &file_bytes))
        return false;
    if (file_bytes_out) *file_bytes_out = file_bytes;
    if (!kc || kc->budget_bytes == 0) return true;
    uint64_t required = 0;
    if (!kv_cache_budget_required(file_bytes, &required)) return false;
    if (required_bytes_out) *required_bytes_out = required;
    return required <= kc->budget_bytes;
}

uint64_t ds4_kvstore_transient_reservation(uint64_t payload_bytes,
                                           uint64_t required_file_bytes,
                                           uint64_t budget_bytes) {
    if (payload_bytes >= budget_bytes ||
        required_file_bytes > budget_bytes - payload_bytes)
        return budget_bytes;
    return payload_bytes + required_file_bytes;
}

static bool kv_cache_file_text_matches(const char *path, const char sha[41],
                                       const char *text, size_t text_len) {
    if (text_len > UINT32_MAX) return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;

    ds4_kvstore_entry hdr = {0};
    uint32_t text_bytes = 0;
    bool ok = ds4_kvstore_read_header(fp, &hdr, &text_bytes) &&
              text_bytes == (uint32_t)text_len;
    char *stored = NULL;
    if (ok) {
        stored = kv_xmalloc((size_t)text_bytes + 1);
        ok = fread(stored, 1, text_bytes, fp) == text_bytes;
    }
    fclose(fp);
    if (!ok) {
        free(stored);
        return false;
    }

    char stored_sha[41];
    ds4_kvstore_sha1_bytes_hex(stored, text_bytes, stored_sha);
    ok = !strcmp(stored_sha, sha) &&
         (text_len == 0 || memcmp(stored, text, text_len) == 0);
    free(stored);
    return ok;
}

#define KV_VISION_TRAILER_MAGIC UINT32_C(0x474d4956) /* "VIMG" */
#define KV_VISION_TRAILER_VERSION 1u
#define KV_VISION_MAX_IMAGES 256u
#define KV_VISION_RECORD_BYTES 40u

static uint64_t kv_vision_trailer_bytes(size_t image_count) {
    return image_count ? (12ull + (uint64_t)image_count * KV_VISION_RECORD_BYTES) : 0ull;
}

static bool kv_vision_trailer_write(FILE *fp,
                                    const ds4_vision_identity *images,
                                    size_t image_count,
                                    uint64_t *written_bytes) {
    if (written_bytes) *written_bytes = 0;
    if (image_count == 0) return true;
    if (!fp || !images || image_count > KV_VISION_MAX_IMAGES) return false;
    uint8_t hdr[12];
    ds4_kvstore_le_put32(hdr, KV_VISION_TRAILER_MAGIC);
    ds4_kvstore_le_put32(hdr + 4, KV_VISION_TRAILER_VERSION);
    ds4_kvstore_le_put32(hdr + 8, (uint32_t)image_count);
    if (fwrite(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) return false;
    for (size_t i = 0; i < image_count; i++) {
        uint8_t rec[KV_VISION_RECORD_BYTES];
        ds4_kvstore_le_put32(rec, images[i].token_start);
        ds4_kvstore_le_put32(rec + 4, images[i].token_count);
        memcpy(rec + 8, images[i].fingerprint, sizeof(images[i].fingerprint));
        if (fwrite(rec, 1, sizeof(rec), fp) != sizeof(rec)) return false;
    }
    if (written_bytes) *written_bytes = kv_vision_trailer_bytes(image_count);
    return true;
}

static bool kv_vision_trailer_read(FILE *fp,
                                   ds4_vision_identity *out,
                                   size_t cap,
                                   size_t *count_out,
                                   uint64_t *bytes_read_out) {
    if (count_out) *count_out = 0;
    if (bytes_read_out) *bytes_read_out = 0;
    uint8_t hdr[12];
    if (!fp || fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) return false;
    if (ds4_kvstore_le_get32(hdr) != KV_VISION_TRAILER_MAGIC ||
        ds4_kvstore_le_get32(hdr + 4) != KV_VISION_TRAILER_VERSION) return false;
    const uint32_t count = ds4_kvstore_le_get32(hdr + 8);
    if (count == 0 || count > KV_VISION_MAX_IMAGES || count > cap) return false;
    for (uint32_t i = 0; i < count; i++) {
        uint8_t rec[KV_VISION_RECORD_BYTES];
        if (fread(rec, 1, sizeof(rec), fp) != sizeof(rec)) return false;
        if (out) {
            out[i].token_start = ds4_kvstore_le_get32(rec);
            out[i].token_count = ds4_kvstore_le_get32(rec + 4);
            memcpy(out[i].fingerprint, rec + 8, sizeof(out[i].fingerprint));
        }
    }
    if (count_out) *count_out = count;
    if (bytes_read_out) *bytes_read_out = kv_vision_trailer_bytes(count);
    return true;
}

static bool kv_vision_identities_equal(const ds4_vision_identity *a, size_t an,
                                       const ds4_vision_identity *b, size_t bn) {
    if (an != bn) return false;
    for (size_t i = 0; i < an; i++) {
        if (a[i].token_start != b[i].token_start ||
            a[i].token_count != b[i].token_count ||
            memcmp(a[i].fingerprint, b[i].fingerprint, sizeof(a[i].fingerprint)) != 0)
            return false;
    }
    return true;
}

static bool kv_vision_matches_incoming(const ds4_vision_identity *saved,
                                       size_t saved_count,
                                       uint32_t saved_tokens,
                                       const ds4_vision_span *incoming,
                                       size_t incoming_count) {
    if (saved_count == 0) return true;
    if (!saved || !incoming || saved_count > incoming_count ||
        saved_count > KV_VISION_MAX_IMAGES) return false;
    uint64_t prev_end = 0;
    for (size_t i = 0; i < saved_count; i++) {
        const uint64_t start = saved[i].token_start;
        const uint64_t count = saved[i].token_count;
        if (count == 0 || start < prev_end || start + count > (uint64_t)saved_tokens)
            return false;
        if (count != incoming[i].embedding.token_count ||
            memcmp(saved[i].fingerprint, incoming[i].embedding.fingerprint,
                   sizeof(saved[i].fingerprint)) != 0)
            return false;
        prev_end = start + count;
    }
    return true;
}

static bool kv_cache_file_vision_matches(const char *path,
                                         const ds4_kvstore_entry *e,
                                         const ds4_vision_identity *images,
                                         size_t image_count) {
    const bool has_vision = (e->ext_flags & DS4_KVSTORE_EXT_VISION_STATE) != 0;
    if (has_vision != (image_count != 0)) return false;
    if (!has_vision) return true;
    const uint64_t off = DS4_KVSTORE_FIXED_HEADER + 4ull +
                         e->text_bytes + e->payload_bytes;
    if (off > (uint64_t)INT64_MAX) return false;
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    ds4_vision_identity stored[KV_VISION_MAX_IMAGES];
    size_t stored_count = 0;
    bool ok = fseeko(fp, (off_t)off, SEEK_SET) == 0 &&
              kv_vision_trailer_read(fp, stored, KV_VISION_MAX_IMAGES,
                                     &stored_count, NULL) &&
              kv_vision_identities_equal(stored, stored_count, images, image_count);
    fclose(fp);
    return ok;
}

static bool kv_cache_existing_compatible(ds4_kvstore *kc, const char *path,
                                         const char sha[41],
                                         const char *text, size_t text_len,
                                         int model_id, int quant_bits, int ctx_size,
                                         const ds4_vision_identity *images,
                                         size_t image_count) {
    if (access(path, F_OK) != 0) return false;
    ds4_kvstore_entry e = {0};
    if (!ds4_kvstore_read_entry_file(path, sha, &e)) return false;
    bool compatible = e.model_id == (uint8_t)model_id &&
                      (!kc->reject_different_quant ||
                       e.quant_bits == (uint8_t)quant_bits) &&
                      e.ctx_size <= (uint32_t)ctx_size &&
                      kv_cache_file_text_matches(path, sha, text, text_len) &&
                      kv_cache_file_vision_matches(path, &e, images, image_count);
    if (compatible) ds4_kvstore_touch_file(path, e.hits);
    ds4_kvstore_entry_free(&e);
    if (!compatible) {
        if (unlink(path) == 0) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache replaced incompatible file %s",
                    kv_log_name(kc), path);
        }
        return false;
    }
    return true;
}

static bool kv_trailer_serialized_size(const ds4_kvstore_trailer_hooks *hooks,
                                       const char *text,
                                       uint64_t *bytes_out) {
    if (bytes_out) *bytes_out = 0;
    if (!hooks || !hooks->serialized_size) return true;
    return hooks->serialized_size(hooks->ud, text, bytes_out);
}

static bool kv_trailer_write(const ds4_kvstore_trailer_hooks *hooks,
                             FILE *fp, const char *text,
                             uint64_t *written_bytes) {
    if (written_bytes) *written_bytes = 0;
    if (!hooks || !hooks->write) return true;
    return hooks->write(hooks->ud, fp, text, written_bytes);
}

static void kv_cache_rewrite_trailer(ds4_kvstore *kc, const char *path,
                                     const char *text,
                                     const ds4_kvstore_trailer_hooks *hooks) {
    uint64_t trailer_est = 0;
    if (!hooks || !hooks->write || !hooks->serialized_size ||
        !kv_trailer_serialized_size(hooks, text, &trailer_est) ||
        trailer_est == 0)
    {
        return;
    }
    FILE *fp = fopen(path, "r+b");
    if (!fp) return;
    ds4_kvstore_entry hdr = {0};
    uint32_t text_bytes = 0;
    bool ok = ds4_kvstore_read_header(fp, &hdr, &text_bytes);
    uint64_t end = DS4_KVSTORE_FIXED_HEADER + 4ull +
                   (uint64_t)text_bytes + hdr.payload_bytes;
    if (ok && (hdr.ext_flags & DS4_KVSTORE_EXT_VISION_STATE)) {
        uint64_t vision_bytes = 0;
        ok = end <= (uint64_t)INT64_MAX &&
             fseeko(fp, (off_t)end, SEEK_SET) == 0 &&
             kv_vision_trailer_read(fp, NULL, KV_VISION_MAX_IMAGES,
                                    NULL, &vision_bytes);
        if (ok) end += vision_bytes;
    }
    if (ok && end <= (uint64_t)INT64_MAX &&
        fseeko(fp, (off_t)end, SEEK_SET) == 0 &&
        ftruncate(fileno(fp), (off_t)end) == 0)
    {
        uint64_t ignored = 0;
        ok = kv_trailer_write(hooks, fp, text, &ignored) && fflush(fp) == 0;
        if (ok && ignored > 0) {
            uint8_t h[DS4_KVSTORE_FIXED_HEADER];
            uint64_t now = (uint64_t)time(NULL);
            ds4_kvstore_fill_header(h, hdr.model_id, hdr.quant_bits, hdr.reason,
                                    (uint8_t)(hdr.ext_flags | hooks->ext_flag),
                                    hdr.tokens, hdr.hits, hdr.ctx_size,
                                    hdr.created_at, now, hdr.payload_bytes);
            ok = fseeko(fp, 0, SEEK_SET) == 0 &&
                 fwrite(h, 1, sizeof(h), fp) == sizeof(h) &&
                 fflush(fp) == 0;
        }
    }
    fclose(fp);
    (void)kc;
    (void)ok;
}

bool ds4_kvstore_store_live_prefix_text(ds4_kvstore *kc,
                                        ds4_engine *engine,
                                        ds4_session *session,
                                        const ds4_tokens *tokens,
                                        int store_len,
                                        const char *reason,
                                        const char *cache_text_override,
                                        uint8_t cache_text_ext,
                                        const char *cache_text_key,
                                        const char *protected_sha,
                                        const ds4_kvstore_trailer_hooks *hooks,
                                        char *err,
                                        size_t err_len) {
    if (!kc->enabled) return false;
    if (!tokens || store_len < kc->opt.min_tokens) return false;
    const int original_len = tokens->len;

    ds4_tokens store_tokens = {0};
    ds4_kvstore_tokens_copy_prefix(&store_tokens, tokens, store_len);

    const int quant_bits = ds4_engine_routed_quant_bits(engine);
    if (!ds4_kvstore_quant_bits_supported(quant_bits)) {
        ds4_tokens_free(&store_tokens);
        return false;
    }
    const int model_id = ds4_engine_model_id(engine);

    char save_err[160] = {0};
    const ds4_tokens *live_tokens = ds4_session_tokens(session);
    if (!live_tokens ||
        live_tokens->len != store_tokens.len ||
        !ds4_tokens_starts_with(live_tokens, &store_tokens))
    {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because live checkpoint is at %d",
                kv_log_name(kc),
                store_tokens.len,
                reason,
                live_tokens ? live_tokens->len : -1);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    size_t vision_count = 0;
    const ds4_vision_identity *vision_images =
        ds4_session_vision_identities(session, &vision_count);
    if (vision_count > KV_VISION_MAX_IMAGES) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because image count %zu exceeds limit",
                kv_log_name(kc), store_tokens.len, reason, vision_count);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    size_t text_len = 0;
    char *text = NULL;
    const bool text_override = cache_text_override && cache_text_override[0];
    if (text_override) {
        text = kv_xstrdup(cache_text_override);
        text_len = strlen(text);
    } else if (vision_count > 0) {
        text = ds4_kvstore_render_tokens_text_with_vision(
            engine, &store_tokens, vision_images, vision_count, &text_len);
        if (!text) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache skipped tokens=%d reason=%s because multimodal token spans could not be rendered",
                    kv_log_name(kc), store_tokens.len, reason);
            ds4_tokens_free(&store_tokens);
            return false;
        }
    } else {
        text = ds4_kvstore_render_tokens_text(engine, &store_tokens, &text_len);
    }
    if (text_len > UINT32_MAX) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d because rendered text is too large",
                kv_log_name(kc), store_tokens.len);
        free(text);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    const uint64_t vision_est_bytes = kv_vision_trailer_bytes(vision_count);
    uint64_t hook_trailer_est_bytes = 0;
    if (!kv_trailer_serialized_size(hooks, text, &hook_trailer_est_bytes) ||
        UINT64_MAX - vision_est_bytes < hook_trailer_est_bytes) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because tool map size overflowed",
                kv_log_name(kc), store_tokens.len, reason);
        free(text);
        ds4_tokens_free(&store_tokens);
        return false;
    }
    const uint64_t trailer_est_bytes = vision_est_bytes + hook_trailer_est_bytes;
    char sha[41];
    ds4_kvstore_sha1_bytes_hex(text, text_len, sha);
    char *path = ds4_kvstore_path_for_sha(kc, sha);
    const uint8_t reason_code = ds4_kvstore_reason_code(reason);

    if (kv_cache_existing_compatible(kc, path, sha, text, text_len,
                                     model_id, quant_bits, ds4_session_ctx(session),
                                     vision_images, vision_count) &&
        ds4_session_disk_rows_current(session)) {
        kv_cache_rewrite_trailer(kc, path, text, hooks);
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return true;
    }

    const uint64_t predicted_payload_bytes = ds4_session_payload_bytes(session);
    uint64_t predicted_file_bytes = 0, predicted_required_bytes = 0;
    if (predicted_payload_bytes != 0 &&
        !ds4_kvstore_file_size_fits(kc, (uint64_t)text_len,
                                    predicted_payload_bytes,
                                    trailer_est_bytes,
                                    &predicted_file_bytes,
                                    &predicted_required_bytes))
    {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache skipped tokens=%d reason=%s because predicted file size %.2f MiB (%.2f MiB with safety) exceeds budget %.2f MiB",
                kv_log_name(kc),
                store_tokens.len,
                reason,
                (double)predicted_file_bytes / (1024.0 * 1024.0),
                (double)predicted_required_bytes / (1024.0 * 1024.0),
                (double)kc->budget_bytes / (1024.0 * 1024.0));
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    char fallback_sha[41] = {0};
    int fallback = ds4_kvstore_find_text_prefix_for_vision(
        kc, text, model_id, quant_bits, ds4_session_ctx(session), vision_count > 0);
    if (fallback >= 0) memcpy(fallback_sha, kc->entry[fallback].sha,
                              sizeof(fallback_sha));
    ds4_kvstore_eviction_context precommit = {
        .text = text,
        .text_len = text_len,
        .model_id = (uint8_t)model_id,
        .quant_bits = (uint8_t)quant_bits,
        .ctx_size = (uint32_t)ds4_session_ctx(session),
        .reject_different_quant = kc->reject_different_quant,
        .protected_sha = protected_sha,
        .fallback_sha = fallback_sha[0] ? fallback_sha : NULL,
    };

    /* Precommit capacity eviction preserves the best recoverable fallback;
     * publication precedes superseding it. */
    if (predicted_payload_bytes != 0) {
        /* Only one on-disk payload now: the unpublished final-directory temp. */
        ds4_kvstore_evict(kc, live_tokens, predicted_required_bytes, &precommit);
    }

    uint64_t payload_bytes = 0;

    kv_buf tmpb = {0};
    kv_buf_printf(&tmpb, "%s.tmp.%ld", path, (long)getpid());
    char *tmp = kv_buf_take(&tmpb);
    const double save_t0 = kv_now_sec();
    FILE *fp = fopen(tmp, "wb");
    if (!fp) {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache failed to create %s: %s save=%.1f ms",
                kv_log_name(kc), tmp, strerror(errno),
                (kv_now_sec() - save_t0) * 1000.0);
        free(tmp);
        free(text);
        free(path);
        ds4_tokens_free(&store_tokens);
        return false;
    }

    const uint64_t now = (uint64_t)time(NULL);
    uint8_t h[DS4_KVSTORE_FIXED_HEADER];
    uint8_t ext_flags = hook_trailer_est_bytes > 0 && hooks ? hooks->ext_flag : 0;
    if (vision_count > 0) ext_flags |= DS4_KVSTORE_EXT_VISION_STATE;
    if (text_override) ext_flags |= cache_text_ext;
    ds4_kvstore_fill_header(h, (uint8_t)model_id, (uint8_t)quant_bits,
                            reason_code, ext_flags,
                            (uint32_t)store_tokens.len, 0,
                            (uint32_t)ds4_session_ctx(session),
                            now, now, payload_bytes);
    uint8_t tb[4];
    ds4_kvstore_le_put32(tb, (uint32_t)text_len);
    uint64_t vision_written_bytes = 0;
    uint64_t hook_written_bytes = 0;
    errno = 0;
    bool ok = fwrite(h, 1, sizeof(h), fp) == sizeof(h) &&
              fwrite(tb, 1, sizeof(tb), fp) == sizeof(tb) &&
              fwrite(text, 1, text_len, fp) == text_len &&
              ds4_kvstore_write_payload(fp, session, &payload_bytes,
                                         save_err, sizeof(save_err));
    uint64_t est_required_bytes = 0;
    if (ok && !ds4_kvstore_file_size_fits(kc, (uint64_t)text_len,
                                          payload_bytes, trailer_est_bytes,
                                          NULL, &est_required_bytes)) {
        snprintf(save_err, sizeof(save_err), "measured KV payload exceeds budget");
        errno = 0;
        ok = false;
    }
    if (ok && (predicted_payload_bytes == 0 ||
               predicted_payload_bytes != payload_bytes)) {
        ds4_kvstore_evict(kc, live_tokens, est_required_bytes, &precommit);
        errno = 0;
    }
    if (ok && vision_count > 0) {
        ok = kv_vision_trailer_write(fp, vision_images, vision_count,
                                     &vision_written_bytes);
    }
    if (ok) ok = kv_trailer_write(hooks, fp, text, &hook_written_bytes) &&
                 fflush(fp) == 0;
    const uint64_t trailer_bytes = vision_written_bytes + hook_written_bytes;
    int saved_errno = errno;
    if (fclose(fp) != 0) {
        if (!saved_errno) saved_errno = errno;
        ok = false;
    }
    uint64_t final_file_bytes = 0, final_required_bytes = 0;
    bool final_size_over_budget = false;
    if (ok && !ds4_kvstore_file_size_fits(kc, (uint64_t)text_len, payload_bytes,
                                          trailer_bytes,
                                          &final_file_bytes,
                                          &final_required_bytes))
    {
        final_size_over_budget = true;
        ok = false;
    }
    if (ok && rename(tmp, path) != 0) {
        saved_errno = errno;
        ok = false;
    }
    const double save_ms = (kv_now_sec() - save_t0) * 1000.0;
    if (!ok) {
        if (final_size_over_budget) {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache skipped tokens=%d reason=%s because final file size %.2f MiB (%.2f MiB with safety) exceeds budget %.2f MiB save=%.1f ms",
                    kv_log_name(kc),
                    store_tokens.len,
                    reason,
                    (double)final_file_bytes / (1024.0 * 1024.0),
                    (double)final_required_bytes / (1024.0 * 1024.0),
                    (double)kc->budget_bytes / (1024.0 * 1024.0),
                    save_ms);
        } else {
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache store failed (%s): %s save=%.1f ms",
                    kv_log_name(kc),
                    reason,
                    saved_errno ? strerror(saved_errno) :
                    (save_err[0] ? save_err : "unknown error"),
                    save_ms);
        }
        if (err && err_len) {
            snprintf(err, err_len, "%s",
                     saved_errno ? strerror(saved_errno) :
                     (save_err[0] ? save_err : "unknown error"));
        }
        unlink(tmp);
    } else {
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache stored tokens=%d trimmed=%d reason=%s key=%s size=%.2f MiB save=%.1f ms",
                kv_log_name(kc),
                store_tokens.len,
                original_len - store_tokens.len,
                reason,
                text_override ? (cache_text_key ? cache_text_key : "visible-transcript") : "token-text",
                (double)(DS4_KVSTORE_FIXED_HEADER + 4ull + text_len + payload_bytes + trailer_bytes) / (1024.0 * 1024.0),
                save_ms);
        ds4_kvstore_eviction_context incoming = {
            .text = text,
            .text_len = text_len,
            .model_id = (uint8_t)model_id,
            .quant_bits = (uint8_t)quant_bits,
            .ctx_size = (uint32_t)ds4_session_ctx(session),
            .reject_different_quant = kc->reject_different_quant,
            .protected_sha = protected_sha,
            .committed_sha = sha,
            .committed_reason = reason_code,
        };
        ds4_kvstore_evict(kc, live_tokens, 0, &incoming);
    }
    free(tmp);
    free(text);
    free(path);
    ds4_tokens_free(&store_tokens);
    return ok;
}

bool ds4_kvstore_store_live_prefix(ds4_kvstore *kc,
                                   ds4_engine *engine,
                                   ds4_session *session,
                                   const ds4_tokens *tokens,
                                   int store_len,
                                   const char *reason,
                                   const ds4_kvstore_trailer_hooks *hooks,
                                   char *err,
                                   size_t err_len) {
    return ds4_kvstore_store_live_prefix_text(kc, engine, session, tokens,
                                              store_len, reason, NULL, 0, NULL,
                                              NULL, hooks, err, err_len);
}

bool ds4_kvstore_maybe_store_continued(ds4_kvstore *kc,
                                       ds4_engine *engine,
                                       ds4_session *session,
                                       const ds4_kvstore_trailer_hooks *hooks,
                                       char *err,
                                       size_t err_len) {
    const ds4_tokens *tokens = ds4_session_tokens(session);
    if (!tokens) return false;
    const int target = ds4_kvstore_continued_store_target(kc, tokens->len);
    if (target == 0) return false;
    if (ds4_kvstore_store_live_prefix(kc, engine, session, tokens, target,
                                      "continued", hooks, err, err_len))
    {
        ds4_kvstore_note_store(kc, target);
        return true;
    }
    return false;
}

int ds4_kvstore_find_text_prefix_for_vision(ds4_kvstore *kc,
                                            const char *prompt_text,
                                            int model_id, int quant_bits,
                                            int ctx_size, bool allow_vision) {
    if (!prompt_text) return -1;
    const size_t prompt_bytes = strlen(prompt_text);
    kv_cache_refresh(kc);
    int best = -1;
    for (int i = 0; i < kc->len; i++) {
        ds4_kvstore_entry *e = &kc->entry[i];
        if (!allow_vision && (e->ext_flags & DS4_KVSTORE_EXT_VISION_STATE)) continue;
        if (e->text_bytes > prompt_bytes || e->text_bytes > SIZE_MAX) continue;
        if ((int)e->tokens < kc->opt.min_tokens) continue;
        if (e->model_id != (uint8_t)model_id) continue;
        if ((uint32_t)ctx_size < e->ctx_size) continue;
        if (kc->reject_different_quant && e->quant_bits != (uint8_t)quant_bits) continue;
        if (best >= 0) {
            ds4_kvstore_entry *b = &kc->entry[best];
            if (e->text_bytes < b->text_bytes) continue;
            if (e->text_bytes == b->text_bytes && e->tokens <= b->tokens) continue;
        }
        char sha[41];
        ds4_kvstore_sha1_bytes_hex(prompt_text, (size_t)e->text_bytes, sha);
        if (!strcmp(sha, e->sha)) best = i;
    }
    return best;
}

int ds4_kvstore_find_text_prefix(ds4_kvstore *kc, const char *prompt_text,
                                 int model_id, int quant_bits, int ctx_size) {
    return ds4_kvstore_find_text_prefix_for_vision(
        kc, prompt_text, model_id, quant_bits, ctx_size, false);
}

int ds4_kvstore_try_load_text_with_vision(ds4_kvstore *kc,
                                          ds4_engine *engine,
                                          ds4_session *session,
                                          const char *prompt_text,
                                          const ds4_vision_span *images,
                                          size_t image_count,
                                          ds4_tokens *effective_prompt,
                                          ds4_kvstore_load_result *result,
                                          const ds4_kvstore_trailer_hooks *hooks,
                                          bool responses_protocol) {
    if (result) memset(result, 0, sizeof(*result));
    if (effective_prompt) effective_prompt->len = 0;
    if (!kc->enabled || !prompt_text) return 0;
    if (image_count != 0 && !images) return 0;
    const int quant_bits = ds4_engine_routed_quant_bits(engine);
    if (!ds4_kvstore_quant_bits_supported(quant_bits)) return 0;
    const int model_id = ds4_engine_model_id(engine);
    const size_t prompt_bytes = strlen(prompt_text);
    int idx = ds4_kvstore_find_text_prefix_for_vision(
        kc, prompt_text, model_id, quant_bits, ds4_session_ctx(session),
        image_count > 0);
    if (idx < 0) return 0;

    ds4_kvstore_entry e = kc->entry[idx];
    char *path = kv_xstrdup(e.path);
    const double load_t0 = kv_now_sec();
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        free(path);
        return 0;
    }
    uint32_t text_bytes = 0;
    ds4_kvstore_entry hdr = {0};
    const char *fail_reason = "invalid header";
    bool header_ok = ds4_kvstore_read_header(fp, &hdr, &text_bytes);
    char *cached_text = NULL;
    ds4_vision_identity saved_images[KV_VISION_MAX_IMAGES];
    size_t saved_image_count = 0;
    uint64_t vision_trailer_bytes = 0;
    if (header_ok) {
        if (hdr.model_id != (uint8_t)model_id) {
            header_ok = false;
            fail_reason = "cached checkpoint was written for a different model";
        } else if ((uint64_t)text_bytes > prompt_bytes) {
            header_ok = false;
            fail_reason = "cached text is longer than prompt";
        } else {
            cached_text = kv_xmalloc((size_t)text_bytes + 1);
            if (fread(cached_text, 1, text_bytes, fp) != text_bytes) {
                header_ok = false;
                fail_reason = "truncated cached text";
            } else {
                cached_text[text_bytes] = '\0';
                char text_sha[41];
                ds4_kvstore_sha1_bytes_hex(cached_text, text_bytes, text_sha);
                if (strcmp(text_sha, e.sha)) {
                    header_ok = false;
                    fail_reason = "cached text hash mismatch";
                } else if (!ds4_kvstore_byte_prefix_match(prompt_text, prompt_bytes,
                                                          cached_text, text_bytes)) {
                    header_ok = false;
                    fail_reason = "cached text prefix mismatch";
                }
            }
        }
    }
    /* Validate any multimodal image trailer BEFORE touching live GPU state or
     * reading the KV payload. Literal prompt text can never impersonate an image. */
    if (header_ok && (hdr.ext_flags & DS4_KVSTORE_EXT_VISION_STATE)) {
        const off_t payload_off = ftello(fp);
        const uint64_t vision_off = payload_off >= 0
            ? (uint64_t)payload_off + hdr.payload_bytes : UINT64_MAX;
        if (payload_off < 0 || hdr.payload_bytes > UINT64_MAX - (uint64_t)payload_off ||
            vision_off > (uint64_t)INT64_MAX ||
            fseeko(fp, (off_t)vision_off, SEEK_SET) != 0 ||
            !kv_vision_trailer_read(fp, saved_images, KV_VISION_MAX_IMAGES,
                                    &saved_image_count, &vision_trailer_bytes)) {
            header_ok = false;
            fail_reason = "corrupt or missing vision trailer";
        } else if (!kv_vision_matches_incoming(saved_images, saved_image_count,
                                               hdr.tokens, images, image_count)) {
            header_ok = false;
            fail_reason = "cached vision identities do not match request";
        } else if (fseeko(fp, payload_off, SEEK_SET) != 0) {
            header_ok = false;
            fail_reason = "failed to rewind to KV payload";
        }
    }
    char err[160] = {0};
    int loaded = 0;
    if (header_ok &&
        ds4_session_load_payload_with_vision(session, fp, hdr.payload_bytes,
                                             saved_images, saved_image_count,
                                             err, sizeof(err)) == 0)
    {
        const ds4_tokens *loaded_tokens = ds4_session_tokens(session);
        if (loaded_tokens && loaded_tokens->len == (int)hdr.tokens) {
            loaded = (int)hdr.tokens;
            if (effective_prompt && image_count == 0) {
                /* The cache lookup was by bytes, but the graph state is still
                 * the exact token history stored in the payload.  Build the
                 * prompt from that exact history and tokenize only the text
                 * suffix after the byte prefix. */
                ds4_kvstore_build_prompt_from_exact_prefix_and_text_suffix(
                    engine, loaded_tokens, prompt_text + text_bytes,
                    effective_prompt);
            }
            if (vision_trailer_bytes > 0) {
                if (fseeko(fp, (off_t)vision_trailer_bytes, SEEK_CUR) != 0)
                    hooks = NULL;
            }
            if (hooks && hooks->load && (hdr.ext_flags & hooks->ext_flag)) {
                hooks->load(hooks->ud, fp, hooks->load_wanted);
            }
        } else {
            ds4_session_invalidate(session);
            unlink(path);
            kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                    "%s: kv cache discarded corrupt text-prefix payload%s%s %s",
                    kv_log_name(kc),
                    responses_protocol ? " " : "",
                    responses_protocol ? "RESPPROTO" : "",
                    path);
        }
    } else {
        if (header_ok) ds4_session_invalidate(session);
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache load failed%s%s %s: %s load=%.1f ms",
                kv_log_name(kc),
                responses_protocol ? " " : "",
                responses_protocol ? "RESPPROTO" : "",
                path,
                header_ok ? err : fail_reason,
                (kv_now_sec() - load_t0) * 1000.0);
    }
    fclose(fp);

    if (loaded > 0) {
        const double load_ms = (kv_now_sec() - load_t0) * 1000.0;
        kc->continued_last_store_tokens = loaded;
        const char *key_kind = ds4_kvstore_key_kind(hdr.ext_flags);
        ds4_kvstore_touch_file(path, hdr.hits + 1);
        kv_logf(kc, DS4_KVSTORE_LOG_KVCACHE,
                "%s: kv cache hit text%s%s tokens=%d text=%u images=%zu quant=%u key=%s load=%.1f ms file=%s",
                kv_log_name(kc),
                responses_protocol ? " " : "",
                responses_protocol ? "RESPPROTO" : "",
                loaded, text_bytes, saved_image_count, hdr.quant_bits, key_kind, load_ms, path);
        if (result) {
            result->tokens = loaded;
            result->text_bytes = text_bytes;
            result->image_count = (uint32_t)saved_image_count;
            result->quant_bits = hdr.quant_bits;
            result->ext_flags = hdr.ext_flags;
            result->load_ms = load_ms;
            result->path = kv_xstrdup(path);
        }
    }
    free(cached_text);
    free(path);
    return loaded;
}

int ds4_kvstore_try_load_text(ds4_kvstore *kc,
                              ds4_engine *engine,
                              ds4_session *session,
                              const char *prompt_text,
                              ds4_tokens *effective_prompt,
                              ds4_kvstore_load_result *result,
                              const ds4_kvstore_trailer_hooks *hooks,
                              bool responses_protocol) {
    return ds4_kvstore_try_load_text_with_vision(
        kc, engine, session, prompt_text, NULL, 0,
        effective_prompt, result, hooks, responses_protocol);
}

void ds4_kvstore_load_result_free(ds4_kvstore_load_result *result) {
    if (!result) return;
    free(result->path);
    memset(result, 0, sizeof(*result));
}
