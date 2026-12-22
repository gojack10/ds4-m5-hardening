#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "ds4_engram.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

bool ds4_engram_layout_valid(const ds4_engram_layout *l) {
    if (!l || !l->token_map || !l->vocab_size ||
        !l->compressed_vocab_size || l->compressed_vocab_size > INT32_MAX ||
        l->pad_id >= l->compressed_vocab_size) return false;
    for (uint32_t i = 0; i < l->vocab_size; i++)
        if (l->token_map[i] >= l->compressed_vocab_size) return false;
    for (int layer = 0; layer < DS4_ENGRAM_LAYERS; layer++) {
        for (int i = 0; i < DS4_ENGRAM_NGRAM; i++) {
            uint64_t m = l->multipliers[layer][i];
            if (!(m & 1) || m > (uint64_t)INT64_MAX / l->compressed_vocab_size)
                return false;
        }
        uint64_t total = 0;
        for (int i = 0; i < DS4_ENGRAM_COLS; i++) {
            if (l->primes[layer][i] < 2) return false;
            total += l->primes[layer][i];
        }
        if (total != l->rows[layer]) return false;
    }
    return true;
}

void ds4_engram_history_reset(ds4_engram_history *h) {
    for (int i = 0; i < DS4_ENGRAM_NGRAM - 1; i++) h->tail[i] = DS4_ENGRAM_DEAD;
}

bool ds4_engram_hash(const ds4_engram_layout *l, ds4_engram_history *h,
                     const int *tokens, const uint8_t *mask, size_t count,
                     uint32_t *rows) {
    if (!l || !h || !l->token_map || (count && (!tokens || !rows)) ||
        count > SIZE_MAX / (DS4_ENGRAM_LAYERS * DS4_ENGRAM_COLS * sizeof(*rows)))
        return false;
    for (int i = 0; i < DS4_ENGRAM_NGRAM - 1; i++) {
        if (h->tail[i] < DS4_ENGRAM_DEAD ||
            (h->tail[i] >= 0 && (uint32_t)h->tail[i] >= l->compressed_vocab_size))
            return false;
    }
    for (size_t i = 0; i < count; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= l->vocab_size) return false;
    }
    for (size_t i = 0; i < count; i++) {
        int32_t current = mask && !mask[i] ? DS4_ENGRAM_DEAD :
                          (int32_t)l->token_map[tokens[i]];
        uint32_t ids[DS4_ENGRAM_NGRAM];
        bool blocked = false;
        for (int j = 0; j < DS4_ENGRAM_NGRAM; j++) {
            int32_t id = j ? h->tail[j - 1] : current;
            blocked |= id == DS4_ENGRAM_DEAD;
            ids[j] = blocked ? l->pad_id : (uint32_t)id;
        }
        for (int layer = 0; layer < DS4_ENGRAM_LAYERS; layer++) {
            uint64_t hash = (uint64_t)ids[0] * l->multipliers[layer][0];
            uint32_t offset = 0;
            for (int j = 1; j < DS4_ENGRAM_NGRAM; j++) {
                hash ^= (uint64_t)ids[j] * l->multipliers[layer][j];
                for (int head = 0; head < DS4_ENGRAM_HEADS; head++) {
                    int col = (j - 1) * DS4_ENGRAM_HEADS + head;
                    uint32_t prime = l->primes[layer][col];
                    *rows++ = (uint32_t)(hash % prime) + offset;
                    offset += prime;
                }
            }
        }
        for (int j = DS4_ENGRAM_NGRAM - 2; j > 0; j--) h->tail[j] = h->tail[j - 1];
        h->tail[0] = current;
    }
    return true;
}

bool ds4_engram_table_open(ds4_engram_table *t, const char *path,
                           uint64_t offset, uint32_t rows) {
    if (!t) return false;
    *t = (ds4_engram_table){.fd = -1};
    uint64_t bytes = (uint64_t)rows * DS4_ENGRAM_ROW_BYTES;
    if (!path || !rows || offset > INT64_MAX || bytes > INT64_MAX - offset) {
        errno = EINVAL;
        return false;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0) goto fail;
    if (!S_ISREG(st.st_mode) || st.st_size < 0 || offset + bytes > (uint64_t)st.st_size) {
        errno = EINVAL;
        goto fail;
    }
#ifdef __APPLE__
    if (fcntl(fd, F_NOCACHE, 1) != 0 || fcntl(fd, F_RDAHEAD, 0) != 0) goto fail;
#elif defined(POSIX_FADV_RANDOM)
    /* Hashed rows are scattered across the table. Read-ahead fetches unused
     * pages and competes with the model's limited memory headroom. */
    (void)posix_fadvise(fd, (off_t)offset, (off_t)bytes, POSIX_FADV_RANDOM);
#endif
    *t = (ds4_engram_table){.fd = fd, .offset = offset, .rows = rows};
    return true;
fail: {
        int saved = errno;
        close(fd);
        errno = saved;
        return false;
    }
}

void ds4_engram_table_close(ds4_engram_table *t) {
    if (!t) return;
    if (t->fd >= 0) close(t->fd);
    *t = (ds4_engram_table){.fd = -1};
}

static bool read_row(int fd, uint64_t offset, uint8_t row[DS4_ENGRAM_ROW_BYTES]) {
    size_t done = 0;
    while (done < DS4_ENGRAM_ROW_BYTES) {
        ssize_t n = pread(fd, row + done, DS4_ENGRAM_ROW_BYTES - done,
                          (off_t)(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (n == 0) errno = EIO;
            return false;
        }
        done += (size_t)n;
    }
    return true;
}

static float e4m3(uint8_t byte) {
    int exponent = (byte >> 3) & 15, mantissa = byte & 7;
    float value = exponent ? ldexpf((float)(8 + mantissa), exponent - 10) :
                             ldexpf((float)mantissa, -9);
    return byte & 128 ? -value : value;
}

/* All code/scale pairs fit in 128 KiB; this is a format lookup, not a cache
 * of model rows. Preserve the reference's F32 scaling and BF16 rounding. */
static uint16_t engram_bf16[256][256];
static pthread_once_t engram_bf16_once = PTHREAD_ONCE_INIT;

static void init_engram_bf16(void) {
    for (unsigned scale = 0; scale < 256; scale++) {
        for (unsigned code = 0; code < 256; code++) {
            uint16_t result = UINT16_MAX;
            if ((code & 127u) != 127u && scale != 255u) {
                float value = ldexpf(e4m3((uint8_t)code), (int)scale - 127);
                uint32_t bits;
                memcpy(&bits, &value, sizeof(bits));
                bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
                if ((bits & 0x7f800000u) != 0x7f800000u) result = (uint16_t)(bits >> 16);
            }
            engram_bf16[scale][code] = result;
        }
    }
}

static bool read_span(int fd, uint64_t offset, uint8_t *buf, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, buf + done, len - done, (off_t)(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (n == 0) errno = EIO;
            return false;
        }
        done += (size_t)n;
    }
    return true;
}

static inline bool decode_engram_row(const uint8_t raw[DS4_ENGRAM_ROW_BYTES], float *out) {
    uint32_t *dst32 = (uint32_t *)out;
    for (int g = 0; g < DS4_ENGRAM_DIM / 32; g++) {
        const uint16_t *lut = engram_bf16[raw[DS4_ENGRAM_DIM + g]];
        const uint8_t *src = raw + g * 32;
        uint32_t *d = dst32 + g * 32;
        for (int k = 0; k < 32; k++) {
            const uint16_t value = lut[src[k]];
            if (value == UINT16_MAX) {
                errno = EDOM;
                return false;
            }
            d[k] = (uint32_t)value << 16;
        }
    }
    return true;
}

bool ds4_engram_read(const ds4_engram_table *t, const uint32_t *rows,
                     size_t count, float *out) {
    if (!t || t->fd < 0 || (count && (!rows || !out)) ||
        count > SIZE_MAX / (DS4_ENGRAM_DIM * sizeof(*out))) {
        errno = EINVAL;
        return false;
    }
    for (size_t i = 0; i < count; i++) {
        if (rows[i] >= t->rows) {
            errno = EINVAL;
            return false;
        }
    }
    pthread_once(&engram_bf16_once, init_engram_bf16);
    uint8_t raw[DS4_ENGRAM_ROW_BYTES];
    for (size_t i = 0; i < count; i++) {
        if (!read_row(t->fd, t->offset + (uint64_t)rows[i] * sizeof(raw), raw)) return false;
        if (!decode_engram_row(raw, out + i * DS4_ENGRAM_DIM)) return false;
    }
    return true;
}

typedef struct {
    uint32_t row, output;
} engram_request;

static int request_order(const void *a, const void *b) {
    const engram_request *x = a, *y = b;
    return (x->row > y->row) - (x->row < y->row);
}

#ifdef __APPLE__
enum { ENGRAM_READERS = 384, ENGRAM_PARALLEL_MIN_ROWS = 8 };
#else
/* Unlike dispatch's shared pool, this path creates threads for each batch. */
enum { ENGRAM_READERS = 16, ENGRAM_PARALLEL_MIN_ROWS = 256 };
#endif

typedef struct {
    const ds4_engram_table *table;
    const engram_request *request;
    float *out;
    size_t count, readers, chunk;
    _Atomic size_t next_idx;
    _Atomic bool failed;
    int error[ENGRAM_READERS];
} engram_batch;

static void read_batch_part(void *context, size_t part) {
    engram_batch *batch = context;
    const engram_request *request = batch->request;
    const ds4_engram_table *table = batch->table;
    const size_t count = batch->count;
    const size_t chunk = batch->chunk;
    enum { MAX_COALESCE_GAP = 61, BUF_BYTES = (MAX_COALESCE_GAP + 1) * DS4_ENGRAM_ROW_BYTES };
    uint8_t buf[BUF_BYTES];

    for (;;) {
        if (atomic_load_explicit(&batch->failed, memory_order_relaxed)) return;
        const size_t raw_begin = atomic_fetch_add_explicit(&batch->next_idx, chunk, memory_order_relaxed);
        if (raw_begin >= count) break;
        const size_t raw_end = raw_begin + chunk < count ? raw_begin + chunk : count;

        size_t begin = raw_begin;
        if (begin > 0) {
            const uint32_t prev_row = request[begin - 1].row;
            while (begin < count && request[begin].row == prev_row) begin++;
        }
        if (begin >= raw_end) continue;
        size_t end = raw_end;
        if (end < count) {
            const uint32_t last_row = request[end - 1].row;
            while (end < count && request[end].row == last_row) end++;
        }

        size_t i = begin;
        while (i < end) {
            const uint32_t start_row = request[i].row;
            /* Coalesce nearby sorted rows within a single <=16 KiB NVMe read. */
            size_t j = i + 1;
            while (j < end && request[j].row - start_row <= MAX_COALESCE_GAP) {
                j++;
            }
            const uint32_t end_row = request[j - 1].row;
            const size_t span_bytes = (size_t)(end_row - start_row + 1u) * DS4_ENGRAM_ROW_BYTES;
            if (!read_span(table->fd, table->offset + (uint64_t)start_row * DS4_ENGRAM_ROW_BYTES,
                           buf, span_bytes)) {
                batch->error[part] = errno ? errno : EIO;
                atomic_store_explicit(&batch->failed, true, memory_order_relaxed);
                return;
            }
            const float *prev_dst = NULL;
            uint32_t prev_r = UINT32_MAX;
            for (size_t k = i; k < j; k++) {
                float *dst = batch->out + (size_t)request[k].output * DS4_ENGRAM_DIM;
                const uint32_t r = request[k].row;
                if (prev_dst && r == prev_r) {
                    memcpy(dst, prev_dst, DS4_ENGRAM_DIM * sizeof(*dst));
                } else {
                    const uint8_t *raw = buf + (size_t)(r - start_row) * DS4_ENGRAM_ROW_BYTES;
                    if (!decode_engram_row(raw, dst)) {
                        batch->error[part] = errno ? errno : EDOM;
                        atomic_store_explicit(&batch->failed, true, memory_order_relaxed);
                        return;
                    }
                    prev_dst = dst;
                    prev_r = r;
                }
            }
            i = j;
        }
    }
}

#ifdef __APPLE__
/* Persistent I/O pthread pool for high-QD NVMe random reads: unlike
 * dispatch_apply_f (which caps active workers near physical core count),
 * dedicated blocking pread threads sustain 64-128 in-flight NVMe reads. */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t work_cv;
    pthread_cond_t done_cv;
    pthread_t threads[ENGRAM_READERS];
    size_t n_threads;
    engram_batch *cur_batch;
    size_t cur_readers;
    size_t remaining;
    uint64_t gen;
    bool busy;
} engram_io_pool;

static engram_io_pool g_engram_io_pool = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .work_cv = PTHREAD_COND_INITIALIZER,
    .done_cv = PTHREAD_COND_INITIALIZER,
};

typedef struct {
    size_t index;
} engram_io_worker_arg;

static engram_io_worker_arg g_engram_io_args[ENGRAM_READERS];

static void *engram_io_worker_main(void *arg) {
    const size_t idx = ((engram_io_worker_arg *)arg)->index;
    uint64_t seen = 0;
    pthread_mutex_lock(&g_engram_io_pool.mu);
    for (;;) {
        while (g_engram_io_pool.gen == seen) {
            pthread_cond_wait(&g_engram_io_pool.work_cv, &g_engram_io_pool.mu);
        }
        seen = g_engram_io_pool.gen;
        engram_batch *batch = g_engram_io_pool.cur_batch;
        const size_t readers = g_engram_io_pool.cur_readers;
        pthread_mutex_unlock(&g_engram_io_pool.mu);

        if (batch && idx < readers) {
            read_batch_part(batch, idx);
        }

        pthread_mutex_lock(&g_engram_io_pool.mu);
        if (idx < readers && --g_engram_io_pool.remaining == 0) {
            pthread_cond_signal(&g_engram_io_pool.done_cv);
        }
    }
    return NULL;
}

static bool engram_io_pool_run(engram_batch *batch, size_t readers) {
    if (readers > ENGRAM_READERS) readers = ENGRAM_READERS;
    pthread_mutex_lock(&g_engram_io_pool.mu);
    while (g_engram_io_pool.busy) {
        pthread_cond_wait(&g_engram_io_pool.done_cv, &g_engram_io_pool.mu);
    }
    pthread_attr_t attr;
    const bool have_attr = (pthread_attr_init(&attr) == 0);
    if (have_attr) (void)pthread_attr_setstacksize(&attr, 256u * 1024u);
    while (g_engram_io_pool.n_threads < readers) {
        const size_t i = g_engram_io_pool.n_threads;
        g_engram_io_args[i].index = i;
        if (pthread_create(&g_engram_io_pool.threads[i], have_attr ? &attr : NULL,
                           engram_io_worker_main, &g_engram_io_args[i]) != 0) {
            break;
        }
        g_engram_io_pool.n_threads++;
    }
    if (have_attr) pthread_attr_destroy(&attr);
    if (g_engram_io_pool.n_threads < 2) {
        pthread_mutex_unlock(&g_engram_io_pool.mu);
        return false;
    }
    if (readers > g_engram_io_pool.n_threads) readers = g_engram_io_pool.n_threads;
    batch->readers = readers;
    g_engram_io_pool.busy = true;
    g_engram_io_pool.cur_batch = batch;
    g_engram_io_pool.cur_readers = readers;
    g_engram_io_pool.remaining = readers;
    g_engram_io_pool.gen++;
    pthread_cond_broadcast(&g_engram_io_pool.work_cv);
    while (g_engram_io_pool.remaining > 0) {
        pthread_cond_wait(&g_engram_io_pool.done_cv, &g_engram_io_pool.mu);
    }
    g_engram_io_pool.cur_batch = NULL;
    g_engram_io_pool.busy = false;
    pthread_cond_broadcast(&g_engram_io_pool.done_cv);
    pthread_mutex_unlock(&g_engram_io_pool.mu);
    return true;
}
#else
typedef struct {
    engram_batch *batch;
    size_t part;
} engram_reader;

static void *read_batch_thread(void *context) {
    engram_reader *reader = context;
    read_batch_part(reader->batch, reader->part);
    return NULL;
}
#endif

bool ds4_engram_read_batch(const ds4_engram_table *t, const uint32_t *rows,
                           size_t tokens, size_t stride, float *out) {
    if (!t || t->fd < 0 || (tokens && (!rows || !out || stride < DS4_ENGRAM_COLS)) ||
        tokens > SIZE_MAX / (DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(*out)) ||
        (tokens && tokens - 1 > (SIZE_MAX / sizeof(*rows) - DS4_ENGRAM_COLS) / stride)) {
        errno = EINVAL;
        return false;
    }
    for (size_t i = 0; i < tokens; i++) {
        for (size_t j = 0; j < DS4_ENGRAM_COLS; j++) {
            if (rows[i * stride + j] >= t->rows) {
                errno = EINVAL;
                return false;
            }
        }
    }
    if (!tokens) return true;
    pthread_once(&engram_bf16_once, init_engram_bf16);
    enum { BATCH_TOKENS = 4096 };
    const size_t cap = tokens < BATCH_TOKENS ? tokens : BATCH_TOKENS;
    engram_request *request = malloc(cap * DS4_ENGRAM_COLS * sizeof(*request));
    if (!request) return false;
    bool ok = true;
    size_t max_readers = ENGRAM_READERS;
    const char *env_r = getenv("DS4_ENGRAM_READERS");
    if (env_r && env_r[0]) {
        unsigned long v = strtoul(env_r, NULL, 10);
        if (v >= 1 && v <= ENGRAM_READERS) max_readers = (size_t)v;
    }
    for (size_t start = 0; ok && start < tokens; start += cap) {
        const size_t n = tokens - start < cap ? tokens - start : cap;
        const size_t count = n * DS4_ENGRAM_COLS;
        for (size_t i = 0; i < count; i++) {
            request[i] = (engram_request){
                rows[(start + i / DS4_ENGRAM_COLS) * stride + i % DS4_ENGRAM_COLS],
                (uint32_t)i
            };
        }
        qsort(request, count, sizeof(*request), request_order);
        const size_t chunk = count <= 256 ? 1 : (count <= 2048 ? 16 : 64);
        engram_batch batch = {.table = t, .request = request, .count = count,
            .out = out + start * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM, .readers = 1, .chunk = chunk};
        atomic_init(&batch.next_idx, 0);
        atomic_init(&batch.failed, false);
        /* Fixed concurrency hides random-read latency without caching the table.
         * Each worker owns disjoint output rows; all finish before GPU use. */
        if (count >= ENGRAM_PARALLEL_MIN_ROWS) {
            batch.readers = count < max_readers ? count : max_readers;
#ifdef __APPLE__
            if (count >= 256u) {
                const size_t n_chunks = (count + chunk - 1u) / chunk;
                size_t nr = batch.readers < n_chunks ? batch.readers : n_chunks;
                if (nr < 2u || !engram_io_pool_run(&batch, nr)) {
                    const size_t gcd_r = batch.readers > 64u ? 64u : batch.readers;
                    batch.readers = gcd_r;
                    dispatch_apply_f(gcd_r,
                        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &batch, read_batch_part);
                }
            } else {
                const size_t gcd_r = batch.readers > 64u ? 64u : batch.readers;
                batch.readers = gcd_r;
                dispatch_apply_f(gcd_r,
                    dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), &batch, read_batch_part);
            }
#else
            pthread_t threads[ENGRAM_READERS - 1];
            engram_reader readers[ENGRAM_READERS - 1];
            size_t started = 0;
            for (size_t part = 1; part < batch.readers; part++) {
                readers[started] = (engram_reader){&batch, part};
                if (pthread_create(&threads[started], NULL, read_batch_thread,
                                   &readers[started])) break;
                started++;
            }
            read_batch_part(&batch, 0);
            /* Thread exhaustion only reduces concurrency, not correctness. */
            for (size_t part = started + 1; part < batch.readers; part++)
                read_batch_part(&batch, part);
            for (size_t part = 0; part < started; part++)
                if (pthread_join(threads[part], NULL)) abort();
#endif
        } else {
            read_batch_part(&batch, 0);
        }
        for (size_t i = 0; i < batch.readers; i++) {
            if (batch.error[i]) {
                errno = batch.error[i];
                ok = false;
                break;
            }
        }
    }
    int saved = errno;
    free(request);
    errno = saved;
    return ok;
}

struct ds4_engram_prefetch {
    const ds4_engram_table *table;
    const uint32_t *rows;
    size_t tokens, stride;
    float *out;
    bool ok;
    int error;
    _Atomic bool done;
#ifdef __APPLE__
    dispatch_group_t group;
#else
    pthread_t thread;
    bool threaded;
#endif
};

static void prefetch_run(void *context) {
    ds4_engram_prefetch *p = context;
    p->ok = ds4_engram_read_batch(p->table, p->rows, p->tokens, p->stride, p->out);
    if (!p->ok) p->error = errno ? errno : EIO;
    atomic_store_explicit(&p->done, true, memory_order_release);
}

#ifndef __APPLE__
static void *prefetch_thread(void *context) {
    prefetch_run(context);
    return NULL;
}
#endif

ds4_engram_prefetch *ds4_engram_read_batch_start(const ds4_engram_table *table, const uint32_t *rows,
                                                 size_t tokens, size_t stride, float *out) {
    ds4_engram_prefetch *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    *p = (ds4_engram_prefetch){.table = table, .rows = rows, .tokens = tokens, .stride = stride, .out = out};
#ifdef __APPLE__
    p->group = dispatch_group_create();
    dispatch_group_async_f(p->group, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), p, prefetch_run);
#else
    p->threaded = pthread_create(&p->thread, NULL, prefetch_thread, p) == 0;
    if (!p->threaded) prefetch_run(p);
#endif
    return p;
}

/* Page-cache warmer.  Sequential reads fill the kernel's cache with the table
 * once; the uncached row readers then hit it instead of the device.  Spread
 * prefill rows are the worst access pattern for external SSDs: a USB drive
 * served ~6K random rows/s over the 189 GiB span, ~12 s per 2K prefill, but
 * streams the whole span at ~1 GB/s.  Clean cached pages stay reclaimable, so
 * the warmer is a hint, never a reservation: it stops at memory pressure. */
enum { WARM_THREADS = 4 };
#define WARM_CHUNK ((uint64_t)8 << 20)

struct ds4_engram_warm {
    int fd;
    uint64_t begin, end, next;
    _Atomic bool stop;
    bool done, ok;
    double started, seconds;
    pthread_mutex_t lock;
    pthread_cond_t cond;
    unsigned running;
    pthread_t thread[WARM_THREADS];
    unsigned threads;
};

static double warm_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

static bool warm_pressure(void) {
#ifdef __APPLE__
    int level = 0;
    size_t len = sizeof(level);
    /* 1 normal, 2 warn, 4 critical. */
    return sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &len, NULL, 0) == 0 &&
           level > 1;
#else
    return false;
#endif
}

static void *warm_thread(void *arg) {
    ds4_engram_warm *w = arg;
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#endif
    uint8_t *buf = malloc(WARM_CHUNK);
    bool ok = buf != NULL;
    for (unsigned n = 0; ok && !w->stop; n++) {
        const uint64_t off = __atomic_fetch_add(&w->next, WARM_CHUNK, __ATOMIC_RELAXED);
        if (off >= w->end) break;
        if (!(n & 63) && warm_pressure()) {
            w->stop = true;
            ok = false;
            break;
        }
        size_t left = (size_t)(w->end - off < WARM_CHUNK ? w->end - off : WARM_CHUNK);
        const uint64_t end = off + left;
        while (left) {
            /* A short read still warms those pages; only the file offset advances. */
            const ssize_t got = pread(w->fd, buf, left, (off_t)(end - left));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0 || (size_t)got > left) {
                ok = false;
                break;
            }
            left -= (size_t)got;
        }
    }
    free(buf);
    pthread_mutex_lock(&w->lock);
    if (!ok) w->ok = false;
    if (--w->running == 0) {
        w->done = true;
        w->seconds = warm_now() - w->started;
        pthread_cond_broadcast(&w->cond);
    }
    pthread_mutex_unlock(&w->lock);
    return NULL;
}

uint64_t ds4_engram_physical_memory(void) {
#ifdef __APPLE__
    uint64_t bytes = 0;
    size_t len = sizeof(bytes);
    return sysctlbyname("hw.memsize", &bytes, &len, NULL, 0) == 0 ? bytes : 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    return pages > 0 && page > 0 ? (uint64_t)pages * (uint64_t)page : 0;
#endif
}

ds4_engram_warm *ds4_engram_warm_start(const char *path, uint64_t offset, uint64_t bytes) {
    if (!path || !bytes || offset > INT64_MAX || bytes > INT64_MAX - offset) return NULL;
    ds4_engram_warm *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
    w->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (w->fd < 0) {
        free(w);
        return NULL;
    }
    w->begin = w->next = offset;
    w->end = offset + bytes;
    w->ok = true;
    w->started = warm_now();
    pthread_mutex_init(&w->lock, NULL);
    pthread_cond_init(&w->cond, NULL);
    for (unsigned i = 0; i < WARM_THREADS; i++) {
        pthread_mutex_lock(&w->lock);
        w->running++;
        pthread_mutex_unlock(&w->lock);
        if (pthread_create(&w->thread[i], NULL, warm_thread, w)) {
            pthread_mutex_lock(&w->lock);
            w->running--;
            pthread_mutex_unlock(&w->lock);
            break;
        }
        w->threads++;
    }
    if (!w->threads) {
        ds4_engram_warm_stop(w);
        return NULL;
    }
    return w;
}

bool ds4_engram_warm_wait(ds4_engram_warm *w, double *seconds) {
    if (!w) return false;
    pthread_mutex_lock(&w->lock);
    while (!w->done) pthread_cond_wait(&w->cond, &w->lock);
    const bool ok = w->ok;
    if (seconds) *seconds = w->seconds;
    pthread_mutex_unlock(&w->lock);
    return ok;
}

void ds4_engram_warm_stop(ds4_engram_warm *w) {
    if (!w) return;
    w->stop = true;
    for (unsigned i = 0; i < w->threads; i++)
        if (pthread_join(w->thread[i], NULL)) abort();
    pthread_mutex_destroy(&w->lock);
    pthread_cond_destroy(&w->cond);
    close(w->fd);
    free(w);
}

bool ds4_engram_read_batch_ready(const ds4_engram_prefetch *p) {
    return p && atomic_load_explicit(&p->done, memory_order_acquire) && p->ok;
}

bool ds4_engram_read_batch_finish(ds4_engram_prefetch *p) {
    if (!p) return false;
#ifdef __APPLE__
    dispatch_group_wait(p->group, DISPATCH_TIME_FOREVER);
    dispatch_release(p->group);
#else
    if (p->threaded && pthread_join(p->thread, NULL)) abort();
#endif
    const bool ok = p->ok;
    if (!ok) errno = p->error;
    free(p);
    return ok;
}

enum { TOKEN_READERS = 24 };

typedef struct {
    pthread_t thread;
    ds4_engram_reader *reader;
    unsigned index;
} engram_read_worker;

struct ds4_engram_reader {
    engram_read_worker workers[TOKEN_READERS];
    unsigned threads;
    pthread_mutex_t mutex;
    pthread_cond_t work, done;
    bool active, shutdown;
    uint64_t generation;
    _Atomic unsigned completed[2];
    int errors[2];
    ds4_engram_table tables[2];
    uint32_t ids[2][DS4_ENGRAM_COLS];
    float *out;
};

static void *read_token_thread(void *context) {
    const engram_read_worker *worker = context;
    ds4_engram_reader *r = worker->reader;
    const unsigned index = worker->index;
    uint64_t seen = 0;
    pthread_mutex_lock(&r->mutex);
    for (;;) {
        while (r->generation == seen && !r->shutdown) pthread_cond_wait(&r->work, &r->mutex);
        if (r->shutdown) break;
        seen = r->generation;
        pthread_mutex_unlock(&r->mutex);
        for (unsigned table = 0; table < 2; table++) {
            const unsigned first = index * DS4_ENGRAM_COLS / TOKEN_READERS;
            const unsigned end = (index + 1u) * DS4_ENGRAM_COLS / TOKEN_READERS;
            const bool ok = ds4_engram_read(&r->tables[table], r->ids[table] + first,
                end - first, r->out + (table * DS4_ENGRAM_COLS + first) * DS4_ENGRAM_DIM);
            const int error = ok ? 0 : errno ? errno : EIO;
            pthread_mutex_lock(&r->mutex);
            if (!r->errors[table]) r->errors[table] = error;
            const unsigned done = atomic_load_explicit(&r->completed[table], memory_order_relaxed) + 1u;
            atomic_store_explicit(&r->completed[table], done, memory_order_release);
            if (done == TOKEN_READERS) {
                if (table == 1) r->active = false;
                pthread_cond_broadcast(&r->done);
            }
            pthread_mutex_unlock(&r->mutex);
        }
        pthread_mutex_lock(&r->mutex);
    }
    pthread_mutex_unlock(&r->mutex);
    return NULL;
}

ds4_engram_reader *ds4_engram_reader_create(void) {
    ds4_engram_reader *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    int error = pthread_mutex_init(&r->mutex, NULL);
    if (error) goto fail;
    error = pthread_cond_init(&r->work, NULL);
    if (error) goto mutex;
    error = pthread_cond_init(&r->done, NULL);
    if (error) goto work;
    for (unsigned i = 0; i < TOKEN_READERS; i++) {
        r->workers[i].reader = r;
        r->workers[i].index = i;
        error = pthread_create(&r->workers[i].thread, NULL, read_token_thread, &r->workers[i]);
        if (error) break;
        r->threads++;
    }
    if (!error) return r;
    pthread_mutex_lock(&r->mutex);
    r->shutdown = true;
    pthread_cond_broadcast(&r->work);
    pthread_mutex_unlock(&r->mutex);
    for (unsigned i = 0; i < r->threads; i++)
        if (pthread_join(r->workers[i].thread, NULL)) abort();
    pthread_cond_destroy(&r->done);
work:
    pthread_cond_destroy(&r->work);
mutex:
    pthread_mutex_destroy(&r->mutex);
fail:
    free(r);
    errno = error;
    return NULL;
}

bool ds4_engram_reader_start(ds4_engram_reader *r,
    const ds4_engram_table tables[2], const uint32_t ids[2][DS4_ENGRAM_COLS], float *out) {
    if (!r || !tables || !ids || !out) { errno = EINVAL; return false; }
    for (unsigned t = 0; t < 2; t++) {
        if (tables[t].fd < 0) { errno = EINVAL; return false; }
        for (unsigned col = 0; col < DS4_ENGRAM_COLS; col++)
            if (ids[t][col] >= tables[t].rows) { errno = EINVAL; return false; }
    }
    pthread_mutex_lock(&r->mutex);
    if (r->active || r->shutdown) {
        pthread_mutex_unlock(&r->mutex);
        errno = EBUSY;
        return false;
    }
    memcpy(r->tables, tables, sizeof(r->tables));
    memcpy(r->ids, ids, sizeof(r->ids));
    memset(r->errors, 0, sizeof(r->errors));
    r->out = out;
    atomic_store_explicit(&r->completed[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&r->completed[1], 0u, memory_order_relaxed);
    r->generation++;
    r->active = true;
    pthread_cond_broadcast(&r->work);
    pthread_mutex_unlock(&r->mutex);
    return true;
}

bool ds4_engram_reader_ready(const ds4_engram_reader *r, unsigned table) {
    if (!r || table >= 2) return false;
    return atomic_load_explicit(&r->completed[table], memory_order_acquire) == TOKEN_READERS &&
           r->errors[table] == 0;
}

bool ds4_engram_reader_wait(ds4_engram_reader *r, unsigned table) {
    if (!r || table >= 2) { errno = EINVAL; return false; }
    pthread_mutex_lock(&r->mutex);
    if (!r->active && !atomic_load_explicit(&r->completed[1], memory_order_relaxed)) {
        pthread_mutex_unlock(&r->mutex);
        errno = EINVAL;
        return false;
    }
    while (atomic_load_explicit(&r->completed[table], memory_order_relaxed) < TOKEN_READERS)
        pthread_cond_wait(&r->done, &r->mutex);
    const int error = r->errors[table];
    pthread_mutex_unlock(&r->mutex);
    if (error) errno = error;
    return !error;
}

void ds4_engram_reader_free(ds4_engram_reader *r) {
    if (!r) return;
    pthread_mutex_lock(&r->mutex);
    r->shutdown = true;
    pthread_cond_broadcast(&r->work);
    pthread_mutex_unlock(&r->mutex);
    for (unsigned i = 0; i < r->threads; i++)
        if (pthread_join(r->workers[i].thread, NULL)) abort();
    pthread_cond_destroy(&r->done);
    pthread_cond_destroy(&r->work);
    pthread_mutex_destroy(&r->mutex);
    free(r);
}
