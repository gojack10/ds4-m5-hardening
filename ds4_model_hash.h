#ifndef DS4_MODEL_HASH_H
#define DS4_MODEL_HASH_H
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <errno.h>
#include <unistd.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <stdio.h>
#include <stddef.h>
#include <inttypes.h>
#if defined(__APPLE__)
#include <CommonCrypto/CommonDigest.h>
#endif

/* Read the already-open model, not a path that may now name a different file.
 * Models must remain immutable while in use; reject changes during hashing. */
static inline int ds4_model_fd_sha256(int fd, uint64_t file_size, unsigned char digest[32]) {
#if defined(__APPLE__)
    if (!digest) return 1;
    memset(digest, 0, 32);
    struct stat before, after;
    if (fstat(fd, &before) || !S_ISREG(before.st_mode) ||
        before.st_size < 0 || (uint64_t)before.st_size != file_size) return 1;
    unsigned char *buffer = malloc(1024 * 1024);
    if (!buffer) return 1;
    CC_SHA256_CTX hash;
    CC_SHA256_Init(&hash);
    off_t offset = 0;
    while (offset < before.st_size) {
        size_t count = (size_t)((before.st_size - offset) < 1024 * 1024 ?
                               before.st_size - offset : 1024 * 1024);
        ssize_t n = pread(fd, buffer, count, offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { free(buffer); return 1; }
        CC_SHA256_Update(&hash, buffer, (CC_LONG)n);
        offset += n;
    }
    free(buffer);
    if (fstat(fd, &after) || before.st_size != after.st_size ||
        before.st_mtimespec.tv_sec != after.st_mtimespec.tv_sec ||
        before.st_mtimespec.tv_nsec != after.st_mtimespec.tv_nsec ||
        before.st_ctimespec.tv_sec != after.st_ctimespec.tv_sec ||
        before.st_ctimespec.tv_nsec != after.st_ctimespec.tv_nsec) return 1;
    CC_SHA256_Final(digest, &hash);
    return 0;
#else
    (void)fd; (void)file_size;
    if (digest) memset(digest, 0, 32);
    return 1;
#endif
}

#if defined(__APPLE__)
/* ponytail: a private, local immutable-file cache, not protection against the
 * owner deliberately forging records or modifying an in-use model. Rehash on
 * every identity/time change; disable this cache for an adversarial store. */
typedef struct {
    uint64_t version, dev, ino, size, mtime_sec, mtime_nsec, ctime_sec, ctime_nsec;
    unsigned char digest[32], checksum[32];
} ds4_model_hash_record;

static inline ds4_model_hash_record ds4_model_hash_identity(const struct stat *s) {
    ds4_model_hash_record r = {0};
    r.version = 1; r.dev = s->st_dev; r.ino = s->st_ino; r.size = s->st_size;
    r.mtime_sec = s->st_mtimespec.tv_sec; r.mtime_nsec = s->st_mtimespec.tv_nsec;
    r.ctime_sec = s->st_ctimespec.tv_sec; r.ctime_nsec = s->st_ctimespec.tv_nsec;
    return r;
}
#endif

/* A cache miss/unavailable cache still requires a full successful hash. The
 * caller must compare the returned digest to the adapter on hits AND misses.
 * cache_dir is private to this uid; NULL disables caching. */
static inline int ds4_model_fd_sha256_cached(int fd, uint64_t file_size,
        unsigned char digest[32], const char *cache_dir, int *cache_hit) {
    if (cache_hit) *cache_hit = 0;
#if defined(__APPLE__)
    if (!digest) return 1;
    memset(digest, 0, 32);
    struct stat s;
    if (fstat(fd, &s) || !S_ISREG(s.st_mode) || s.st_size < 0 ||
        (uint64_t)s.st_size != file_size) return 1;
    ds4_model_hash_record identity = ds4_model_hash_identity(&s), record;
    int dir = -1;
    if (cache_dir && (mkdir(cache_dir, 0700) == 0 || errno == EEXIST))
        dir = open(cache_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dir >= 0 && (fstat(dir, &s) || s.st_uid != getuid() || (s.st_mode & 077))) {
        close(dir); dir = -1;
    }
    char name[80];
    snprintf(name, sizeof(name), "%016" PRIx64 "-%016" PRIx64 ".sha256", identity.dev, identity.ino);
    if (dir >= 0) {
        int cached = openat(dir, name, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
        unsigned char checksum[32];
        int valid = cached >= 0 && !fstat(cached, &s) && S_ISREG(s.st_mode) &&
            s.st_uid == getuid() && !(s.st_mode & 077) && s.st_size == sizeof(record) &&
            read(cached, &record, sizeof(record)) == sizeof(record);
        if (cached >= 0) close(cached);
        if (valid) {
            CC_SHA256(&record, offsetof(ds4_model_hash_record, checksum), checksum);
            valid = !memcmp(checksum, record.checksum, sizeof(checksum)) &&
                !memcmp(&identity, &record, offsetof(ds4_model_hash_record, digest));
        }
        if (valid && !fstat(fd, &s)) {
            ds4_model_hash_record after = ds4_model_hash_identity(&s);
            if (!memcmp(&identity, &after, sizeof(identity))) {
                memcpy(digest, record.digest, 32);
                if (cache_hit) *cache_hit = 1;
                close(dir);
                return 0;
            }
        }
    }
    int rc = ds4_model_fd_sha256(fd, file_size, digest);
    /* Tie the digest to the identity observed before hashing, not to a newer
     * file state. The hasher also rejects changes during the actual reads. */
    if (!rc) {
        if (fstat(fd, &s)) rc = 1;
        else {
            ds4_model_hash_record after = ds4_model_hash_identity(&s);
            if (memcmp(&identity, &after, sizeof(identity))) rc = 1;
        }
    }
    if (rc) memset(digest, 0, 32);
    if (!rc && dir >= 0) {
        record = identity;
        memcpy(record.digest, digest, 32);
        CC_SHA256(&record, offsetof(ds4_model_hash_record, checksum), record.checksum);
        char temp[100];
        snprintf(temp, sizeof(temp), ".%s.%08x.tmp", name, arc4random());
        int out = openat(dir, temp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (out >= 0) {
            int ready = write(out, &record, sizeof(record)) == sizeof(record) && fsync(out) == 0;
            if (close(out)) ready = 0;
            if (ready && renameat(dir, temp, dir, name) == 0) (void)fsync(dir);
            else (void)unlinkat(dir, temp, 0);
        }
        /* Cache publication is best effort; the full hash above remains valid. */
    }
    if (dir >= 0) close(dir);
    return rc;
#else
    (void)cache_dir;
    return ds4_model_fd_sha256(fd, file_size, digest);
#endif
}

#endif
