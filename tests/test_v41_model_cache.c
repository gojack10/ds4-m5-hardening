/* Model-free: all files live beneath this worktree, never in the real cache. */
#include <assert.h>
#include <stdio.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <errno.h>
#include <time.h>
static unsigned reads, publications;
static int fail_publish, mutate;
static ssize_t counted_pread(int fd, void *buf, size_t n, off_t off) {
    reads++;
    ssize_t result = pread(fd, buf, n, off);
    if (mutate) { mutate = 0; assert(ftruncate(fd, 1) == 0); }
    return result;
}
static int checked_renameat(int from, const char *temp, int to, const char *name);
#define pread counted_pread
#define renameat checked_renameat
#include "../ds4_model_hash.h"
#undef pread
#undef renameat
#include "../ds4_v41_intervention.h"

static int checked_renameat(int from, const char *temp, int to, const char *name) {
    int fd = openat(from, temp, O_RDONLY); assert(fd >= 0);
    ds4_model_hash_record r; unsigned char checksum[32]; struct stat s;
    assert(!fstat(fd, &s) && s.st_size == sizeof(r));
    assert(read(fd, &r, sizeof(r)) == sizeof(r)); close(fd);
    CC_SHA256(&r, offsetof(ds4_model_hash_record, checksum), checksum);
    assert(!memcmp(checksum, r.checksum, 32));
    publications++;
    if (fail_publish) { errno = EIO; return -1; }
    return renameat(from, temp, to, name);
}
static void le32(unsigned char *p, uint32_t v) {
    for (int j=0;j<4;j++) p[j]=(unsigned char)(v>>(8*j));
}
static void adapter_check(const unsigned char *digest) {
    size_t size = DS41_DIRECTION_HEADER + 4 * DS41_DIRECTION_VALUES;
    unsigned char *b = calloc(size, 1); ds41_direction *d = malloc(sizeof(*d)); assert(b && d);
    memcpy(b, "DS41DIR\0", 8);
    le32(b+8,1); le32(b+12,40); le32(b+16,5120); le32(b+20,1);
    le32(b+24,DS41_SITE_WRITER); le32(b+32,1); memcpy(b+40,digest,32); le32(b+72,0x3f800000);
    FILE *f = tmpfile(); assert(f && fwrite(b,1,size,f)==size); rewind(f);
    const char *error = NULL;
    assert(ds41_direction_read(f,digest,d,&error));
    unsigned char wrong[32]; memcpy(wrong,digest,32); wrong[0]^=1; rewind(f);
    assert(!ds41_direction_read(f,wrong,d,&error));
    fclose(f); free(b); free(d);
}
int main(void) {
    char root[]="./.v41-cache-test-XXXXXX"; assert(mkdtemp(root));
    char cache[256], model[256], record_path[512];
    snprintf(cache,sizeof(cache),"%s/cache",root);
    snprintf(model,sizeof(model),"%s/model",root);
    int fd=open(model,O_CREAT|O_EXCL|O_RDWR,0600); assert(fd>=0);
    assert(write(fd,"abc",3)==3);
    unsigned char digest[32], abc[32]; CC_SHA256("abc",3,abc);
    int hit; unsigned before;
#define VERIFY(size, expected_hit) do { \
    before=reads; hit=-1; \
    assert(!ds4_model_fd_sha256_cached(fd,size,digest,cache,&hit)); \
    assert(hit==(expected_hit)); assert((reads==before)==!!(expected_hit)); \
} while (0)
    VERIFY(3,0); assert(!memcmp(digest,abc,32) && publications==1);
    struct stat s; assert(!fstat(fd,&s));
    snprintf(record_path,sizeof(record_path),"%s/%016" PRIx64 "-%016" PRIx64 ".sha256",cache,(uint64_t)s.st_dev,(uint64_t)s.st_ino);
    int old=open(record_path,O_RDONLY); assert(old>=0);
    VERIFY(3,1); assert(!memcmp(digest,abc,32)); adapter_check(digest);
    puts("first full hash + atomic publication; hit reads zero model bytes; adapter mismatch rejects: OK");

    assert(pwrite(fd,"d",1,3)==1); VERIFY(4,0); VERIFY(4,1);
    struct timespec times[2]={{.tv_nsec=UTIME_OMIT},{.tv_sec=123456789,.tv_nsec=17}};
    assert(!futimens(fd,times)); VERIFY(4,0);
    assert(!fstat(fd,&s)); struct timespec mtime=s.st_mtimespec;
    struct timespec pause={0,1000000}; nanosleep(&pause,NULL);
    assert(!fchmod(fd,0400)); assert(!fstat(fd,&s));
    assert(!memcmp(&mtime,&s.st_mtimespec,sizeof(mtime))); VERIFY(4,0);
    /* Same-size content rewrite with restored mtime must miss via ctime. */
    assert(pwrite(fd,"z",1,0)==1); times[1]=mtime; assert(!futimens(fd,times)); VERIFY(4,0);
    puts("size, mtime, ctime-only and same-size content changes rehash: OK");

    /* Inode replacement at the same pathname cannot reuse the old digest. */
    char replacement[256]; snprintf(replacement,sizeof(replacement),"%s/replacement",root);
    int other=open(replacement,O_CREAT|O_EXCL|O_RDWR,0600); assert(other>=0);
    assert(write(other,"xyz!",4)==4 && !rename(replacement,model));
    close(fd); fd=other; VERIFY(4,0); VERIFY(4,1);
    assert(!fstat(fd,&s));
    char previous[512]; strcpy(previous,record_path);
    snprintf(record_path,sizeof(record_path),"%s/%016" PRIx64 "-%016" PRIx64 ".sha256",cache,(uint64_t)s.st_dev,(uint64_t)s.st_ino);
    puts("same-path same-size inode replacement rehashes: OK");

    int r=open(record_path,O_RDWR); assert(r>=0);
    ds4_model_hash_record saved; assert(read(r,&saved,sizeof(saved))==sizeof(saved));
    unsigned char bad=saved.digest[0]^1;
    assert(pwrite(r,&bad,1,offsetof(ds4_model_hash_record,digest))==1); close(r);
    VERIFY(4,0); /* checksum catches otherwise well-formed corruption */
    assert(!truncate(record_path,7)); VERIFY(4,0);
    r=open(record_path,O_WRONLY|O_APPEND); assert(r>=0 && write(r,"x",1)==1); close(r); VERIFY(4,0);
    /* Valid checksum does not excuse mismatched identity or time fields. */
    for (unsigned i=0;i<8;i++) {
        ds4_model_hash_record changed=saved; ((uint64_t *)&changed)[i]^=1;
        CC_SHA256(&changed,offsetof(ds4_model_hash_record,checksum),changed.checksum);
        r=open(record_path,O_WRONLY|O_TRUNC); assert(r>=0);
        assert(write(r,&changed,sizeof(changed))==sizeof(changed)); close(r); VERIFY(4,0);
    }
    puts("partial, corrupt, oversized, wrong version/identity/time records ignored: OK");

    /* Failed publication leaves the existing complete record intact. */
    r=open(record_path,O_RDONLY); assert(r>=0); struct stat old_stat; assert(!fstat(r,&old_stat));
    assert(pwrite(fd,"Q",1,0)==1); fail_publish=1; VERIFY(4,0);
    assert(!stat(record_path,&s) && s.st_ino==old_stat.st_ino); close(r);
    fail_publish=0; VERIFY(4,0); VERIFY(4,1);
    /* Atomic replace does not truncate already-open old cache records. */
    assert(!fstat(old,&s) && s.st_size==sizeof(saved)); close(old);
    assert(!chmod(cache,0777)); VERIFY(4,0); assert(!chmod(cache,0700));
    assert(!unlink(record_path) && !symlink(model,record_path)); VERIFY(4,0);
    puts("failed publication preserves old record; unsafe directory/symlink cannot supply a hit: OK");
    assert(!unlink(record_path)); mutate=1;
    assert(ds4_model_fd_sha256_cached(fd,4,digest,cache,&hit)!=0);
    unsigned char zero[32]={0}; assert(!memcmp(digest,zero,32));
    assert(access(record_path,F_OK)!=0);
    assert(ds4_model_fd_sha256_cached(fd,4,digest,cache,&hit)!=0);
    assert(ds4_model_fd_sha256_cached(-1,4,digest,cache,&hit)!=0);
    assert(ds4_model_fd_sha256_cached(fd,1,NULL,cache,&hit)!=0);
    close(fd); assert(!unlink(model) && !unlink(previous) && !rmdir(cache) && !rmdir(root));
    puts("mutation during hashing fails closed with no record; invalid inputs reject: OK");
}
