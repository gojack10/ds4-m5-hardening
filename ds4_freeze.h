/* Private local control protocol. No GPU work or model policy lives here. */
#ifndef DS4_FREEZE_H
#define DS4_FREEZE_H
#include <ctype.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static inline const char *ds4_freeze_dir(void) {
    const char *dir = getenv("DS4_FREEZE_DIR");
    return dir && *dir ? dir : NULL;
}

/* Require a private, owner-controlled directory and regular control files.
 * O_NOFOLLOW also rejects symlink replacement of the final path component. */
static inline int ds4_freeze_open_dir(void) {
    const char *dir = ds4_freeze_dir();
    if (!dir) return -1;
    int fd = open(dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
    struct stat st;
    if (fd >= 0 && (fstat(fd, &st) || st.st_uid != geteuid() ||
                   (st.st_mode & 077) != 0)) {
        close(fd);
        fd = -1;
    }
    return fd;
}

/* Tokens are deliberately restricted: no signed/overflowed tickets, trailing
 * fields, whitespace in request IDs, or partial file publications. */
static inline int ds4_freeze_read(int dir, const char *name, char *buf, size_t size) {
    int fd = openat(dir, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return 0;
    struct stat st;
    int ok = !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == geteuid() &&
             !(st.st_mode & 022) && st.st_size > 0 && (uint64_t)st.st_size < size;
    ssize_t n = ok ? read(fd, buf, size - 1) : -1;
    close(fd);
    if (n <= 0 || n != st.st_size) return 0;
    buf[n] = 0;
    return strlen(buf) == (size_t)n;
}

static inline int ds4_freeze_number(const char *text, uint64_t *value) {
    uint64_t n = 0;
    if (!*text) return 0;
    for (; *text; text++) {
        if (*text < '0' || *text > '9' || n > (UINT64_MAX - (*text - '0')) / 10) return 0;
        n = n * 10 + (*text - '0');
    }
    *value = n;
    return n != 0;
}

static inline int ds4_freeze_parse(char *text, uint64_t *pid, uint64_t *ticket,
                                    char **phase, char **request) {
    char *save, *p = strtok_r(text, " \t\r\n", &save);
    char *t = strtok_r(NULL, " \t\r\n", &save);
    if (!p || !t || !ds4_freeze_number(p, pid) || !ds4_freeze_number(t, ticket)) return 0;
    if (phase && request) {
        *phase = strtok_r(NULL, " \t\r\n", &save);
        *request = strtok_r(NULL, " \t\r\n", &save);
        if (!*phase || !*request || (strcmp(*phase, "prefill") && strcmp(*phase, "decode"))) return 0;
    }
    return strtok_r(NULL, " \t\r\n", &save) == NULL;
}

/* Held cancellation is request-incarnation-bound, not the idle terminal syntax. */
static inline int ds4_retire_parse(char *text, uint64_t *pid, uint64_t *nonce,
                                   uint64_t *ticket, char **request) {
    char *save, *p = strtok_r(text, " \t\r\n", &save);
    uint64_t *fields[] = {pid, nonce, ticket};
    for (int i = 0; i < 3; i++) {
        if (!p || !ds4_freeze_number(p, fields[i])) return 0;
        p = strtok_r(NULL, " \t\r\n", &save);
    }
    *request = p;
    return p && !strtok_r(NULL, " \t\r\n", &save);
}
static inline int ds4_retire_status_parse(char *text, uint64_t *pid, uint64_t *nonce,
                                          uint64_t *ticket, uint64_t *serial) {
    char *s;
    return ds4_retire_parse(text, pid, nonce, ticket, &s) && ds4_freeze_number(s, serial);
}
#endif
