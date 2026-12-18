/* Idle serial-worker control. All calls are under server.mu, after job_complete.
 * Separate files, incarnation, commands and tickets from retained freeze. */
#ifndef DS4_TERMINAL_H
#define DS4_TERMINAL_H
#include "ds4_freeze.h"
#include "ds4_gpu.h"
#include <stdbool.h>

typedef struct {
    uint64_t incarnation, serial, ticket;
    bool supported, closed, retired;
} ds4_terminal_control;

static inline int ds4_terminal_parse(char *text, uint64_t *pid, uint64_t *engine,
                                     uint64_t *serial, uint64_t *ticket, char **action) {
    char *save;
    uint64_t *fields[] = {pid, engine, serial, ticket};
    char *p = strtok_r(text, " \t\r\n", &save);
    for (int i = 0; i < 4; i++) {
        if (!p || !ds4_freeze_number(p, fields[i])) return 0;
        p = strtok_r(NULL, " \t\r\n", &save);
    }
    *action = p;
    return p && (!strcmp(p, "close") || !strcmp(p, "status") ||
                 !strcmp(p, "release") || !strcmp(p, "retire")) &&
        !strtok_r(NULL, " \t\r\n", &save);
}

/* O_EXCL means publication uncertainty fails closed rather than replacing an
 * untrusted temporary file. No old ack is evidence for a new serial. */
static inline FILE *ds4_terminal_file(int dir, const char *tmp) {
    int fd = openat(dir, tmp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    FILE *f = fd < 0 ? NULL : fdopen(fd, "w");
    if (!f) abort();
    return f;
}

static inline void ds4_terminal_init(ds4_terminal_control *c, bool supported) {
    if (!ds4_freeze_dir()) return;
    int dir = ds4_freeze_open_dir();
    if (dir < 0) { c->closed = true; return; }
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    do { arc4random_buf(&c->incarnation, sizeof(c->incarnation)); } while (!c->incarnation);
    c->supported = supported;
#else
    (void)supported;
#endif
    FILE *f = ds4_terminal_file(dir, "terminal-engine.tmp");
    int n = fprintf(f, "{\"pid\":%d,\"engine\":\"%llu\",\"supported\":%d}\n",
                    getpid(), (unsigned long long)c->incarnation, c->supported);
    if (n < 0 || fclose(f) || renameat(dir, "terminal-engine.tmp", dir, "terminal-engine")) abort();
    close(dir);
}

/* True only for a fresh successful close. Admission stays closed until the
 * serial worker processes a later release. */
static inline bool ds4_terminal_poll(ds4_terminal_control *c, bool idle) {
    if (!ds4_freeze_dir()) return false;
    int dir = ds4_freeze_open_dir();
    if (dir < 0) { c->closed = true; return false; } /* unknown control ownership denies */
    char text[256], *action;
    uint64_t pid, engine, serial, ticket;
    if (!ds4_freeze_read(dir, "terminal", text, sizeof(text)) ||
        !ds4_terminal_parse(text, &pid, &engine, &serial, &ticket, &action) ||
        pid != (uint64_t)getpid() || engine != c->incarnation || serial <= c->serial) {
        close(dir);
        return false;
    }
    c->serial = serial; /* every validly bound command is one-shot, even denial */
    ds4_terminal_receipt r = {0};
    int ok = 0;
#if defined(__APPLE__) && !defined(DS4_NO_GPU)
    if (c->supported && !c->retired) {
        if (!strcmp(action, "close") && idle && !c->closed) {
            c->closed = true; /* admission revoked BEFORE native drain */
            c->ticket = ticket;
            ok = ds4_gpu_terminal_close(ticket, &r);
            /* A failed close holds admission too; never infer safe recovery. */
        } else if (ticket == c->ticket && c->closed) {
            if (!strcmp(action, "status")) ok = ds4_gpu_terminal_status(ticket, &r);
            else if (!strcmp(action, "release")) {
                ok = ds4_gpu_terminal_release(ticket);
                if (ok) c->closed = false;
            } else if (!strcmp(action, "retire")) {
                ok = ds4_gpu_terminal_status(ticket, &r);
                c->retired = true; /* no later release, even if status is unclean */
            }
        }
    }
#else
    (void)idle;
#endif
    FILE *f = ds4_terminal_file(dir, "terminal-ack.tmp");
    int n = fprintf(f, "{\"kind\":\"terminal\",\"pid\":%d,\"engine\":\"%llu\",\"serial\":\"%llu\",\"ticket\":\"%llu\",\"action\":\"%s\",\"ok\":%d,\"admission_closed\":%d,\"retired\":%d,\"closed\":%d,\"clean\":%d,\"failed\":%d,\"submitted\":%llu,\"completed\":%llu,\"outstanding\":%llu,\"keepalive_submitted\":%llu,\"keepalive_completed\":%llu,\"keepalive_parked\":%llu}\n",
        getpid(), (unsigned long long)c->incarnation, (unsigned long long)serial,
        (unsigned long long)ticket, action, ok, c->closed, c->retired,
        r.closed, r.clean, r.failed, (unsigned long long)r.submitted,
        (unsigned long long)r.completed, (unsigned long long)r.outstanding,
        (unsigned long long)r.keepalive_submitted, (unsigned long long)r.keepalive_completed,
        (unsigned long long)r.keepalive_parked);
    if (n < 0 || fclose(f) || renameat(dir, "terminal-ack.tmp", dir, "terminal-ack")) abort();
    close(dir);
    return ok && r.clean && !strcmp(action, "close");
}
#endif
