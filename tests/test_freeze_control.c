/* cc -std=c99 -Wall -Wextra tests/test_freeze_control.c -o /tmp/test-freeze && /tmp/test-freeze */
#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#include "../ds4_terminal.h"
#include <assert.h>

static int parse(const char *input, int request) {
    char text[256], *phase, *id;
    uint64_t pid, ticket;
    snprintf(text, sizeof(text), "%s", input);
    return ds4_freeze_parse(text, &pid, &ticket, request ? &phase : NULL, request ? &id : NULL);
}
static int terminal_parse(const char *input) {
    char text[256], *action;
    uint64_t pid, engine, serial, ticket;
    snprintf(text, sizeof(text), "%s", input);
    return ds4_terminal_parse(text, &pid, &engine, &serial, &ticket, &action);
}
int main(void) {
    uint64_t p, n, t, serial; char *r;
    char good[] = "12 34 56 request", bad[] = "12 0 56 request";
    char extra[] = "12 34 56 request extra", status[] = "12 34 56 1";
    char overflow[] = "12 34 56 18446744073709551616";
    assert(ds4_retire_parse(good, &p, &n, &t, &r) && p == 12 && n == 34 && t == 56);
    assert(!ds4_retire_parse(bad, &p, &n, &t, &r));
    assert(!ds4_retire_parse(extra, &p, &n, &t, &r));
    assert(ds4_retire_status_parse(status, &p, &n, &t, &serial) && serial == 1);
    assert(!ds4_retire_status_parse(overflow, &p, &n, &t, &serial));
    assert(terminal_parse("123 456 1 1 close"));
    assert(terminal_parse("123 456 2 1 status"));
    assert(terminal_parse("123 456 3 1 release"));
    assert(terminal_parse("123 456 4 1 retire"));
    assert(!terminal_parse("123 456 4 1 resume"));
    assert(!terminal_parse("123 456 0 1 close"));
    assert(!terminal_parse("123 0 1 1 close"));
    assert(!terminal_parse("123 456 1 -1 close"));
    assert(!terminal_parse("123 456 1 1 close extra"));
    assert(!terminal_parse("123 456 1 18446744073709551616 close"));
    unsetenv("DS4_FREEZE_DIR");
    assert(!ds4_freeze_dir() && ds4_freeze_open_dir() == -1);
    setenv("DS4_FREEZE_DIR", "", 1);
    assert(!ds4_freeze_dir());
    assert(parse("123 1 prefill request-1\n", 1));
    assert(parse("123 18446744073709551615 decode request-1", 1));
    assert(parse("123 2\n", 0));
    assert(!parse("123 18446744073709551616", 0));
    assert(!parse("-123 2", 0));
    assert(!parse("123 -1", 0));
    assert(!parse("123 0", 0));
    assert(!parse("123 1 decode", 1));
    assert(!parse("123 1 prefill request-1 extra", 1));
    assert(!parse("123 1 wrong request-1", 1));
    assert(!parse("123 1 extra", 0));
    char path[] = "/tmp/ds4-freeze-test.XXXXXX";
    assert(mkdtemp(path));
    setenv("DS4_FREEZE_DIR", path, 1);
    int dir = ds4_freeze_open_dir();
    assert(dir >= 0);
    char buf[128];
    assert(!ds4_freeze_read(dir, "request", buf, sizeof(buf)));
    int fd = openat(dir, "request", O_WRONLY | O_CREAT | O_EXCL, 0600);
    const char record[] = "123 1 prefill r\n";
    assert(fd >= 0 && write(fd, record, sizeof(record)) == sizeof(record));
    close(fd);
    /* Embedded NUL (the literal terminator above) is refused. */
    assert(!ds4_freeze_read(dir, "request", buf, sizeof(buf)));
    assert(!ftruncate((fd = openat(dir, "request", O_WRONLY)), sizeof(record) - 1));
    close(fd);
    assert(ds4_freeze_read(dir, "request", buf, sizeof(buf)));
    assert(symlinkat("request", dir, "resume") == 0);
    assert(!ds4_freeze_read(dir, "resume", buf, sizeof(buf)));
    assert(chmod(path, 0755) == 0 && ds4_freeze_open_dir() == -1);
    unlinkat(dir, "resume", 0);
    unlinkat(dir, "request", 0);
    close(dir);
    rmdir(path);
    puts("freeze control: all checks passed");
}
