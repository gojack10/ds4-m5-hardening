/* Model-free hardware check of the exact native implementation and keepalive.
 * Run only under the shared GPU lease with other engines safely idle/stopped. */
#include "../ds4_metal.m"
#include "../ds4_terminal.h"
#include <assert.h>

static void command(ds4_terminal_control *c, uint64_t serial, uint64_t ticket,
                    const char *action, bool idle, int expected) {
    int dir = ds4_freeze_open_dir();
    assert(dir >= 0);
    FILE *f = ds4_terminal_file(dir, "input.tmp");
    fprintf(f, "%d %llu %llu %llu %s\n", getpid(), (unsigned long long)c->incarnation,
            (unsigned long long)serial, (unsigned long long)ticket, action);
    assert(!fclose(f) && !renameat(dir, "input.tmp", dir, "terminal"));
    ds4_terminal_poll(c, idle);
    char text[2048], expected_ok[32];
    assert(ds4_freeze_read(dir, "terminal-ack", text, sizeof(text)));
    snprintf(expected_ok, sizeof(expected_ok), "\"ok\":%d", expected);
    assert(strstr(text, expected_ok));
    printf("CONTROL %s", text);
    close(dir);
}

static void ignored(ds4_terminal_control *c, uint64_t pid, uint64_t engine, uint64_t serial) {
    int dir = ds4_freeze_open_dir();
    char before[2048], after[2048];
    assert(ds4_freeze_read(dir, "terminal-ack", before, sizeof(before)));
    FILE *f = ds4_terminal_file(dir, "input.tmp");
    fprintf(f, "%llu %llu %llu 1 release\n", (unsigned long long)pid,
            (unsigned long long)engine, (unsigned long long)serial);
    assert(!fclose(f) && !renameat(dir, "input.tmp", dir, "terminal"));
    ds4_terminal_poll(c, true);
    assert(ds4_freeze_read(dir, "terminal-ack", after, sizeof(after)));
    assert(!strcmp(before, after) && c->closed);
    close(dir);
    puts("PASS ignored stale serial/wrong identity, ack unchanged");
}

int main(int argc, char **argv) {
    assert(argc == 2);
    ds4_terminal_receipt r;
    assert(!ds4_gpu_terminal_status(1, &r) && !r.clean);
    if (!strcmp(argv[1], "off")) {
        unsetenv("DS4_FREEZE_DIR");
        assert(!ds4_gpu_terminal_close(1, &r));
        puts("PASS off/unknown");
        return 0;
    }
    int control_dir = ds4_freeze_open_dir();
    assert(control_dir >= 0);
    close(control_dir);
    setenv("DS4_METAL_QUEUE_KEEPALIVE_MS", "50", 1);
    assert(!getenv("DS4_METAL_DISABLE_QUEUE_KEEPALIVE"));
    assert(ds4_gpu_init());
    ds4_gpu_queue_keepalive_start(); /* real production thread/kernel, no mock */
    usleep(160000);
    if (!strcmp(argv[1], "pause")) {
        uint64_t before = ds4_gpu_freeze(1);
        usleep(160000);
        pthread_mutex_lock(&g_freeze_mu);
        assert(g_freeze_paused && g_freeze_blocked > 0);
        assert(!g_terminal_closed && !g_terminal_failed);
        pthread_mutex_unlock(&g_freeze_mu);
        assert(!ds4_gpu_terminal_close(1, &r)); /* cannot relabel a pause */
        assert(ds4_gpu_freeze(0) == before);
        assert(ds4_gpu_synchronize());
        ds4_gpu_cleanup();
        puts("PASS pause/drain/block/resume");
        return 0;
    }
    /* Unwaited tail outside g_pending_cbs: terminal must account for it. */
    id<MTLBuffer> tail = [g_device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    memset(tail.contents, 0, 4096);
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
    [enc fillBuffer:tail range:NSMakeRange(0, 4096) value:42];
    [enc endEncoding];
    assert(ds4_freeze_commit(cb));
    ds4_terminal_control c = {0};
    ds4_terminal_init(&c, true);
    command(&c, 1, 1, "close", false, 0); /* queued/active bookkeeping denies */
    assert(!c.closed);
    if (!strcmp(argv[1], "unknown")) {
        assert(ds4_gpu_begin_commands()); /* an unsubmitted batch is not a receipt */
        command(&c, 2, 1, "close", true, 0);
        assert(!ds4_gpu_terminal_status(1, &r) && r.closed && r.failed && !r.clean);
        assert(!ds4_gpu_terminal_release(1));
        ds4_gpu_cleanup(); /* empty batch is not falsely submitted on teardown */
        puts("PASS unknown unsubmitted batch denies");
        return 0;
    }
    command(&c, 2, 1, "close", true, 1);
    assert(ds4_gpu_terminal_status(1, &r));
    assert(r.submitted == r.completed && !r.outstanding && r.keepalive_submitted > 0);
    assert(r.keepalive_submitted == r.keepalive_completed);
    assert(cb.status == MTLCommandBufferStatusCompleted && !cb.error);
    assert(((unsigned char *)tail.contents)[4095] == 42);
    usleep(160000);
    assert(ds4_gpu_terminal_status(1, &r) && r.keepalive_parked > 0);
    printf("RECEIPT submitted=%llu completed=%llu outstanding=%llu keepalive=%llu/%llu parked=%llu\n",
           r.submitted, r.completed, r.outstanding, r.keepalive_submitted,
           r.keepalive_completed, r.keepalive_parked);
    command(&c, 3, 1, "status", true, 1);
    ignored(&c, getpid(), c.incarnation, 2); /* replay release cannot reopen */
    ignored(&c, getpid() + 1, c.incarnation, 100);
    ignored(&c, getpid(), c.incarnation ^ 1, 100);
    command(&c, 4, 999, "release", true, 0);
    assert(c.closed && ds4_gpu_terminal_status(1, &r));
    if (!strcmp(argv[1], "denied")) {
        assert(!ds4_gpu_synchronize()); /* loud failure, never wait on uncommitted cb */
        assert(!ds4_gpu_terminal_status(1, &r) && r.failed && !r.clean && r.closed);
        command(&c, 5, 1, "status", true, 0);
        command(&c, 6, 1, "release", true, 0);
        assert(!ds4_gpu_terminal_close(2, &r));
    } else if (!strcmp(argv[1], "clean")) {
        command(&c, 5, 1, "release", true, 1);
        assert(!ds4_gpu_terminal_status(1, &r));
        command(&c, 6, 1, "release", true, 0);
        assert(!ds4_gpu_terminal_close(1, &r)); /* stale native receipt/ticket */
        assert(ds4_gpu_synchronize());
        command(&c, 7, 2, "close", true, 1);
        assert(!ds4_gpu_terminal_status(1, &r));
        command(&c, 8, 2, "retire", true, 1);
        command(&c, 9, 2, "release", true, 0);
        assert(c.retired && c.closed);
    } else assert(!"unknown mode");
    ds4_gpu_cleanup(); /* normal teardown while still closed; no reopen */
    assert(!ds4_gpu_terminal_status(c.ticket, &r)); /* execution identity ended */
    puts("PASS terminal/teardown");
    return 0;
}
