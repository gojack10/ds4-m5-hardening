/* Real serial Qwen cancellation. No server, browser, signals or model policy. */
#include "../ds4.h"
#include "../ds4_terminal.h"
#include <assert.h>

static void request_pause(const char *phase) {
    int dir = ds4_freeze_open_dir();
    assert(dir >= 0);
    FILE *f = ds4_terminal_file(dir, "request.tmp");
    fprintf(f, "%d 1 %s cancelled-request\n", getpid(), phase);
    assert(!fclose(f) && !renameat(dir, "request.tmp", dir, "request"));
    close(dir);
}
static void generate(ds4_engine *e, ds4_session *s, const char *phase) {
    ds4_tokens prompt = {0};
    ds4_encode_chat_prompt(e, "Answer plainly.",
        "The access code is Cedar 418. Remember that the access code is Cedar 418. "
        "We are checking whether the code remains available after a short pause. "
        "Please repeat only the access code, without explanation.", DS4_THINK_NONE, &prompt);
    char err[512] = {0};
    if (!strcmp(phase, "prefill")) request_pause(phase);
    int rc = ds4_session_sync(s, &prompt, err, sizeof(err));
    if (!strcmp(phase, "decode")) {
        assert(!rc);
        int token = ds4_session_argmax(s);
        assert(!ds4_session_eval(s, token, err, sizeof(err)));
        printf("GENERATED %d\n", token); fflush(stdout);
        request_pause(phase);
        assert(ds4_session_freeze_boundary(s, phase));
    } else assert(rc == DS4_SESSION_SYNC_INTERRUPTED);
    assert(ds4_session_freeze_retiring(s));
    ds4_tokens_free(&prompt);
    /* This scope actually returns before any retirement receipt. */
}
int main(int argc, char **argv) {
    assert(argc == 4 && ds4_freeze_dir());
    ds4_engine_options o = {0};
    o.model_path = argv[1]; o.backend = DS4_BACKEND_METAL;
    o.context_size = 2048; o.prefill_chunk = 32; o.n_threads = 8; o.power_percent = 100;
    ds4_engine *e = NULL; ds4_session *s = NULL;
    assert(!ds4_engine_open(&e, &o));
    assert(!ds4_session_create(&s, e, o.context_size));
    ds4_session_set_freeze_request(s, "cancelled-request");
    generate(e, s, argv[2]);
    puts("STACK_RETURNED"); fflush(stdout);
    ds4_session_set_freeze_request(s, NULL);
    assert(!ds4_gpu_terminal_release(1));
    assert(!ds4_gpu_terminal_release(999));
    assert(!ds4_gpu_freeze_retire(1)); /* consumed native transition */
    if (!strcmp(argv[3], "denied")) assert(!ds4_gpu_synchronize());
    if (!strcmp(argv[3], "unknown")) assert(ds4_gpu_begin_commands());
    ds4_session_retirement_complete(s);
    ds4_terminal_receipt r;
    assert(ds4_gpu_freeze_retired_status(1, &r) == !strcmp(argv[3], "clean"));
    assert(!ds4_gpu_freeze_retired_status(999, &r));
    /* Controller checks held receipt + fresh status, then sends EOF. */
    for (;;) {
        ds4_session_retirement_complete(s);
        fd_set fds; FD_ZERO(&fds); FD_SET(STDIN_FILENO, &fds);
        struct timeval wait = {.tv_usec = 10000};
        if (select(1, &fds, NULL, NULL, &wait) > 0) {
            char c; assert(read(STDIN_FILENO, &c, 1) == 0); break;
        }
    }
    ds4_session_free(s);
    ds4_engine_close(e);
    puts("PASS cancelled-held unwind");
}
