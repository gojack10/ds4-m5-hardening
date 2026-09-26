/* Real serial engine request, no HTTP listener or second resident service.
 * Parent owns the lease and answers the existing retained pause protocol. */
#include "../ds4.h"
#include "../ds4_terminal.h"
#include <assert.h>

static void pause_request(uint64_t ticket, const char *phase) {
    int dir = ds4_freeze_open_dir();
    assert(dir >= 0);
    FILE *f = ds4_terminal_file(dir, "request.tmp");
    fprintf(f, "%d %llu %s live-terminal-regression\n", getpid(),
            (unsigned long long)ticket, phase);
    assert(!fclose(f) && !renameat(dir, "request.tmp", dir, "request"));
    close(dir);
}

int main(int argc, char **argv) {
    assert(argc == 3);
    bool pauses = !strcmp(argv[2], "pause");
    ds4_engine_options options = {0};
    options.model_path = argv[1];
    options.backend = DS4_BACKEND_METAL;
    options.context_size = 2048;
    options.prefill_chunk = 32;
    options.n_threads = 8;
    options.power_percent = 100;
    ds4_engine *engine = NULL;
    ds4_session *session = NULL;
    assert(!ds4_engine_open(&engine, &options));
    assert(!ds4_session_create(&session, engine, options.context_size));
    ds4_session_set_freeze_request(session, "live-terminal-regression");
    ds4_tokens prompt = {0};
    ds4_encode_chat_prompt(engine, "Answer plainly.",
        "The access code is Cedar 418. Remember that the access code is Cedar 418. "
        "We are checking whether the code remains available after a short pause. "
        "Please repeat only the access code, without explanation.", DS4_THINK_NONE, &prompt);
    char err[512] = {0};
    if (pauses) pause_request(1, "prefill");
    assert(!ds4_session_sync(session, &prompt, err, sizeof(err)));
    printf("PREFILL_DONE tokens=%d\n", prompt.len);
    fflush(stdout);
    if (pauses) pause_request(2, "decode");
    for (int i = 0; i < 8; i++) {
        ds4_session_freeze_boundary(session, "decode");
        int token = ds4_session_argmax(session);
        printf("TOKEN %d\n", token);
        fflush(stdout);
        if (ds4_token_is_stop(engine, token)) break;
        assert(!ds4_session_eval(session, token, err, sizeof(err)));
    }
    ds4_session_set_freeze_request(session, NULL);
    ds4_session_free(session);
    ds4_tokens_free(&prompt);
    if (pauses) {
        ds4_terminal_receipt r;
        assert(ds4_gpu_terminal_close(1, &r)); /* terminal namespace != pause 1/2 */
        assert(!ds4_gpu_terminal_release(2));
        printf("REQUEST_TERMINAL %llu/%llu outstanding=%llu keepalive=%llu/%llu\n",
               (unsigned long long)r.submitted, (unsigned long long)r.completed,
               (unsigned long long)r.outstanding, (unsigned long long)r.keepalive_submitted,
               (unsigned long long)r.keepalive_completed);
        assert(ds4_gpu_terminal_release(1));
    }
    ds4_engine_close(engine);
    puts("PASS live serial request");
    return 0;
}
