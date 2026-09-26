/* Real serial Qwen MTP request. Parent owns the GPU lease and file controls.
 * Same options and speculative API as ds4-server --mtp, no HTTP/SSE attribution. */
#include "../ds4.h"
#include "../ds4_terminal.h"
#include <assert.h>

static void pause_request(uint64_t ticket) {
    int dir = ds4_freeze_open_dir(); assert(dir >= 0);
    FILE *f = ds4_terminal_file(dir, "request.tmp");
    fprintf(f, "%d %llu decode mtp-request\n", getpid(), (unsigned long long)ticket);
    assert(!fclose(f) && !renameat(dir, "request.tmp", dir, "request")); close(dir);
}

static void generate(ds4_engine *e, ds4_session *s, const char *mode) {
    ds4_tokens prompt = {0};
    ds4_encode_chat_prompt(e, "Answer plainly.",
        "Write a Python function that merges two sorted integer lists without sorting again. "
        "Include a docstring, two examples, and explain the loop invariant and complexity.",
        DS4_THINK_NONE, &prompt);
    char err[512] = {0};
    assert(!ds4_session_sync(s, &prompt, err, sizeof(err)));
    printf("PREFILL_DONE tokens=%d mtp=%d\n", prompt.len, ds4_engine_mtp_draft_tokens(e));
    assert(ds4_engine_mtp_draft_tokens(e) == 2);
    int count = 0, cycles = 0; bool rewound = false;
    bool held = !strcmp(mode, "hold"), retiring = !strcmp(mode, "clean") || !strcmp(mode, "denied") || !strcmp(mode, "unknown");
    while (count < 160) {
        if ((held && (cycles == 4 || cycles == 12)) || (retiring && cycles == 12)) {
            pause_request(cycles == 4 ? 1 : 2);
            if (ds4_session_freeze_boundary(s, "decode")) {
                assert(retiring && ds4_session_freeze_retiring(s));
                ds4_tokens_free(&prompt); return;
            }
        }
        int token = ds4_session_argmax(s);
        if (ds4_token_is_stop(e, token)) break;
        int tokens[3], start = ds4_session_pos(s);
        int n = ds4_session_eval_speculative_argmax(s, token, 160 - count, ds4_token_eos(e), tokens, 3, err, sizeof(err));
        assert(n > 0 && n <= 3);
        /* Exercise real snapshot restore + mtp_pos rollback, identically in
         * baseline and held runs. No force-accept/reject or different policy. */
        if (!rewound && cycles >= 16 && n >= 2) {
            ds4_session_rewind(s, start + n - 1); n--; rewound = true;
            puts("REWOUND_ONE");
            if (held) {
                pause_request(3);
                assert(!ds4_session_freeze_boundary(s, "decode"));
            }
        }
        bool stop = false;
        for (int i = 0; i < n; i++) {
            printf("TOKEN %d\n", tokens[i]); count++;
            if (ds4_token_is_stop(e, tokens[i])) stop = true;
        }
        fflush(stdout); cycles++;
        if (stop) break;
    }
    assert(!retiring && rewound && cycles > 16);
    ds4_tokens_free(&prompt);
}

int main(int argc, char **argv) {
    assert(argc == 4 && !strcmp(argv[2], "--mtp"));
    ds4_engine_options o = {0};
    o.model_path = argv[1]; o.backend = DS4_BACKEND_METAL; o.glm_mtp = true;
    o.context_size = 500000; o.prefill_chunk = 4096; o.n_threads = 8; o.power_percent = 100;
    ds4_engine *e = NULL; ds4_session *s = NULL;
    assert(!ds4_engine_open(&e, &o)); assert(!ds4_session_create(&s, e, o.context_size));
    ds4_session_set_freeze_request(s, "mtp-request");
    generate(e, s, argv[3]);
    puts("STACK_RETURNED"); fflush(stdout);
    ds4_session_set_freeze_request(s, NULL);
    if (ds4_session_freeze_retiring(s)) {
        assert(!ds4_gpu_terminal_release(2)); assert(!ds4_gpu_freeze_retire(2));
        if (!strcmp(argv[3], "denied")) assert(!ds4_gpu_synchronize());
        if (!strcmp(argv[3], "unknown")) assert(ds4_gpu_begin_commands());
        ds4_session_retirement_complete(s);
        ds4_terminal_receipt r;
        assert(ds4_gpu_freeze_retired_status(2, &r) == !strcmp(argv[3], "clean"));
        assert(!ds4_gpu_freeze_retired_status(999, &r));
        for (;;) {
            ds4_session_retirement_complete(s);
            fd_set fds; FD_ZERO(&fds); FD_SET(0, &fds);
            struct timeval wait = {.tv_usec = 10000};
            if (select(1, &fds, NULL, NULL, &wait) > 0) {
                char c; assert(read(0, &c, 1) == 0); break;
            }
        }
    } else if (ds4_freeze_dir()) {
        ds4_terminal_receipt r;
        assert(ds4_gpu_terminal_close(1, &r));
        printf("MTP_TERMINAL %llu/%llu/%llu\n", (unsigned long long)r.submitted,
                (unsigned long long)r.completed, (unsigned long long)r.outstanding);
        /* Leave terminal hold closed; empty teardown must not submit. */
    }
    ds4_session_free(s); ds4_engine_close(e);
    puts("PASS real MTP request");
}
