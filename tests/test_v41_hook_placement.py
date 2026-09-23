"""Model-free check of the actual attention-tail expression with instrumented ops.
GPU arithmetic is separately covered by test-v41-writer-metal and --attn-fuse.
This does not claim full-model parity or runtime path coverage.
"""
from pathlib import Path
import subprocess
import tempfile

source = Path("ds4.c").read_text()
attention = source.split("static bool ds41_attention(ds41_gpu_graph", 1)[1]
tail = attention.split("if (projected) return true;", 1)[1].split("\n}", 1)[0]
harness = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#define DS41_SITE_WRITER 1
#define DS4_TP_GATE_ATTN 0
#define DS4_N_EMBD 2
typedef struct { int site; } intervention;
typedef struct { float *block; unsigned pos; intervention *intervention; } ds41_gpu_graph;
static float input[2] = {0.017f, 0.13f}, captured[2], alpha;
static int captures, projections, round_calls, output_round;
static float bf16(float x) {
    uint32_t u; memcpy(&u,&x,4); u=(u+0x7fff+((u>>16)&1))&0xffff0000u; memcpy(&x,&u,4); return x;
}
static bool ds41_bf16(float *x, unsigned width) {
    round_calls++; for(unsigned i=0;i<width;i++) x[i]=bf16(x[i]); return true;
}
static bool ds41_attention_output(ds41_gpu_graph *g, void *m, void *l, bool round) {
    (void)m;(void)l; output_round=round; memcpy(g->block,input,sizeof(input));
    if(round) for(unsigned i=0;i<2;i++) g->block[i]=bf16(g->block[i]);
    return true;
}
static bool ds41_sum_partial(ds41_gpu_graph *g,float *x,unsigned layer,int gate) {
    (void)g;(void)x;(void)layer;(void)gate; return true;
}
static bool ds41_writer_hook(ds41_gpu_graph *g,float *x,unsigned layer,unsigned pos,unsigned rows) {
    (void)layer;(void)pos;(void)rows;
    if (!g->intervention || g->intervention->site!=DS41_SITE_WRITER) return true;
    captures++; memcpy(captured,x,sizeof(captured));
    if(alpha) { projections++; float dot=x[0]*0.6f+x[1]*0.8f; x[0]-=alpha*dot*0.6f; x[1]-=alpha*dot*0.8f; }
    return true;
}
static bool attention_tail(ds41_gpu_graph *g,void *m,void *l,unsigned il,bool fused) {
TAIL
}
int main(void) {
    float block[2]; intervention v={DS41_SITE_WRITER}; ds41_gpu_graph g={block,17,&v};
    for(int fused=0;fused<2;fused++) for(int configured=0;configured<2;configured++) for(int a=0;a<2;a++) {
        g.intervention=configured?&v:NULL; alpha=(float)a;
        captures=projections=round_calls=0; assert(attention_tail(&g,NULL,NULL,10,fused));
        assert(captures==configured && projections==(configured&&a));
        if(configured) assert(!memcmp(captured,input,sizeof(input))); /* pre-BF16 capture */
        float expected[2]; memcpy(expected,input,sizeof(input));
        if(configured && a) { float dot=input[0]*0.6f+input[1]*0.8f; expected[0]-=dot*0.6f; expected[1]-=dot*0.8f; }
        for(int i=0;i<2;i++) assert(block[i]==bf16(expected[i])); /* post-edit release boundary */
        assert(output_round==(fused&&!configured));
        assert(round_calls==!output_round); /* stock fusion retained, one final rounding */
    }
    puts("actual writer tail: pre-BF16 capture, post-edit BF16, zero parity, stock fusion: OK");
}
'''.replace("TAIL", tail)
with tempfile.TemporaryDirectory(prefix=".v41-hook-test-", dir=".") as directory:
    c = Path(directory) / "fixture.c"
    binary = Path(directory).resolve() / "fixture"
    c.write_text(harness)
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", str(c), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
