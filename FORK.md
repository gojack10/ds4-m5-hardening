This is a fork of antirez's ds4, 160 commits ahead of where we last merged (b3f5018). It's aimed at using very large local Mixture of Expert models on my 128 GB Apple M5 Max.

The extra work in the fork can be split into two parts.

One, some of the extra commits (prefix ff:) are the result of a bit-exact optimization of the Metal kernels for DeepSeek V4.1 Flash Q2. In the period December 14 - 22, 2026 I allowed multiple AI agents to modify various files — `metal/dense.metal`, `metal/moe.metal`, `metal/dsv41.metal`, `metal/dsv4_directional_positive.metal`, `ds4_metal.m`, and `ds4.c` — and tested them with a script called ds4-harness. If they produced the same results (bit-for-bit) on 196 rows (99 prefill and 97 decode) in two runs, and also took less time on the slower of two confirmation runs, weighted by the relative amount of prefill vs decode work, on some fixed size (2K - 4.6K tokens) test cases, then they were kept.

The ff: rNNN-bN submission N commits on the main branch are the results of three such exercises; the round numbers are reset for each.

For DeepSeek V4.1 Flash Q2 version 1017 (December 14-16, 2026) the baseline commit (7ad0f23) took 35.976 seconds per turn (about 114 tokens/sec for prefill and 24.9 tokens/sec for decode). The following table shows the improvements:

Commit | ff: ID | Lines added/removed | New time per turn | New prefill/decode tokens/sec | Improvement from baseline
---|---|---|---|---|---
d6e1119 | r001-b2, submission 8 | 1646/546 | 30.240 | | 15.9%
1163d46 | r002-b1, submission 1 | 392/70 | 27.983 | 162.7/31.07 | 22.2%
7eda9d0 | r005-b2, submission 1 | 690/29 | 27.798 | | 22.7%
f19d77b | r006-b4, submission 3 | 2090/167 | 26.987 | | 25.0%
449e023 | r007-b3, submission 8 | 2740/192 | 24.514 | | 31.9%
03834bb | r008-b1, submission 9 | 2250/239 | 23.630 | | 34.3%
1764b6e | r009-b4, submission 3 | 1128/18 | 22.959 | 277.6/35.23 | 36.2%
96d9627 | r014-b3, submission 3 | 229/19 | **21.938** (fans at 6000 rpm) | **292.1/36.84** | **39.0%**

For DeepSeek V4.1 Flash Q2 version 1214 (December 16, 2026, first run) the baseline (f1e461c) took 35.13 seconds/turn. When the results from the above were applied to version 1214 (commit 5089f12) they all still produced the same results, but took 22.037 seconds/turn (282.67/36.85 tok/s, a 37.3% improvement). Further improvements were made:

Commit | ff: ID | New time | New tokens/sec | Improvement
---|---|---|---|---
0c1bd11 | r001-b4, submission 7 | 21.626 | 304.13/37.20 | 38.4%
399af44 | r002-b1, submission 3 | 21.356 | 322.96/37.38 | 39.2%
7a83b84 | r003-b3, submission 2 | **21.144** | **346.34/37.41** | **39.8%**

For the second run on version 1214 (December 22, 2026) I had added support for images and for saving the KV state to disk (commits 922972a through 4931412), so the new baseline was already 21.571 seconds/turn. Three more rounds of optimization got it down another 1.490 seconds/turn.

Commit | ff: ID | New time | Time saved | New tokens/sec
---|---|---|---|---
4087b6b | r002-b4, submission 6 | 20.851 | 0.720 |
bf3036c | r003-b3, submission 6 | 20.254 | 0.597 |
2f89f82 | r004-b1, submission 1 | **20.081** | **0.173** | **428.66/38.54**

That's a 42.8% improvement over the original 35.13 seconds/turn for version 1214. Again, all 196 rows of results are exactly the same, and commit 4201dd8 after this round fixes a bug I noticed while running the server live.

Note that "seconds per turn" is based on a mix of 2K - 4.6K context sizes, and the mix was chosen based on actual use, so it's not really comparable to running on 100K+ context conversations. But if you did run the reference tests, you'd get exactly the same results, all 196 rows of them, with the optimal kernels. The 35.13 seconds/turn for 1214 is based on just one run, and the 21.938 seconds/turn for 1017 had the fans set to 6000 rpm, so it's not directly comparable to other runs.

The other commits on the main branch are for actually making this work on the M5 Max. For example, to use DeepSeek V4.1 Flash on the 128 GB unified memory I needed to not rely on macOS' file cache to read the expert networks from disk (e216b71, ca55d2a). I also needed more decode cache, so I could "borrow" headroom from the prefill reserve (4ad655f, 78d915a, cda1758, 80d3e53, 922972a), and queue expert kernels before knowing which experts were picked, exiting early on cache misses (813027c, bab0a70). And, of course, I had to make sure that when the program stopped it got through all the experts being warmed up (4201dd8). And so on.

I can also keep KV state around (8293a0c through f0f3f20, edba423 through 4931412) - for example, when a chat session is ended or every 8 turns - and restore it.

Another set of commits (9985f0e, 150b07f, 5089f12) adds some "directional" steering that can make the model more likely to say yes to things. At strength zero it matches no steering, and at alpha 1 it changes logits; I haven't measured by what percentage it reduces refusals.

There's also some other code to, for example, penalize certain phrases if they're repeated (ad14928), to allow you to go back and try again in the middle of a session (9cc7f69 through 4c6e0bf), to use the vision part of DeepSeek 1214 (922972a), etc. And lots of code in speed-bench/ to collect all kinds of statistics (7ad0f23, dcce00e, f902353, 7062bde).

Some of the commits (dc68eac through f9abbe3) predate my switch from GLM 5.3 Flash Q2 to DeepSeek, but are still on the main branch. They include, among other things, ways of making KV state survive (be08286, 33f873c, 7ff236f, 227ce5d, cd5efc5, 9709383, 55818cc), ways to continue GLM 5.3's tool calling (5d36059, 7b07fe4, 263b634, 0d5b7e5, d84cb6c), and optimization of GLM 5.3 for Metal (PRs #964 and #959).

You can try this out for yourself by doing

```sh
make -j18 all
DS4_TEST_MODEL=/path/to/some/gguf/file make test
./ds4_test --server --abort-kv-contract
```
