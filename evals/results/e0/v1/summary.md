# E0 retrieval ablation: `v1`

- **Relevance: `in-force`.** A chunk is relevant iff its squashed text (lower case, letters and digits only) contains the item's support quote; if no chunk of that chunker does, a chunk of the item's sources holding a contiguous piece ≥ 60% of the quote (and ≥ 20 characters) is relevant (spanning rule). Relevance mode in-force (default): for T1 and other current-rule items the chunk's document must be one of the item's own sources or be in force on the item's as-of date (meta.as_of_date, else 2026-11-21), because a copy of the answer in a superseded regulation is not a correct source for a question about today's rules, while a copy in another current document is; T4 items, whose quotes are version-specific, accept a copy in any document.
- Golden files: `evals/golden/v1/questions.jsonl` (sha256 `7bbe72cda3e7ec1e1987b05b0e5d9ae71d8d756b3ad530d7b1457e8d770ecbed`)
- Created 2026-11-29T12:04:50+00:00; wall time 0.8 s; peak RSS 370.3 MiB, peak VRAM None MiB
- Retrieval: 0 searches run, 850 from cache; 0 rerankings run, 850 from cache. Latencies are as measured when each result was first computed.
- Index fingerprints: structural: 1308 points, chunks sha256 `1d3fc7b84887…`; fixed: 1273 points, chunks sha256 `5c11a3430f14…`
- BM25 does not depend on the embedder: computed once per chunker. Candidate pool 30; MRR over the top 10.

## Relevance

Rule and mode: see the header.

| slice | usable items | quotes | spanning rule (structural / fixed) | unreachable (structural / fixed) | excluded (no quote) |
|---|---|---|---|---|---|
| T1 | 58 | 58 | 0 / 0 | 0 / 0 | 0 |
| T4 | 27 | 47 | 0 / 0 | 0 / 0 | 0 |

Items credited with a copy from a document outside their `source_ids`: 19. Whole-quote copies not credited under `in-force`: T1 63 chunks in 25 items, T4 0 chunks in 0 items.

## T1 (n = 58, 21 source clusters)

| config | hit@1 | hit@3 | hit@5 [Wilson 95%] | hit@10 | recall@5 | MRR [boot] | nDCG@10 [boot] | nDCG@10 [cluster] | total ms p50/p95 |
|---|---|---|---|---|---|---|---|---|---|
| structural/any/bm25 | 0.190 | 0.310 | 0.466 [0.343, 0.592] | 0.500 | 0.466 | 0.283 [0.190, 0.383] | 0.335 [0.239, 0.436] | 0.335 [0.201, 0.469] | 50 / 435 |
| structural/any/bm25+rerank | 0.448 | 0.638 | 0.655 [0.527, 0.764] | 0.655 | 0.655 | 0.539 [0.424, 0.652] | 0.569 [0.454, 0.682] | 0.569 [0.454, 0.683] | 645 / 1055 |
| structural/bge-base/dense | 0.379 | 0.517 | 0.638 [0.509, 0.749] | 0.741 | 0.638 | 0.492 [0.383, 0.599] | 0.551 [0.447, 0.653] | 0.551 [0.386, 0.717] | 19 / 37 |
| structural/bge-base/dense+rerank | 0.500 | 0.810 | 0.845 [0.731, 0.916] | 0.879 | 0.845 | 0.653 [0.555, 0.750] | 0.710 [0.619, 0.796] | 0.710 [0.599, 0.820] | 592 / 627 |
| structural/qwen3-0.6b/dense | 0.414 | 0.621 | 0.655 [0.527, 0.764] | 0.879 | 0.655 | 0.541 [0.437, 0.646] | 0.621 [0.528, 0.712] | 0.621 [0.483, 0.758] | 91 / 438 |
| structural/qwen3-0.6b/dense+rerank | 0.569 | 0.828 | 0.862 [0.751, 0.928] | 0.914 | 0.862 | 0.702 [0.606, 0.794] | 0.755 [0.669, 0.835] | 0.755 [0.690, 0.819] | 673 / 1036 |
| structural/bge-base/hybrid | 0.310 | 0.517 | 0.672 [0.544, 0.779] | 0.810 | 0.672 | 0.455 [0.354, 0.557] | 0.540 [0.444, 0.631] | 0.540 [0.429, 0.650] | 14 / 26 |
| structural/bge-base/hybrid+rerank | 0.517 | 0.828 | 0.862 [0.751, 0.928] | 0.879 | 0.862 | 0.668 [0.570, 0.763] | 0.722 [0.631, 0.807] | 0.722 [0.646, 0.797] | 612 / 628 |
| structural/qwen3-0.6b/hybrid | 0.328 | 0.569 | 0.724 [0.598, 0.822] | 0.828 | 0.724 | 0.473 [0.375, 0.574] | 0.558 [0.465, 0.648] | 0.558 [0.470, 0.645] | 52 / 119 |
| structural/qwen3-0.6b/hybrid+rerank | 0.534 | 0.845 | 0.897 [0.792, 0.952] | 0.931 | 0.897 | 0.692 [0.599, 0.782] | 0.752 [0.669, 0.828] | 0.752 [0.697, 0.807] | 659 / 728 |
| fixed/any/bm25 | 0.190 | 0.379 | 0.448 [0.327, 0.575] | 0.552 | 0.448 | 0.291 [0.199, 0.392] | 0.353 [0.256, 0.452] | 0.353 [0.237, 0.469] | 13 / 98 |
| fixed/any/bm25+rerank | 0.397 | 0.603 | 0.638 [0.509, 0.749] | 0.724 | 0.638 | 0.502 [0.390, 0.611] | 0.556 [0.449, 0.658] | 0.556 [0.446, 0.666] | 596 / 670 |
| fixed/bge-base/dense | 0.155 | 0.328 | 0.414 [0.296, 0.542] | 0.552 | 0.414 | 0.266 [0.176, 0.361] | 0.333 [0.238, 0.429] | 0.333 [0.203, 0.463] | 20 / 39 |
| fixed/bge-base/dense+rerank | 0.414 | 0.638 | 0.707 [0.580, 0.808] | 0.759 | 0.707 | 0.530 [0.420, 0.638] | 0.586 [0.480, 0.689] | 0.586 [0.478, 0.693] | 607 / 650 |
| fixed/qwen3-0.6b/dense | 0.241 | 0.414 | 0.534 [0.408, 0.657] | 0.759 | 0.534 | 0.378 [0.282, 0.478] | 0.466 [0.375, 0.560] | 0.466 [0.371, 0.561] | 59 / 134 |
| fixed/qwen3-0.6b/dense+rerank | 0.448 | 0.707 | 0.724 [0.598, 0.822] | 0.862 | 0.724 | 0.581 [0.477, 0.684] | 0.649 [0.553, 0.740] | 0.649 [0.522, 0.775] | 661 / 760 |
| fixed/bge-base/hybrid | 0.190 | 0.345 | 0.448 [0.327, 0.575] | 0.672 | 0.448 | 0.315 [0.222, 0.413] | 0.399 [0.303, 0.493] | 0.399 [0.269, 0.528] | 16 / 30 |
| fixed/bge-base/hybrid+rerank | 0.431 | 0.690 | 0.741 [0.616, 0.837] | 0.828 | 0.741 | 0.563 [0.457, 0.667] | 0.627 [0.529, 0.722] | 0.627 [0.522, 0.733] | 602 / 651 |
| fixed/qwen3-0.6b/hybrid | 0.224 | 0.431 | 0.517 [0.392, 0.641] | 0.741 | 0.517 | 0.373 [0.281, 0.472] | 0.460 [0.369, 0.554] | 0.460 [0.355, 0.564] | 49 / 61 |
| fixed/qwen3-0.6b/hybrid+rerank | 0.466 | 0.724 | 0.759 [0.635, 0.850] | 0.862 | 0.759 | 0.591 [0.487, 0.694] | 0.657 [0.563, 0.747] | 0.657 [0.542, 0.771] | 649 / 686 |

### T1: planned comparisons (a − b)

| family | a | b | Δ nDCG@10 [boot] | Δ nDCG@10 [cluster] | Δ MRR [boot] | hit@5 b / c | McNemar p | Holm p |
|---|---|---|---|---|---|---|---|---|
| structural vs fixed | structural/any/bm25 | fixed/any/bm25 | -0.018 [-0.060, 0.026] | -0.018 [-0.054, 0.018] | -0.009 [-0.046, 0.035] | 4 / 3 | 1.000 | 1.000 |
| rerank vs none | structural/any/bm25+rerank | structural/any/bm25 | 0.233 [0.145, 0.327] | 0.233 [0.158, 0.309] | 0.256 [0.160, 0.359] | 11 / 0 | 0.001 | 0.038 |
| structural vs fixed | structural/any/bm25+rerank | fixed/any/bm25+rerank | 0.012 [-0.056, 0.078] | 0.012 [-0.017, 0.042] | 0.036 [-0.039, 0.111] | 4 / 3 | 1.000 | 1.000 |
| structural vs fixed | structural/bge-base/dense | fixed/bge-base/dense | 0.218 [0.105, 0.330] | 0.218 [-0.023, 0.459] | 0.226 [0.106, 0.343] | 19 / 6 | 0.015 | 0.424 |
| rerank vs none | structural/bge-base/dense+rerank | structural/bge-base/dense | 0.158 [0.079, 0.240] | 0.158 [0.057, 0.260] | 0.161 [0.073, 0.253] | 13 / 1 | 0.002 | 0.070 |
| structural vs fixed | structural/bge-base/dense+rerank | fixed/bge-base/dense+rerank | 0.124 [0.029, 0.220] | 0.124 [-0.034, 0.282] | 0.123 [0.024, 0.222] | 10 / 2 | 0.039 | 1.000 |
| structural vs fixed | structural/qwen3-0.6b/dense | fixed/qwen3-0.6b/dense | 0.154 [0.047, 0.263] | 0.154 [-0.024, 0.333] | 0.164 [0.046, 0.281] | 12 / 5 | 0.143 | 1.000 |
| qwen3-0.6b vs bge-base | structural/qwen3-0.6b/dense | structural/bge-base/dense | 0.069 [-0.021, 0.158] | 0.069 [-0.026, 0.165] | 0.050 [-0.053, 0.152] | 7 / 6 | 1.000 | 1.000 |
| rerank vs none | structural/qwen3-0.6b/dense+rerank | structural/qwen3-0.6b/dense | 0.134 [0.048, 0.222] | 0.134 [0.018, 0.250] | 0.161 [0.058, 0.264] | 13 / 1 | 0.002 | 0.070 |
| structural vs fixed | structural/qwen3-0.6b/dense+rerank | fixed/qwen3-0.6b/dense+rerank | 0.106 [0.010, 0.202] | 0.106 [-0.033, 0.246] | 0.121 [0.018, 0.225] | 11 / 3 | 0.057 | 1.000 |
| qwen3-0.6b vs bge-base | structural/qwen3-0.6b/dense+rerank | structural/bge-base/dense+rerank | 0.045 [-0.011, 0.113] | 0.045 [-0.042, 0.133] | 0.049 [-0.005, 0.118] | 3 / 2 | 1.000 | 1.000 |
| hybrid vs dense | structural/bge-base/hybrid | structural/bge-base/dense | -0.012 [-0.064, 0.044] | -0.012 [-0.079, 0.055] | -0.036 [-0.082, 0.009] | 6 / 4 | 0.754 | 1.000 |
| hybrid vs bm25 | structural/bge-base/hybrid | structural/any/bm25 | 0.204 [0.115, 0.298] | 0.204 [0.013, 0.395] | 0.173 [0.082, 0.269] | 16 / 4 | 0.012 | 0.355 |
| structural vs fixed | structural/bge-base/hybrid | fixed/bge-base/hybrid | 0.141 [0.046, 0.240] | 0.141 [-0.049, 0.331] | 0.140 [0.041, 0.245] | 16 / 3 | 0.004 | 0.146 |
| hybrid vs dense | structural/bge-base/hybrid+rerank | structural/bge-base/dense+rerank | 0.012 [-0.039, 0.070] | 0.012 [-0.051, 0.074] | 0.015 [-0.027, 0.068] | 3 / 2 | 1.000 | 1.000 |
| hybrid vs bm25 | structural/bge-base/hybrid+rerank | structural/any/bm25+rerank | 0.153 [0.079, 0.235] | 0.153 [0.037, 0.269] | 0.130 [0.062, 0.205] | 12 / 0 | 0.000 | 0.020 |
| rerank vs none | structural/bge-base/hybrid+rerank | structural/bge-base/hybrid | 0.182 [0.103, 0.265] | 0.182 [0.093, 0.271] | 0.213 [0.123, 0.307] | 12 / 1 | 0.003 | 0.116 |
| structural vs fixed | structural/bge-base/hybrid+rerank | fixed/bge-base/hybrid+rerank | 0.094 [0.007, 0.183] | 0.094 [-0.033, 0.221] | 0.105 [0.013, 0.198] | 10 / 3 | 0.092 | 1.000 |
| hybrid vs dense | structural/qwen3-0.6b/hybrid | structural/qwen3-0.6b/dense | -0.063 [-0.117, -0.006] | -0.063 [-0.140, 0.014] | -0.069 [-0.135, 0.001] | 6 / 2 | 0.289 | 1.000 |
| hybrid vs bm25 | structural/qwen3-0.6b/hybrid | structural/any/bm25 | 0.222 [0.138, 0.310] | 0.222 [0.066, 0.378] | 0.190 [0.105, 0.281] | 16 / 1 | 0.000 | 0.011 |
| structural vs fixed | structural/qwen3-0.6b/hybrid | fixed/qwen3-0.6b/hybrid | 0.098 [0.002, 0.198] | 0.098 [-0.025, 0.221] | 0.100 [0.002, 0.203] | 15 / 3 | 0.008 | 0.236 |
| qwen3-0.6b vs bge-base | structural/qwen3-0.6b/hybrid | structural/bge-base/hybrid | 0.018 [-0.066, 0.103] | 0.018 [-0.052, 0.088] | 0.017 [-0.078, 0.116] | 9 / 6 | 0.607 | 1.000 |
| hybrid vs dense | structural/qwen3-0.6b/hybrid+rerank | structural/qwen3-0.6b/dense+rerank | -0.003 [-0.030, 0.026] | -0.003 [-0.033, 0.027] | -0.011 [-0.042, 0.018] | 2 / 0 | 0.500 | 1.000 |
| hybrid vs bm25 | structural/qwen3-0.6b/hybrid+rerank | structural/any/bm25+rerank | 0.183 [0.104, 0.271] | 0.183 [0.087, 0.279] | 0.153 [0.081, 0.235] | 14 / 0 | 0.000 | 0.005 |
| rerank vs none | structural/qwen3-0.6b/hybrid+rerank | structural/qwen3-0.6b/hybrid | 0.194 [0.108, 0.279] | 0.194 [0.109, 0.279] | 0.219 [0.121, 0.317] | 10 / 0 | 0.002 | 0.070 |
| structural vs fixed | structural/qwen3-0.6b/hybrid+rerank | fixed/qwen3-0.6b/hybrid+rerank | 0.095 [0.010, 0.180] | 0.095 [-0.014, 0.204] | 0.101 [0.007, 0.194] | 10 / 2 | 0.039 | 1.000 |
| qwen3-0.6b vs bge-base | structural/qwen3-0.6b/hybrid+rerank | structural/bge-base/hybrid+rerank | 0.030 [-0.002, 0.074] | 0.030 [-0.014, 0.074] | 0.024 [-0.002, 0.064] | 2 / 0 | 0.500 | 1.000 |
| rerank vs none | fixed/any/bm25+rerank | fixed/any/bm25 | 0.203 [0.111, 0.297] | 0.203 [0.124, 0.282] | 0.211 [0.110, 0.315] | 13 / 2 | 0.007 | 0.236 |
| rerank vs none | fixed/bge-base/dense+rerank | fixed/bge-base/dense | 0.252 [0.156, 0.352] | 0.252 [0.199, 0.306] | 0.264 [0.153, 0.375] | 18 / 1 | 0.000 | 0.003 |
| qwen3-0.6b vs bge-base | fixed/qwen3-0.6b/dense | fixed/bge-base/dense | 0.133 [0.044, 0.226] | 0.133 [0.039, 0.227] | 0.112 [0.018, 0.209] | 12 / 5 | 0.143 | 1.000 |
| rerank vs none | fixed/qwen3-0.6b/dense+rerank | fixed/qwen3-0.6b/dense | 0.182 [0.077, 0.285] | 0.182 [0.084, 0.281] | 0.203 [0.085, 0.319] | 16 / 5 | 0.027 | 0.745 |
| qwen3-0.6b vs bge-base | fixed/qwen3-0.6b/dense+rerank | fixed/bge-base/dense+rerank | 0.063 [0.013, 0.126] | 0.063 [0.008, 0.118] | 0.051 [0.006, 0.110] | 4 / 3 | 1.000 | 1.000 |
| hybrid vs dense | fixed/bge-base/hybrid | fixed/bge-base/dense | 0.065 [0.007, 0.129] | 0.065 [0.022, 0.109] | 0.049 [-0.005, 0.112] | 5 / 3 | 0.727 | 1.000 |
| hybrid vs bm25 | fixed/bge-base/hybrid | fixed/any/bm25 | 0.045 [-0.025, 0.122] | 0.045 [-0.022, 0.113] | 0.024 [-0.047, 0.102] | 6 / 6 | 1.000 | 1.000 |
| hybrid vs dense | fixed/bge-base/hybrid+rerank | fixed/bge-base/dense+rerank | 0.042 [-0.007, 0.099] | 0.042 [0.003, 0.081] | 0.033 [-0.008, 0.083] | 6 / 4 | 0.754 | 1.000 |
| hybrid vs bm25 | fixed/bge-base/hybrid+rerank | fixed/any/bm25+rerank | 0.071 [0.017, 0.136] | 0.071 [0.027, 0.116] | 0.061 [0.011, 0.121] | 6 / 0 | 0.031 | 0.844 |
| rerank vs none | fixed/bge-base/hybrid+rerank | fixed/bge-base/hybrid | 0.229 [0.137, 0.325] | 0.229 [0.177, 0.281] | 0.248 [0.146, 0.354] | 18 / 1 | 0.000 | 0.003 |
| hybrid vs dense | fixed/qwen3-0.6b/hybrid | fixed/qwen3-0.6b/dense | -0.007 [-0.067, 0.054] | -0.007 [-0.049, 0.036] | -0.005 [-0.069, 0.060] | 4 / 5 | 1.000 | 1.000 |
| hybrid vs bm25 | fixed/qwen3-0.6b/hybrid | fixed/any/bm25 | 0.106 [0.042, 0.176] | 0.106 [0.057, 0.156] | 0.082 [0.016, 0.154] | 8 / 4 | 0.388 | 1.000 |
| qwen3-0.6b vs bge-base | fixed/qwen3-0.6b/hybrid | fixed/bge-base/hybrid | 0.061 [-0.012, 0.135] | 0.061 [-0.018, 0.140] | 0.058 [-0.026, 0.142] | 10 / 6 | 0.454 | 1.000 |
| hybrid vs dense | fixed/qwen3-0.6b/hybrid+rerank | fixed/qwen3-0.6b/dense+rerank | 0.008 [-0.014, 0.034] | 0.008 [-0.009, 0.024] | 0.010 [-0.008, 0.035] | 2 / 0 | 0.500 | 1.000 |
| hybrid vs bm25 | fixed/qwen3-0.6b/hybrid+rerank | fixed/any/bm25+rerank | 0.100 [0.034, 0.179] | 0.100 [0.029, 0.172] | 0.089 [0.025, 0.164] | 8 / 1 | 0.039 | 1.000 |
| rerank vs none | fixed/qwen3-0.6b/hybrid+rerank | fixed/qwen3-0.6b/hybrid | 0.197 [0.094, 0.302] | 0.197 [0.100, 0.294] | 0.218 [0.101, 0.333] | 17 / 3 | 0.003 | 0.090 |
| qwen3-0.6b vs bge-base | fixed/qwen3-0.6b/hybrid+rerank | fixed/bge-base/hybrid+rerank | 0.029 [-0.005, 0.078] | 0.029 [-0.006, 0.064] | 0.028 [-0.006, 0.076] | 2 / 1 | 1.000 | 1.000 |

### T1: latency (ms, p50 / p95)

| config | encode | search | rerank |
|---|---|---|---|
| structural/any/bm25 | 0.1 / 0.2 | 50.1 / 434.6 | 0.0 / 0.0 |
| structural/any/bm25+rerank | 0.1 / 0.2 | 50.1 / 434.6 | 596.2 / 756.6 |
| structural/bge-base/dense | 13.2 / 25.6 | 5.7 / 11.1 | 0.0 / 0.0 |
| structural/bge-base/dense+rerank | 13.2 / 25.6 | 5.7 / 11.1 | 570.7 / 605.7 |
| structural/qwen3-0.6b/dense | 71.1 / 169.6 | 11.6 / 313.7 | 0.0 / 0.0 |
| structural/qwen3-0.6b/dense+rerank | 71.1 / 169.6 | 11.6 / 313.7 | 582.0 / 607.4 |
| structural/bge-base/hybrid | 8.6 / 14.3 | 5.0 / 16.2 | 0.0 / 0.0 |
| structural/bge-base/hybrid+rerank | 8.6 / 14.3 | 5.0 / 16.2 | 595.8 / 607.4 |
| structural/qwen3-0.6b/hybrid | 42.5 / 84.9 | 7.8 / 75.9 | 0.0 / 0.0 |
| structural/qwen3-0.6b/hybrid+rerank | 42.5 / 84.9 | 7.8 / 75.9 | 605.4 / 618.0 |
| fixed/any/bm25 | 0.2 / 0.6 | 13.0 / 97.4 | 0.0 / 0.0 |
| fixed/any/bm25+rerank | 0.2 / 0.6 | 13.0 / 97.4 | 568.1 / 618.1 |
| fixed/bge-base/dense | 11.0 / 25.2 | 7.5 / 14.3 | 0.0 / 0.0 |
| fixed/bge-base/dense+rerank | 11.0 / 25.2 | 7.5 / 14.3 | 585.9 / 624.9 |
| fixed/qwen3-0.6b/dense | 42.9 / 82.5 | 11.8 / 35.0 | 0.0 / 0.0 |
| fixed/qwen3-0.6b/dense+rerank | 42.9 / 82.5 | 11.8 / 35.0 | 598.8 / 630.8 |
| fixed/bge-base/hybrid | 11.1 / 19.3 | 5.1 / 12.1 | 0.0 / 0.0 |
| fixed/bge-base/hybrid+rerank | 11.1 / 19.3 | 5.1 / 12.1 | 582.9 / 627.2 |
| fixed/qwen3-0.6b/hybrid | 36.5 / 50.2 | 12.6 / 19.2 | 0.0 / 0.0 |
| fixed/qwen3-0.6b/hybrid+rerank | 36.5 / 50.2 | 12.6 / 19.2 | 598.4 / 632.7 |

## T4 (n = 27, 7 source clusters)

| config | hit@1 | hit@3 | hit@5 [Wilson 95%] | hit@10 | recall@5 | MRR [boot] | nDCG@10 [boot] | nDCG@10 [cluster] | total ms p50/p95 |
|---|---|---|---|---|---|---|---|---|---|
| structural/any/bm25 | 0.407 | 0.556 | 0.593 [0.407, 0.755] | 0.741 | 0.556 | 0.501 [0.339, 0.670] | 0.488 [0.339, 0.647] | 0.488 [0.151, 0.825] | 5 / 51 |
| structural/any/bm25+rerank | 0.519 | 0.704 | 0.778 [0.592, 0.894] | 0.815 | 0.722 | 0.615 [0.457, 0.772] | 0.574 [0.432, 0.722] | 0.574 [0.304, 0.845] | 607 / 646 |
| structural/bge-base/dense | 0.333 | 0.519 | 0.593 [0.407, 0.755] | 0.704 | 0.463 | 0.435 [0.282, 0.597] | 0.396 [0.271, 0.530] | 0.396 [0.108, 0.684] | 13 / 25 |
| structural/bge-base/dense+rerank | 0.630 | 0.778 | 0.815 [0.633, 0.918] | 0.852 | 0.704 | 0.719 [0.568, 0.861] | 0.630 [0.487, 0.768] | 0.630 [0.298, 0.963] | 595 / 617 |
| structural/qwen3-0.6b/dense | 0.333 | 0.444 | 0.593 [0.407, 0.755] | 0.741 | 0.519 | 0.432 [0.279, 0.592] | 0.409 [0.278, 0.553] | 0.409 [0.161, 0.657] | 59 / 102 |
| structural/qwen3-0.6b/dense+rerank | 0.556 | 0.815 | 0.889 [0.719, 0.961] | 0.889 | 0.759 | 0.688 [0.544, 0.823] | 0.620 [0.491, 0.750] | 0.620 [0.327, 0.913] | 647 / 687 |
| structural/bge-base/hybrid | 0.333 | 0.630 | 0.704 [0.515, 0.841] | 0.778 | 0.593 | 0.487 [0.340, 0.641] | 0.469 [0.338, 0.609] | 0.469 [0.189, 0.749] | 19 / 36 |
| structural/bge-base/hybrid+rerank | 0.630 | 0.778 | 0.852 [0.675, 0.941] | 0.889 | 0.778 | 0.725 [0.578, 0.864] | 0.662 [0.523, 0.795] | 0.662 [0.342, 0.982] | 623 / 634 |
| structural/qwen3-0.6b/hybrid | 0.333 | 0.593 | 0.667 [0.478, 0.814] | 0.815 | 0.593 | 0.482 [0.338, 0.638] | 0.468 [0.339, 0.605] | 0.468 [0.169, 0.767] | 53 / 82 |
| structural/qwen3-0.6b/hybrid+rerank | 0.556 | 0.778 | 0.852 [0.675, 0.941] | 0.889 | 0.796 | 0.690 [0.548, 0.825] | 0.642 [0.511, 0.770] | 0.642 [0.368, 0.916] | 669 / 696 |
| fixed/any/bm25 | 0.296 | 0.556 | 0.593 [0.407, 0.755] | 0.704 | 0.500 | 0.429 [0.282, 0.586] | 0.428 [0.300, 0.564] | 0.428 [0.153, 0.704] | 5 / 51 |
| fixed/any/bm25+rerank | 0.593 | 0.778 | 0.815 [0.633, 0.918] | 0.889 | 0.722 | 0.701 [0.552, 0.840] | 0.657 [0.529, 0.779] | 0.657 [0.455, 0.858] | 628 / 672 |
| fixed/bge-base/dense | 0.259 | 0.444 | 0.481 [0.307, 0.660] | 0.630 | 0.370 | 0.381 [0.232, 0.537] | 0.361 [0.237, 0.491] | 0.361 [0.067, 0.654] | 16 / 30 |
| fixed/bge-base/dense+rerank | 0.519 | 0.704 | 0.704 [0.515, 0.841] | 0.741 | 0.611 | 0.605 [0.438, 0.765] | 0.551 [0.400, 0.702] | 0.551 [0.229, 0.873] | 633 / 654 |
| fixed/qwen3-0.6b/dense | 0.296 | 0.481 | 0.704 [0.515, 0.841] | 0.704 | 0.481 | 0.417 [0.267, 0.570] | 0.383 [0.256, 0.513] | 0.383 [0.109, 0.657] | 41 / 55 |
| fixed/qwen3-0.6b/dense+rerank | 0.556 | 0.741 | 0.778 [0.592, 0.894] | 0.889 | 0.667 | 0.660 [0.507, 0.808] | 0.600 [0.471, 0.731] | 0.600 [0.365, 0.834] | 662 / 690 |
| fixed/bge-base/hybrid | 0.333 | 0.481 | 0.593 [0.407, 0.755] | 0.704 | 0.481 | 0.449 [0.294, 0.609] | 0.435 [0.301, 0.573] | 0.435 [0.142, 0.728] | 22 / 32 |
| fixed/bge-base/hybrid+rerank | 0.556 | 0.778 | 0.815 [0.633, 0.918] | 0.889 | 0.685 | 0.681 [0.535, 0.823] | 0.624 [0.493, 0.751] | 0.624 [0.397, 0.851] | 645 / 667 |
| fixed/qwen3-0.6b/hybrid | 0.222 | 0.519 | 0.593 [0.407, 0.755] | 0.741 | 0.463 | 0.399 [0.264, 0.543] | 0.410 [0.291, 0.532] | 0.410 [0.163, 0.658] | 49 / 59 |
| fixed/qwen3-0.6b/hybrid+rerank | 0.593 | 0.778 | 0.815 [0.633, 0.918] | 0.926 | 0.704 | 0.696 [0.547, 0.838] | 0.650 [0.523, 0.773] | 0.650 [0.440, 0.861] | 673 / 713 |

### T4: planned comparisons (a − b)

| family | a | b | Δ nDCG@10 [boot] | Δ nDCG@10 [cluster] | Δ MRR [boot] | hit@5 b / c | McNemar p | Holm p |
|---|---|---|---|---|---|---|---|---|
| structural vs fixed | structural/any/bm25 | fixed/any/bm25 | 0.060 [-0.053, 0.167] | 0.060 [-0.132, 0.251] | 0.071 [-0.082, 0.222] | 3 / 3 | 1.000 | 1.000 |
| rerank vs none | structural/any/bm25+rerank | structural/any/bm25 | 0.086 [0.019, 0.167] | 0.086 [0.004, 0.168] | 0.114 [0.029, 0.212] | 5 / 0 | 0.062 | 1.000 |
| structural vs fixed | structural/any/bm25+rerank | fixed/any/bm25+rerank | -0.082 [-0.204, 0.030] | -0.082 [-0.184, 0.020] | -0.086 [-0.250, 0.067] | 2 / 3 | 1.000 | 1.000 |
| structural vs fixed | structural/bge-base/dense | fixed/bge-base/dense | 0.036 [-0.052, 0.129] | 0.036 [-0.034, 0.105] | 0.055 [-0.067, 0.190] | 6 / 3 | 0.508 | 1.000 |
| rerank vs none | structural/bge-base/dense+rerank | structural/bge-base/dense | 0.234 [0.135, 0.345] | 0.234 [0.077, 0.391] | 0.284 [0.159, 0.423] | 6 / 0 | 0.031 | 1.000 |
| structural vs fixed | structural/bge-base/dense+rerank | fixed/bge-base/dense+rerank | 0.079 [-0.023, 0.182] | 0.079 [0.008, 0.150] | 0.114 [-0.034, 0.272] | 4 / 1 | 0.375 | 1.000 |
| structural vs fixed | structural/qwen3-0.6b/dense | fixed/qwen3-0.6b/dense | 0.026 [-0.090, 0.154] | 0.026 [-0.157, 0.209] | 0.015 [-0.142, 0.182] | 2 / 5 | 0.453 | 1.000 |
| qwen3-0.6b vs bge-base | structural/qwen3-0.6b/dense | structural/bge-base/dense | 0.013 [-0.091, 0.119] | 0.013 [-0.105, 0.131] | -0.003 [-0.143, 0.137] | 3 / 3 | 1.000 | 1.000 |
| rerank vs none | structural/qwen3-0.6b/dense+rerank | structural/qwen3-0.6b/dense | 0.211 [0.127, 0.306] | 0.211 [0.098, 0.324] | 0.256 [0.141, 0.380] | 8 / 0 | 0.008 | 0.344 |
| structural vs fixed | structural/qwen3-0.6b/dense+rerank | fixed/qwen3-0.6b/dense+rerank | 0.021 [-0.077, 0.116] | 0.021 [-0.070, 0.111] | 0.028 [-0.103, 0.161] | 3 / 0 | 0.250 | 1.000 |
| qwen3-0.6b vs bge-base | structural/qwen3-0.6b/dense+rerank | structural/bge-base/dense+rerank | -0.010 [-0.113, 0.071] | -0.010 [-0.095, 0.075] | -0.031 [-0.133, 0.052] | 3 / 1 | 0.625 | 1.000 |
| hybrid vs dense | structural/bge-base/hybrid | structural/bge-base/dense | 0.073 [-0.001, 0.157] | 0.073 [-0.031, 0.177] | 0.052 [-0.050, 0.168] | 4 / 1 | 0.375 | 1.000 |
| hybrid vs bm25 | structural/bge-base/hybrid | structural/any/bm25 | -0.019 [-0.090, 0.049] | -0.019 [-0.134, 0.096] | -0.014 [-0.110, 0.079] | 4 / 1 | 0.375 | 1.000 |
| structural vs fixed | structural/bge-base/hybrid | fixed/bge-base/hybrid | 0.034 [-0.061, 0.126] | 0.034 [-0.045, 0.113] | 0.037 [-0.081, 0.160] | 6 / 3 | 0.508 | 1.000 |
| hybrid vs dense | structural/bge-base/hybrid+rerank | structural/bge-base/dense+rerank | 0.032 [0.002, 0.070] | 0.032 [-0.030, 0.094] | 0.006 [-0.007, 0.026] | 1 / 0 | 1.000 | 1.000 |
| hybrid vs bm25 | structural/bge-base/hybrid+rerank | structural/any/bm25+rerank | 0.088 [-0.033, 0.222] | 0.088 [-0.098, 0.273] | 0.110 [-0.019, 0.259] | 3 / 1 | 0.625 | 1.000 |
| rerank vs none | structural/bge-base/hybrid+rerank | structural/bge-base/hybrid | 0.193 [0.106, 0.296] | 0.193 [0.063, 0.323] | 0.238 [0.135, 0.353] | 4 / 0 | 0.125 | 1.000 |
| structural vs fixed | structural/bge-base/hybrid+rerank | fixed/bge-base/hybrid+rerank | 0.039 [-0.070, 0.146] | 0.039 [-0.119, 0.196] | 0.044 [-0.097, 0.186] | 3 / 2 | 1.000 | 1.000 |
| hybrid vs dense | structural/qwen3-0.6b/hybrid | structural/qwen3-0.6b/dense | 0.059 [-0.027, 0.145] | 0.059 [-0.038, 0.155] | 0.050 [-0.048, 0.144] | 4 / 2 | 0.688 | 1.000 |
| hybrid vs bm25 | structural/qwen3-0.6b/hybrid | structural/any/bm25 | -0.020 [-0.081, 0.040] | -0.020 [-0.112, 0.072] | -0.019 [-0.092, 0.051] | 3 / 1 | 0.625 | 1.000 |
| structural vs fixed | structural/qwen3-0.6b/hybrid | fixed/qwen3-0.6b/hybrid | 0.058 [-0.036, 0.154] | 0.058 [-0.096, 0.211] | 0.083 [-0.066, 0.232] | 4 / 2 | 0.688 | 1.000 |
| qwen3-0.6b vs bge-base | structural/qwen3-0.6b/hybrid | structural/bge-base/hybrid | -0.001 [-0.047, 0.045] | -0.001 [-0.067, 0.064] | -0.005 [-0.074, 0.058] | 0 / 1 | 1.000 | 1.000 |
| hybrid vs dense | structural/qwen3-0.6b/hybrid+rerank | structural/qwen3-0.6b/dense+rerank | 0.022 [-0.002, 0.054] | 0.022 [0.002, 0.042] | 0.002 [-0.010, 0.017] | 0 / 1 | 1.000 | 1.000 |
| hybrid vs bm25 | structural/qwen3-0.6b/hybrid+rerank | structural/any/bm25+rerank | 0.068 [-0.011, 0.174] | 0.068 [-0.035, 0.171] | 0.075 [-0.019, 0.193] | 2 / 0 | 0.500 | 1.000 |
| rerank vs none | structural/qwen3-0.6b/hybrid+rerank | structural/qwen3-0.6b/hybrid | 0.174 [0.099, 0.257] | 0.174 [0.094, 0.254] | 0.208 [0.114, 0.308] | 5 / 0 | 0.062 | 1.000 |
| structural vs fixed | structural/qwen3-0.6b/hybrid+rerank | fixed/qwen3-0.6b/hybrid+rerank | -0.008 [-0.136, 0.112] | -0.008 [-0.145, 0.128] | -0.007 [-0.162, 0.148] | 3 / 2 | 1.000 | 1.000 |
| qwen3-0.6b vs bge-base | structural/qwen3-0.6b/hybrid+rerank | structural/bge-base/hybrid+rerank | -0.020 [-0.121, 0.060] | -0.020 [-0.153, 0.113] | -0.035 [-0.130, 0.039] | 1 / 1 | 1.000 | 1.000 |
| rerank vs none | fixed/any/bm25+rerank | fixed/any/bm25 | 0.228 [0.110, 0.351] | 0.228 [0.062, 0.394] | 0.271 [0.121, 0.427] | 7 / 1 | 0.070 | 1.000 |
| rerank vs none | fixed/bge-base/dense+rerank | fixed/bge-base/dense | 0.190 [0.105, 0.289] | 0.190 [0.078, 0.303] | 0.224 [0.122, 0.338] | 6 / 0 | 0.031 | 1.000 |
| qwen3-0.6b vs bge-base | fixed/qwen3-0.6b/dense | fixed/bge-base/dense | 0.022 [-0.051, 0.088] | 0.022 [-0.078, 0.123] | 0.036 [-0.032, 0.102] | 7 / 1 | 0.070 | 1.000 |
| rerank vs none | fixed/qwen3-0.6b/dense+rerank | fixed/qwen3-0.6b/dense | 0.217 [0.124, 0.323] | 0.217 [0.036, 0.397] | 0.243 [0.112, 0.382] | 4 / 2 | 0.688 | 1.000 |
| qwen3-0.6b vs bge-base | fixed/qwen3-0.6b/dense+rerank | fixed/bge-base/dense+rerank | 0.049 [-0.069, 0.154] | 0.049 [-0.095, 0.193] | 0.055 [-0.074, 0.181] | 3 / 1 | 0.625 | 1.000 |
| hybrid vs dense | fixed/bge-base/hybrid | fixed/bge-base/dense | 0.075 [0.001, 0.169] | 0.075 [0.004, 0.145] | 0.069 [-0.010, 0.178] | 4 / 1 | 0.375 | 1.000 |
| hybrid vs bm25 | fixed/bge-base/hybrid | fixed/any/bm25 | 0.007 [-0.042, 0.057] | 0.007 [-0.033, 0.046] | 0.020 [-0.032, 0.078] | 1 / 1 | 1.000 | 1.000 |
| hybrid vs dense | fixed/bge-base/hybrid+rerank | fixed/bge-base/dense+rerank | 0.073 [-0.001, 0.156] | 0.073 [-0.058, 0.204] | 0.076 [-0.007, 0.179] | 3 / 0 | 0.250 | 1.000 |
| hybrid vs bm25 | fixed/bge-base/hybrid+rerank | fixed/any/bm25+rerank | -0.033 [-0.068, -0.005] | -0.033 [-0.064, -0.002] | -0.019 [-0.060, 0.006] | 1 / 1 | 1.000 | 1.000 |
| rerank vs none | fixed/bge-base/hybrid+rerank | fixed/bge-base/hybrid | 0.188 [0.082, 0.300] | 0.188 [0.018, 0.359] | 0.232 [0.095, 0.376] | 6 / 0 | 0.031 | 1.000 |
| hybrid vs dense | fixed/qwen3-0.6b/hybrid | fixed/qwen3-0.6b/dense | 0.027 [-0.048, 0.109] | 0.027 [-0.072, 0.126] | -0.018 [-0.092, 0.055] | 1 / 4 | 0.375 | 1.000 |
| hybrid vs bm25 | fixed/qwen3-0.6b/hybrid | fixed/any/bm25 | -0.018 [-0.072, 0.035] | -0.018 [-0.082, 0.046] | -0.030 [-0.096, 0.026] | 1 / 1 | 1.000 | 1.000 |
| qwen3-0.6b vs bge-base | fixed/qwen3-0.6b/hybrid | fixed/bge-base/hybrid | -0.025 [-0.077, 0.022] | -0.025 [-0.097, 0.047] | -0.050 [-0.128, 0.019] | 2 / 2 | 1.000 | 1.000 |
| hybrid vs dense | fixed/qwen3-0.6b/hybrid+rerank | fixed/qwen3-0.6b/dense+rerank | 0.051 [-0.001, 0.136] | 0.051 [-0.045, 0.147] | 0.037 [-0.003, 0.113] | 2 / 1 | 1.000 | 1.000 |
| hybrid vs bm25 | fixed/qwen3-0.6b/hybrid+rerank | fixed/any/bm25+rerank | -0.006 [-0.036, 0.019] | -0.006 [-0.021, 0.009] | -0.004 [-0.023, 0.013] | 1 / 1 | 1.000 | 1.000 |
| rerank vs none | fixed/qwen3-0.6b/hybrid+rerank | fixed/qwen3-0.6b/hybrid | 0.240 [0.137, 0.351] | 0.240 [0.088, 0.393] | 0.297 [0.151, 0.446] | 6 / 0 | 0.031 | 1.000 |
| qwen3-0.6b vs bge-base | fixed/qwen3-0.6b/hybrid+rerank | fixed/bge-base/hybrid+rerank | 0.027 [-0.000, 0.058] | 0.027 [0.008, 0.046] | 0.015 [-0.016, 0.060] | 0 / 0 | 1.000 | 1.000 |

### T4: latency (ms, p50 / p95)

| config | encode | search | rerank |
|---|---|---|---|
| structural/any/bm25 | 0.1 / 0.2 | 4.9 / 50.9 | 0.0 / 0.0 |
| structural/any/bm25+rerank | 0.1 / 0.2 | 4.9 / 50.9 | 573.8 / 602.6 |
| structural/bge-base/dense | 8.4 / 10.0 | 4.2 / 15.8 | 0.0 / 0.0 |
| structural/bge-base/dense+rerank | 8.4 / 10.0 | 4.2 / 15.8 | 580.7 / 602.6 |
| structural/qwen3-0.6b/dense | 52.7 / 90.6 | 6.1 / 12.5 | 0.0 / 0.0 |
| structural/qwen3-0.6b/dense+rerank | 52.7 / 90.6 | 6.1 / 12.5 | 585.7 / 597.6 |
| structural/bge-base/hybrid | 12.9 / 27.7 | 6.0 / 12.2 | 0.0 / 0.0 |
| structural/bge-base/hybrid+rerank | 12.9 / 27.7 | 6.0 / 12.2 | 602.5 / 612.1 |
| structural/qwen3-0.6b/hybrid | 46.5 / 76.6 | 5.9 / 11.8 | 0.0 / 0.0 |
| structural/qwen3-0.6b/hybrid+rerank | 46.5 / 76.6 | 5.9 / 11.8 | 611.2 / 622.9 |
| fixed/any/bm25 | 0.2 / 0.4 | 5.2 / 51.1 | 0.0 / 0.0 |
| fixed/any/bm25+rerank | 0.2 / 0.4 | 5.2 / 51.1 | 616.2 / 641.3 |
| fixed/bge-base/dense | 11.2 / 20.1 | 5.0 / 11.7 | 0.0 / 0.0 |
| fixed/bge-base/dense+rerank | 11.2 / 20.1 | 5.0 / 11.7 | 618.4 / 631.5 |
| fixed/qwen3-0.6b/dense | 35.2 / 39.9 | 4.4 / 16.8 | 0.0 / 0.0 |
| fixed/qwen3-0.6b/dense+rerank | 35.2 / 39.9 | 4.4 / 16.8 | 624.4 / 634.0 |
| fixed/bge-base/hybrid | 13.4 / 23.7 | 5.4 / 10.5 | 0.0 / 0.0 |
| fixed/bge-base/hybrid+rerank | 13.4 / 23.7 | 5.4 / 10.5 | 626.3 / 637.8 |
| fixed/qwen3-0.6b/hybrid | 36.9 / 48.8 | 5.3 / 16.9 | 0.0 / 0.0 |
| fixed/qwen3-0.6b/hybrid+rerank | 36.9 / 48.8 | 5.3 / 16.9 | 628.1 / 656.2 |

