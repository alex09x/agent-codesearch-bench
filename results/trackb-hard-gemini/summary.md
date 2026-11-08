# Track B: trackb-hard-gemini

Model `gemini-3.8-flash-medium`; 50 tasks with a finished session in every arm. Means with 95% bootstrap CIs (B = 1000, seed 42); cost over successful sessions. total_tokens counts input, output and cache read and write tokens as reported by the session; cost_usd is the session's own list-price cost. Tool used: sessions that ran the arm's tool at least once (where collected); Blocked: sessions with a call blocked by the permission check.

## Sessions per arm

| Arm | Records | OK | Cost USD | Missing task indices (0-based, sample order) |
|---|---|---|---|---|
| baseline | 50/50 | 50 | 0.00 | none |
| semble | 50/50 | 50 | 0.00 | none |
| graphify | 50/50 | 50 | 0.00 | none |

## Results on tasks finished in every arm

| Arm | Done | Tool used | Blocked | file_recall@1 | file_recall@5 | file_recall@10 | mrr | span_recall | span_precision | total_tokens | output_tokens | num_turns | duration_s | cost_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 50/50 | n/a | 1 | 0.177 [0.147, 0.205] | 0.485 [0.414, 0.557] | 0.530 [0.451, 0.604] | 0.864 [0.766, 0.950] | 0.338 [0.277, 0.401] | 0.481 [0.403, 0.563] | 1,583,386 [1,325,093, 1,862,986] | 22,646 [19,646, 26,041] | 46 [41, 51] | 276 [244, 306] | n/a |
| semble | 50/50 | 41/50 | 0 | 0.184 [0.156, 0.212] | 0.479 [0.402, 0.549] | 0.523 [0.441, 0.600] | 0.881 [0.791, 0.960] | 0.331 [0.269, 0.397] | 0.456 [0.381, 0.534] | 1,929,788 [1,597,409, 2,306,917] | 25,695 [21,811, 30,071] | 48 [43, 54] | 309 [273, 350] | n/a |
| graphify | 50/50 | 50/50 | 1 | 0.177 [0.147, 0.205] | 0.476 [0.412, 0.542] | 0.538 [0.460, 0.619] | 0.865 [0.770, 0.950] | 0.355 [0.296, 0.421] | 0.478 [0.399, 0.562] | 2,138,408 [1,790,267, 2,535,558] | 26,426 [22,996, 29,940] | 52 [47, 58] | 326 [290, 362] | n/a |

Paired bootstrap against `baseline`:

| Arm | Metric | Diff | 95% CI | p |
|---|---|---|---|---|
| semble | file_recall@1 | +0.007 | [+0.000, +0.020] | 0.720 |
| semble | file_recall@5 | -0.006 | [-0.038, +0.023] | 0.738 |
| semble | file_recall@10 | -0.006 | [-0.041, +0.026] | 0.752 |
| semble | mrr | +0.017 | [+0.000, +0.043] | 0.102 |
| semble | span_recall | -0.006 | [-0.030, +0.021] | 0.638 |
| semble | span_precision | -0.025 | [-0.076, +0.023] | 0.306 |
| semble | total_tokens | +346402.560 | [+156187.149, +578714.658] | 0.002 |
| semble | duration_s | +33.853 | [+15.153, +55.592] | 0.000 |
| graphify | file_recall@1 | +0.000 | [+0.000, +0.000] | 1.000 |
| graphify | file_recall@5 | -0.010 | [-0.044, +0.025] | 0.562 |
| graphify | file_recall@10 | +0.009 | [-0.031, +0.046] | 0.684 |
| graphify | mrr | +0.001 | [+0.000, +0.003] | 0.700 |
| graphify | span_recall | +0.017 | [-0.011, +0.047] | 0.250 |
| graphify | span_precision | -0.002 | [-0.038, +0.037] | 0.886 |
| graphify | total_tokens | +555022.540 | [+392547.597, +736731.525] | 0.000 |
| graphify | duration_s | +50.309 | [+31.751, +69.408] | 0.000 |
