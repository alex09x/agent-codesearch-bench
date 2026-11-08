# Track B agents: trackb-hard-haiku, trackb-hard-gemini

50 tasks with a finished session in every arm of every run. Means with 95% bootstrap CIs (B = 1000, seed 42). Cost and time are not compared across agents; each run's own summary has them.

| Run | Model | Arm | All files found | file_recall@10 | span_recall | span_precision |
|---|---|---|---|---|---|---|
| trackb-hard-haiku | `claude-haiku-5-5` | baseline | 3/50 | 0.459 [0.386, 0.525] | 0.289 [0.239, 0.343] | 0.562 [0.480, 0.651] |
| trackb-hard-haiku | `claude-haiku-5-5` | semble | 6/50 | 0.498 [0.421, 0.575] | 0.293 [0.240, 0.346] | 0.547 [0.463, 0.633] |
| trackb-hard-haiku | `claude-haiku-5-5` | graphify | 3/50 | 0.441 [0.365, 0.511] | 0.297 [0.248, 0.343] | 0.557 [0.469, 0.646] |
| trackb-hard-gemini | `gemini-3.8-flash-medium` | baseline | 4/50 | 0.530 [0.451, 0.604] | 0.338 [0.277, 0.401] | 0.481 [0.403, 0.563] |
| trackb-hard-gemini | `gemini-3.8-flash-medium` | semble | 5/50 | 0.523 [0.441, 0.600] | 0.331 [0.269, 0.397] | 0.456 [0.381, 0.534] |
| trackb-hard-gemini | `gemini-3.8-flash-medium` | graphify | 6/50 | 0.538 [0.460, 0.619] | 0.355 [0.296, 0.421] | 0.478 [0.399, 0.562] |

Paired bootstrap against `trackb-hard-haiku`, same arm and tasks:

| Run | Arm | Metric | Diff | 95% CI | p |
|---|---|---|---|---|---|
| trackb-hard-gemini | baseline | file_recall@10 | +0.071 | [+0.016, +0.125] | 0.014 |
| trackb-hard-gemini | baseline | span_recall | +0.048 | [+0.005, +0.093] | 0.030 |
| trackb-hard-gemini | baseline | span_precision | -0.082 | [-0.156, -0.017] | 0.012 |
| trackb-hard-gemini | semble | file_recall@10 | +0.025 | [-0.030, +0.084] | 0.366 |
| trackb-hard-gemini | semble | span_recall | +0.038 | [-0.007, +0.091] | 0.112 |
| trackb-hard-gemini | semble | span_precision | -0.091 | [-0.159, -0.026] | 0.006 |
| trackb-hard-gemini | graphify | file_recall@10 | +0.098 | [+0.030, +0.164] | 0.008 |
| trackb-hard-gemini | graphify | span_recall | +0.058 | [+0.012, +0.107] | 0.012 |
| trackb-hard-gemini | graphify | span_precision | -0.078 | [-0.138, -0.019] | 0.018 |
