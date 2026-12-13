# Evaluation: `out/bench_after/classical/sim_stopgo` vs `/Users/PrakharSaxena/Documents/Code/Guardex AI/data/ground_truth/sim_stopgo.json`

## Counting

| final count (pred / true) | 14 / 14 |
|---|---|
| count accuracy | 100.0% |
| forward crossings TP / FP / FN | 14 / 0 / 0 |
| precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| reverse crossings (pred / true) | 0 / 0 |


## Object speed

| measure | MAE (mm/s) | median % err | mean % err |
|---|---|---|---|
| speed at crossing (0.5 s window) | 10.1 | 0.9% | 8.1% |
| mean speed over tracked window | 1.6 | 0.5% | 1.1% |

<details><summary>per object</summary>

| gt id | special | live pred | live true | mean pred | mean true | status |
|---|---|---|---|---|---|---|
| 1 |  | 201.8 | 200.0 | 201.2 | 200.0 | riding |
| 2 |  | 118.7 | 116.2 | 186.3 | 184.8 | riding |
| 3 |  | 246.5 | 250.0 | 68.8 | 70.4 | riding |
| 4 |  | 250.5 | 250.0 | 247.7 | 247.2 | riding |
| 5 |  | 243.0 | 250.0 | 247.0 | 250.0 | riding |
| 6 |  | 251.8 | 250.0 | 250.6 | 250.0 | riding |
| 7 |  | 249.3 | 250.0 | 249.2 | 250.0 | riding |
| 8 |  | 0.0 | 116.4 | 88.8 | 89.3 | riding |
| 9 |  | 150.0 | 150.0 | 75.8 | 77.1 | riding |
| 10 |  | 150.9 | 150.0 | 150.4 | 150.0 | riding |
| 11 |  | 148.0 | 150.0 | 150.0 | 150.0 | riding |
| 12 |  | 151.2 | 150.0 | 158.5 | 150.0 | riding |
| 13 |  | 147.6 | 150.0 | 147.5 | 150.0 | riding |
| 14 |  | 151.0 | 150.0 | 149.9 | 150.0 | riding |

</details>

## Belt speed

| metric | value |
|---|---|
| MAE (all frames) | 0.98 mm/s |
| RMSE | 4.73 mm/s |
| 95th percentile abs error | 4.08 mm/s |
| error while running (median / mean) | 0.08% / 1.73% |
| frames reported exactly 0.0 while truly stopped | 89.9% |
| stop detection latency | 0.00s, 0.00s |
| restart detection latency | 0.27s, 0.30s |


## Performance

Processing time per frame: mean 26.4 ms, p95 36.4 ms (max sustainable ≈ 38 FPS, excluding drawing and video encoding).
