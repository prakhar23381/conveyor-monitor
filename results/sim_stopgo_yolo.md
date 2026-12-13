# Evaluation: `out/bench/yolo/sim_stopgo` vs `/Users/PrakharSaxena/Documents/Code/Guardex AI/data/ground_truth/sim_stopgo.json`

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
| speed at crossing (0.5 s window) | 10.1 | 0.9% | 8.3% |
| mean speed over tracked window | 1.2 | 0.5% | 0.7% |

<details><summary>per object</summary>

| gt id | special | live pred | live true | mean pred | mean true | status |
|---|---|---|---|---|---|---|
| 1 |  | 201.5 | 200.0 | 198.8 | 200.0 | riding |
| 2 |  | 111.5 | 116.2 | 185.4 | 183.5 | riding |
| 3 |  | 248.6 | 250.0 | 69.7 | 71.2 | riding |
| 4 |  | 249.6 | 250.0 | 248.1 | 247.2 | riding |
| 5 |  | 247.5 | 250.0 | 244.7 | 250.0 | riding |
| 6 |  | 251.5 | 250.0 | 248.0 | 250.0 | riding |
| 7 |  | 250.8 | 250.0 | 249.3 | 250.0 | riding |
| 8 |  | 0.0 | 116.4 | 89.8 | 90.1 | riding |
| 9 |  | 151.4 | 150.0 | 77.3 | 77.9 | riding |
| 10 |  | 148.8 | 150.0 | 150.0 | 150.0 | riding |
| 11 |  | 144.3 | 150.0 | 149.4 | 150.0 | riding |
| 12 |  | 151.5 | 150.0 | 149.7 | 150.0 | riding |
| 13 |  | 151.7 | 150.0 | 150.1 | 150.0 | riding |
| 14 |  | 149.1 | 150.0 | 148.7 | 150.0 | riding |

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

Processing time per frame: mean 40.8 ms, p95 41.5 ms (max sustainable ≈ 24 FPS, excluding drawing and video encoding).
