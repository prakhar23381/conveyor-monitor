# Evaluation: `out/bench_after/classical/sim_full` vs `/Users/PrakharSaxena/Documents/Code/Guardex AI/data/ground_truth/sim_full.json`

## Counting

| final count (pred / true) | 25 / 26 |
|---|---|
| count accuracy | 96.2% |
| forward crossings TP / FP / FN | 25 / 0 / 1 |
| precision / recall / F1 | 1.000 / 0.962 / 0.980 |
| reverse crossings (pred / true) | 0 / 0 |

Missed (t, object, special): 34.70s obj13 belt_coloured

## Object speed

| measure | MAE (mm/s) | median % err | mean % err |
|---|---|---|---|
| speed at crossing (0.5 s window) | 5.5 | 1.0% | 2.2% |
| mean speed over tracked window | 4.0 | 0.3% | 1.7% |

<details><summary>per object</summary>

| gt id | special | live pred | live true | mean pred | mean true | status |
|---|---|---|---|---|---|---|
| 1 |  | 178.3 | 180.0 | 180.0 | 180.0 | riding |
| 2 |  | 181.3 | 180.0 | 179.5 | 180.0 | riding |
| 3 |  | 222.0 | 225.2 | 189.2 | 189.2 | riding |
| 5 | touching_side_by_side | 279.4 | 288.3 | 235.2 | 236.0 | riding |
| 4 | touching_side_by_side | 255.2 | 287.3 | 244.1 | 235.2 | riding |
| 6 |  | 321.2 | 320.0 | 306.7 | 306.4 | riding |
| 7 | touching_nose_to_tail | 321.1 | 320.0 | 319.2 | 320.0 | riding |
| 8 | touching_nose_to_tail | 329.6 | 320.0 | 331.2 | 320.0 | riding |
| 9 |  | 316.1 | 320.0 | 312.6 | 320.0 | riding |
| 10 | slipping_can | 240.5 | 240.0 | 240.3 | 240.0 | slipping |
| 11 |  | 119.3 | 113.0 | 227.4 | 225.4 | riding |
| 28 | placed_mid_belt | 218.7 | 220.0 | 190.1 | 220.0 | riding |
| 12 |  | 222.3 | 220.0 | 228.6 | 220.0 | riding |
| 15 | touching_side_by_side | 218.9 | 220.0 | 224.9 | 220.0 | riding |
| 14 | touching_side_by_side | 226.8 | 220.0 | 220.2 | 220.0 | riding |
| 16 |  | 219.1 | 220.0 | 219.6 | 220.0 | riding |
| 17 | shiny | 250.4 | 250.0 | 73.1 | 74.4 | riding |
| 19 |  | 256.7 | 250.0 | 263.1 | 250.0 | riding |
| 20 | touching_nose_to_tail | 249.3 | 250.0 | 249.6 | 250.0 | riding |
| 21 | touching_nose_to_tail | 252.4 | 250.0 | 254.1 | 250.0 | riding |
| 22 |  | 251.2 | 250.0 | 249.3 | 250.0 | riding |
| 23 | burst | 248.7 | 250.0 | 250.5 | 250.0 | riding |
| 24 | burst | 249.0 | 250.0 | 249.1 | 250.0 | riding |
| 25 | burst | 254.7 | 250.0 | 249.5 | 250.0 | riding |
| 26 | burst | 212.8 | 250.0 | 251.4 | 250.0 | slipping |

</details>

## Belt speed

| metric | value |
|---|---|
| MAE (all frames) | 0.70 mm/s |
| RMSE | 2.06 mm/s |
| 95th percentile abs error | 3.46 mm/s |
| error while running (median / mean) | 0.10% / 0.82% |
| frames reported exactly 0.0 while truly stopped | 93.4% |
| stop detection latency | 0.00s |
| restart detection latency | 0.30s |


## Performance

Processing time per frame: mean 23.0 ms, p95 34.4 ms (max sustainable ≈ 43 FPS, excluding drawing and video encoding).
