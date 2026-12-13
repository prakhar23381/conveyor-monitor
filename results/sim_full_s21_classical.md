# Evaluation: `out/bench_after/classical/sim_full_s21` vs `/Users/PrakharSaxena/Documents/Code/Guardex AI/data/ground_truth/sim_full_s21.json`

## Counting

| final count (pred / true) | 22 / 26 |
|---|---|
| count accuracy | 84.6% |
| forward crossings TP / FP / FN | 22 / 0 / 5 |
| precision / recall / F1 | 1.000 / 0.815 / 0.898 |
| reverse crossings (pred / true) | 0 / 1 |

Missed (t, object, special): 10.46s obj4 touching_side_by_side, 39.21s obj13 belt_coloured, 44.39s obj13 belt_coloured, 52.94s obj19 , 54.00s obj21 touching_nose_to_tail

## Object speed

| measure | MAE (mm/s) | median % err | mean % err |
|---|---|---|---|
| speed at crossing (0.5 s window) | 5.0 | 0.8% | 2.2% |
| mean speed over tracked window | 2.9 | 0.4% | 1.4% |

<details><summary>per object</summary>

| gt id | special | live pred | live true | mean pred | mean true | status |
|---|---|---|---|---|---|---|
| 1 |  | 213.1 | 180.0 | 181.8 | 180.0 | pushed |
| 2 |  | 180.9 | 180.0 | 179.5 | 180.0 | riding |
| 3 |  | 220.2 | 225.1 | 187.8 | 188.7 | riding |
| 5 | touching_side_by_side | 287.0 | 295.6 | 242.0 | 242.2 | riding |
| 6 |  | 315.3 | 320.0 | 311.4 | 311.6 | riding |
| 7 | touching_nose_to_tail | 318.4 | 320.0 | 321.0 | 320.0 | riding |
| 8 | touching_nose_to_tail | 325.6 | 320.0 | 323.5 | 320.0 | riding |
| 9 |  | 320.3 | 320.0 | 319.9 | 320.0 | riding |
| 10 | slipping_can | 237.9 | 240.0 | 244.7 | 240.0 | slipping |
| 11 |  | 222.0 | 220.0 | 64.1 | 65.2 | riding |
| 27 | placed_mid_belt | 221.3 | 220.0 | 194.7 | 220.0 | riding |
| 12 |  | 222.0 | 220.0 | 221.3 | 220.0 | riding |
| 15 | touching_side_by_side | 225.0 | 250.0 | 69.8 | 70.6 | slipping |
| 14 | touching_side_by_side | 248.4 | 250.0 | 71.6 | 73.1 | riding |
| 16 |  | 246.8 | 250.0 | 249.3 | 250.0 | riding |
| 17 | shiny | 248.8 | 250.0 | 250.1 | 250.0 | riding |
| 20 | touching_nose_to_tail | 249.0 | 250.0 | 248.4 | 250.0 | riding |
| 22 |  | 258.1 | 250.0 | 249.7 | 250.0 | riding |
| 23 | burst | 248.5 | 250.0 | 249.0 | 250.0 | riding |
| 24 | burst | 250.0 | 250.0 | 249.2 | 250.0 | riding |
| 25 | burst | 251.8 | 250.0 | 249.7 | 250.0 | riding |
| 26 | burst | 249.9 | 250.0 | 266.0 | 250.0 | riding |

</details>

## Belt speed

| metric | value |
|---|---|
| MAE (all frames) | 0.70 mm/s |
| RMSE | 2.06 mm/s |
| 95th percentile abs error | 3.56 mm/s |
| error while running (median / mean) | 0.10% / 0.82% |
| frames reported exactly 0.0 while truly stopped | 93.4% |
| stop detection latency | 0.00s |
| restart detection latency | 0.30s |


## Performance

Processing time per frame: mean 26.3 ms, p95 38.7 ms (max sustainable ≈ 38 FPS, excluding drawing and video encoding).
