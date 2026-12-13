# Evaluation: `out/bench/yolo/sim_full_s21` vs `/Users/PrakharSaxena/Documents/Code/Guardex AI/data/ground_truth/sim_full_s21.json`

## Counting

| final count (pred / true) | 26 / 26 |
|---|---|
| count accuracy | 100.0% |
| forward crossings TP / FP / FN | 27 / 0 / 0 |
| precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| reverse crossings (pred / true) | 1 / 1 |


## Object speed

| measure | MAE (mm/s) | median % err | mean % err |
|---|---|---|---|
| speed at crossing (0.5 s window) | 4.5 | 0.8% | 1.8% |
| mean speed over tracked window | 1.8 | 0.7% | 1.0% |

<details><summary>per object</summary>

| gt id | special | live pred | live true | mean pred | mean true | status |
|---|---|---|---|---|---|---|
| 1 |  | 180.1 | 180.0 | 181.8 | 180.0 | riding |
| 2 |  | 181.7 | 180.0 | 180.2 | 180.0 | riding |
| 3 |  | 217.0 | 225.1 | 187.7 | 188.6 | riding |
| 5 | touching_side_by_side | 281.4 | 295.6 | 244.1 | 242.2 | riding |
| 4 | touching_side_by_side | 286.8 | 295.0 | 242.9 | 243.0 | riding |
| 6 |  | 312.6 | 320.0 | 317.3 | 315.2 | riding |
| 7 | touching_nose_to_tail | 315.5 | 320.0 | 317.9 | 320.0 | riding |
| 8 | touching_nose_to_tail | 326.6 | 320.0 | 324.4 | 320.0 | riding |
| 9 |  | 320.5 | 320.0 | 321.1 | 320.0 | riding |
| 10 | slipping_can | 238.4 | 240.0 | 239.6 | 240.0 | slipping |
| 11 |  | 219.3 | 220.0 | 64.7 | 66.3 | riding |
| 27 | placed_mid_belt | 219.6 | 220.0 | 222.2 | 220.0 | riding |
| 12 |  | 222.0 | 220.0 | 219.2 | 220.0 | riding |
| 13 | belt_coloured | 248.8 | 220.0 | 226.4 | 220.0 | pushed |
| 15 | touching_side_by_side | 240.6 | 250.0 | 70.2 | 74.4 | riding |
| 14 | touching_side_by_side | 250.4 | 250.0 | 71.6 | 73.1 | riding |
| 16 |  | 251.8 | 250.0 | 250.8 | 250.0 | riding |
| 17 | shiny | 251.5 | 250.0 | 250.5 | 250.0 | riding |
| 19 |  | 254.6 | 250.0 | 252.0 | 250.0 | riding |
| 20 | touching_nose_to_tail | 250.8 | 250.0 | 252.2 | 250.0 | riding |
| 21 | touching_nose_to_tail | 252.6 | 250.0 | 254.8 | 250.0 | riding |
| 22 |  | 251.0 | 250.0 | 247.2 | 250.0 | riding |
| 23 | burst | 248.6 | 250.0 | 249.8 | 250.0 | riding |
| 24 | burst | 250.8 | 250.0 | 250.3 | 250.0 | riding |
| 25 | burst | 256.4 | 250.0 | 249.0 | 250.0 | riding |
| 26 | burst | 250.9 | 250.0 | 250.6 | 250.0 | riding |

</details>

## Belt speed

| metric | value |
|---|---|
| MAE (all frames) | 0.70 mm/s |
| RMSE | 2.07 mm/s |
| 95th percentile abs error | 3.51 mm/s |
| error while running (median / mean) | 0.10% / 0.82% |
| frames reported exactly 0.0 while truly stopped | 93.4% |
| stop detection latency | 0.00s |
| restart detection latency | 0.30s |


## Performance

Processing time per frame: mean 39.6 ms, p95 41.6 ms (max sustainable ≈ 25 FPS, excluding drawing and video encoding).
