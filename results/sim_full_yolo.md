# Evaluation: `out/bench/yolo/sim_full` vs `/Users/PrakharSaxena/Documents/Code/Guardex AI/data/ground_truth/sim_full.json`

## Counting

| final count (pred / true) | 26 / 26 |
|---|---|
| count accuracy | 100.0% |
| forward crossings TP / FP / FN | 26 / 0 / 0 |
| precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| reverse crossings (pred / true) | 0 / 0 |


## Object speed

| measure | MAE (mm/s) | median % err | mean % err |
|---|---|---|---|
| speed at crossing (0.5 s window) | 2.6 | 0.7% | 1.1% |
| mean speed over tracked window | 1.7 | 0.3% | 0.7% |

<details><summary>per object</summary>

| gt id | special | live pred | live true | mean pred | mean true | status |
|---|---|---|---|---|---|---|
| 1 |  | 176.3 | 180.0 | 179.4 | 180.0 | riding |
| 2 |  | 180.5 | 180.0 | 180.3 | 180.0 | riding |
| 3 |  | 219.6 | 225.2 | 189.4 | 189.6 | riding |
| 5 | touching_side_by_side | 281.5 | 288.3 | 237.6 | 236.0 | riding |
| 4 | touching_side_by_side | 287.4 | 287.3 | 235.7 | 235.2 | riding |
| 6 |  | 321.7 | 320.0 | 305.9 | 305.5 | riding |
| 7 | touching_nose_to_tail | 317.5 | 320.0 | 321.6 | 320.0 | riding |
| 8 | touching_nose_to_tail | 330.0 | 320.0 | 341.8 | 320.0 | riding |
| 9 |  | 317.8 | 320.0 | 318.0 | 320.0 | riding |
| 10 | slipping_can | 239.6 | 240.0 | 239.9 | 240.0 | slipping |
| 11 |  | 118.6 | 113.0 | 227.5 | 226.6 | riding |
| 28 | placed_mid_belt | 218.7 | 220.0 | 219.6 | 220.0 | riding |
| 12 |  | 219.4 | 220.0 | 219.0 | 220.0 | riding |
| 13 | belt_coloured | 226.9 | 220.0 | 219.4 | 220.0 | riding |
| 15 | touching_side_by_side | 219.4 | 220.0 | 223.0 | 220.0 | riding |
| 14 | touching_side_by_side | 220.8 | 220.0 | 219.3 | 220.0 | riding |
| 16 |  | 220.3 | 220.0 | 220.0 | 220.0 | riding |
| 17 | shiny | 250.6 | 250.0 | 74.0 | 75.1 | riding |
| 19 |  | 247.1 | 250.0 | 249.4 | 250.0 | riding |
| 20 | touching_nose_to_tail | 250.4 | 250.0 | 251.0 | 250.0 | riding |
| 21 | touching_nose_to_tail | 250.1 | 250.0 | 250.7 | 250.0 | riding |
| 22 |  | 252.0 | 250.0 | 250.7 | 250.0 | riding |
| 23 | burst | 252.1 | 250.0 | 250.5 | 250.0 | riding |
| 24 | burst | 247.6 | 250.0 | 250.3 | 250.0 | riding |
| 25 | burst | 248.4 | 250.0 | 251.2 | 250.0 | riding |
| 26 | burst | 255.6 | 250.0 | 247.7 | 250.0 | riding |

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

Processing time per frame: mean 40.1 ms, p95 41.7 ms (max sustainable ≈ 25 FPS, excluding drawing and video encoding).
