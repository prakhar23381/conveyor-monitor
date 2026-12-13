# Evaluation: `out/real_parcels` vs `data/real/ground_truth/parcels.json`

## Counting

| final count (pred / true) | 9 / 9 |
|---|---|
| count accuracy | 100.0% |
| forward crossings TP / FP / FN | 9 / 0 / 0 |
| precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| reverse crossings (pred / true) | 0 / 0 |


## Performance

Processing time per frame: mean 114.0 ms, p95 148.8 ms (max sustainable ≈ 9 FPS, excluding drawing and video encoding).
