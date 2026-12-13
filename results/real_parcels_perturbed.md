# Evaluation: `out/real_parcels_perturbed` vs `data/real/ground_truth/parcels_perturbed.json`

## Counting

| final count (pred / true) | 9 / 9 |
|---|---|
| count accuracy | 100.0% |
| forward crossings TP / FP / FN | 9 / 0 / 0 |
| precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| reverse crossings (pred / true) | 0 / 0 |


## Performance

Processing time per frame: mean 128.1 ms, p95 176.0 ms (max sustainable ≈ 8 FPS, excluding drawing and video encoding).
