# Evaluation: `out/real_parcels_student` vs `data/real/ground_truth/parcels.json`

Scored window: t >= 10.0 s only (held-out part of the clip).

## Counting

| final count (pred / true) | 4 / 4 |
|---|---|
| count accuracy | 100.0% |
| forward crossings TP / FP / FN | 4 / 0 / 0 |
| precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| reverse crossings (pred / true) | 0 / 0 |


## Performance

Processing time per frame: mean 56.9 ms, p95 62.4 ms (max sustainable ≈ 18 FPS, excluding drawing and video encoding).
