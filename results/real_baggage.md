# Evaluation: `out/real_baggage` vs `data/real/ground_truth/baggage.json`

## Counting

| final count (pred / true) | 21 / 21 |
|---|---|
| count accuracy | 100.0% |
| forward crossings TP / FP / FN | 21 / 0 / 0 |
| precision / recall / F1 | 1.000 / 1.000 / 1.000 |
| reverse crossings (pred / true) | 0 / 0 |


## Performance

Processing time per frame: mean 168.0 ms, p95 257.5 ms (max sustainable ≈ 6 FPS, excluding drawing and video encoding).
