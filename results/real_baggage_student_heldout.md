# Evaluation: `out/real_baggage_student` vs `data/real/ground_truth/baggage.json`

Scored window: t >= 37.0 s only (held-out part of the clip).

## Counting

| final count (pred / true) | 9 / 12 |
|---|---|
| count accuracy | 75.0% |
| forward crossings TP / FP / FN | 9 / 0 / 3 |
| precision / recall / F1 | 1.000 / 0.750 / 0.857 |
| reverse crossings (pred / true) | 0 / 0 |

Missed (t, object, special): 38.40s objNone , 47.70s objNone , 64.75s objNone 

## Performance

Processing time per frame: mean 65.4 ms, p95 80.7 ms (max sustainable ≈ 15 FPS, excluding drawing and video encoding).
