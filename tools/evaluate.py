#!/usr/bin/env python
"""Compare a run's logs with ground truth and write a report.

    python tools/evaluate.py --run out/sim_full --gt data/ground_truth/sim_full.json

Ground truth JSON (written by tools/simulate.py or tools/annotate_gt.py):
  crossings: [{t, direction(+1/-1), object_id?}]   required
  final_count                                       required
  belt: {t: [...], v_mm_s: [...]}                    optional (belt-speed metrics)
  objects: [{first_cross_t, speed_at_cross_mm_s, mean_speed_visible_mm_s}]  optional
  stops: [[t_start, t_end]]                          optional (stop latency)
A crossing may carry ``tol_s`` (e.g. it happened while a person hid the object, so a
count when the object reappears is still correct) to widen its matching window.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_run(run_dir: Path):
    events = [json.loads(l) for l in open(run_dir / "events.jsonl") if l.strip()]
    with open(run_dir / "timeseries.csv") as f:
        rows = list(csv.DictReader(f))
    ts = {k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
          for k in ("t", "belt_mm_s", "belt_conf", "count", "proc_ms")}
    ts["state"] = np.array([r["state"] for r in rows])
    return events, ts


def match_times(pred: list[float], truth: list[float], tol: float, belt_D=None, dist_tol: float = 80.0,
                truth_tols: list[float] | None = None):
    """Greedy one-to-one matching of count events to true crossings.

    Two events match if they are within ``tol`` seconds, or (when the true belt
    odometry ``belt_D(t)`` is known) within ``dist_tol`` mm of *belt travel*:
    an object that stops on the line is counted when the belt restarts, seconds
    later in time but at the same belt position.
    Returns (pairs, unmatched_pred, unmatched_truth).
    """
    pairs, used = [], set()
    for i, tp in sorted(enumerate(pred), key=lambda x: x[1]):
        best, bj = None, None
        for j, tt in enumerate(truth):
            if j in used:
                continue
            d = abs(tp - tt)
            ok = d <= (truth_tols[j] if truth_tols else tol)
            if not ok and belt_D is not None:
                ok = abs(belt_D(tp) - belt_D(tt)) <= dist_tol and d <= 15.0
            if ok and (best is None or d < best):
                best, bj = d, j
        if bj is not None:
            used.add(bj)
            pairs.append((i, bj))
    mp = {i for i, _ in pairs}
    return pairs, [i for i in range(len(pred)) if i not in mp], [j for j in range(len(truth)) if j not in used]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--tol", type=float, default=1.0, help="time tolerance for matching counts (s)")
    ap.add_argument("--report", default=None, help="markdown report path (default: <run>/report.md)")
    ap.add_argument("--plot", action="store_true", help="also save belt-speed plot (needs matplotlib)")
    ap.add_argument("--t-min", type=float, default=None,
                    help="score only crossings / counts at or after this time (e.g. a held-out second half)")
    args = ap.parse_args()

    run = Path(args.run)
    gt = json.load(open(args.gt))
    events, ts = load_run(run)
    lines = [f"# Evaluation: `{run}` vs `{args.gt}`", ""]
    metrics: dict = {}

    # ------------------------------------------------------------ counting
    pred_fwd = [e for e in events if e["event"] in ("count", "fallback")]
    pred_rev = [e for e in events if e["event"] == "reverse"]
    true_fwd = [c for c in gt["crossings"] if c["direction"] == 1]
    true_rev = [c for c in gt["crossings"] if c["direction"] == -1]
    belt_D = None
    if gt.get("belt") and gt["belt"].get("D_mm"):
        _bt, _bD = np.array(gt["belt"]["t"]), np.array(gt["belt"]["D_mm"])
        belt_D = lambda t: float(np.interp(t, _bt, _bD))
    if args.t_min is not None:
        # held-out window: truth from t_min on; predictions a little earlier may still match it
        true_fwd = [c for c in true_fwd if c["t"] >= args.t_min]
        true_rev = [c for c in true_rev if c["t"] >= args.t_min]
        pred_fwd = [e for e in pred_fwd if e["t"] >= args.t_min - args.tol]
        pred_rev = [e for e in pred_rev if e["t"] >= args.t_min]
    pairs, fp, fn = match_times([e["t"] for e in pred_fwd], [c["t"] for c in true_fwd], args.tol, belt_D,
                                truth_tols=[float(c.get("tol_s", args.tol)) for c in true_fwd])
    final_pred = int(ts["count"][-1]) if len(ts["count"]) else 0
    if args.t_min is not None:
        fp = [i for i in fp if pred_fwd[i]["t"] >= args.t_min]
        matched = {i for i, _ in pairs}
        pred_fwd = [e for i, e in enumerate(pred_fwd) if i in matched or e["t"] >= args.t_min]
        final_pred = len(pred_fwd) - len(pred_rev)
        gt = dict(gt, final_count=len(true_fwd) - len(true_rev))
        lines.append(f"Scored window: t >= {args.t_min} s only (held-out part of the clip).")
        lines.append("")
    tp = len(pairs)
    prec = tp / max(1, len(pred_fwd))
    rec = tp / max(1, len(true_fwd))
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    metrics.update(final_count_pred=final_pred, final_count_true=gt["final_count"],
                   count_abs_error=abs(final_pred - gt["final_count"]),
                   count_accuracy=1 - abs(final_pred - gt["final_count"]) / max(1, gt["final_count"]),
                   forward_tp=tp, forward_fp=len(fp), forward_fn=len(fn), precision=prec, recall=rec, f1=f1,
                   reverse_pred=len(pred_rev), reverse_true=len(true_rev))
    lines += ["## Counting", "",
              f"| final count (pred / true) | {final_pred} / {gt['final_count']} |", "|---|---|",
              f"| count accuracy | {metrics['count_accuracy'] * 100:.1f}% |",
              f"| forward crossings TP / FP / FN | {tp} / {len(fp)} / {len(fn)} |",
              f"| precision / recall / F1 | {prec:.3f} / {rec:.3f} / {f1:.3f} |",
              f"| reverse crossings (pred / true) | {len(pred_rev)} / {len(true_rev)} |", ""]
    if fp:
        lines.append("False positives (t, track): " + ", ".join(f"{pred_fwd[i]['t']:.2f}s #{pred_fwd[i]['track_id']}" for i in fp))
    if fn:
        obj = {o["id"]: o for o in gt.get("objects", [])}
        lines.append("Missed (t, object, special): " + ", ".join(
            f"{true_fwd[j]['t']:.2f}s obj{true_fwd[j].get('object_id')} {obj.get(true_fwd[j].get('object_id'), {}).get('special', '')}"
            for j in fn))
    lines.append("")

    # ------------------------------------------------------------ object speed
    if gt.get("objects"):
        by_t = {round(o["first_cross_t"], 4): o for o in gt["objects"] if o.get("first_cross_t") is not None}
        belt_t = np.array(gt["belt"]["t"]) if gt.get("belt") and gt["belt"].get("D_mm") else None
        belt_D = np.array(gt["belt"]["D_mm"]) if belt_t is not None else None
        errs_live, errs_mean = [], []
        rows = []
        for i, j in pairs:
            e = pred_fwd[i]
            o = by_t.get(round(true_fwd[j]["t"], 4))
            if not o:
                continue
            if o.get("speed_at_cross_mm_s") is not None and e.get("speed_live_mm_s") is not None:
                errs_live.append((e["speed_live_mm_s"], o["speed_at_cross_mm_s"]))
            # true mean speed over the same window the tracker observed: [t_first, t_count]
            true_mean = o.get("mean_speed_visible_mm_s")
            if belt_D is not None and e.get("t_first") is not None and o.get("ride") is not None \
                    and e["t"] - e["t_first"] > 0.2:
                D0, D1 = np.interp([e["t_first"], e["t"]], belt_t, belt_D)
                true_mean = o["ride"] * (D1 - D0) / (e["t"] - e["t_first"])
            if true_mean is not None and e.get("speed_mm_s") is not None:
                errs_mean.append((e["speed_mm_s"], true_mean))
            rows.append((o["id"], o.get("special", ""), e.get("speed_live_mm_s"), o.get("speed_at_cross_mm_s"),
                         e.get("speed_mm_s"), true_mean, e.get("status")))

        def stats(pairs_):
            if not pairs_:
                return None
            p, t = np.array(pairs_).T
            ae = np.abs(p - t)
            pct = ae / np.maximum(np.abs(t), 1e-6) * 100
            return float(ae.mean()), float(np.median(pct)), float(pct.mean())

        sl, sm = stats(errs_live), stats(errs_mean)
        lines += ["## Object speed", "", "| measure | MAE (mm/s) | median % err | mean % err |", "|---|---|---|---|"]
        if sl:
            lines.append(f"| speed at crossing (0.5 s window) | {sl[0]:.1f} | {sl[1]:.1f}% | {sl[2]:.1f}% |")
            metrics.update(obj_speed_live_mae=sl[0], obj_speed_live_median_pct=sl[1])
        if sm:
            lines.append(f"| mean speed over tracked window | {sm[0]:.1f} | {sm[1]:.1f}% | {sm[2]:.1f}% |")
            metrics.update(obj_speed_mean_mae=sm[0], obj_speed_mean_median_pct=sm[1])
        lines += ["", "<details><summary>per object</summary>", "",
                  "| gt id | special | live pred | live true | mean pred | mean true | status |",
                  "|---|---|---|---|---|---|---|"]
        f = lambda v: "" if v is None else f"{v:.1f}"
        for r in rows:
            lines.append(f"| {r[0]} | {r[1]} | {f(r[2])} | {f(r[3])} | {f(r[4])} | {f(r[5])} | {r[6]} |")
        lines += ["", "</details>", ""]

    # ------------------------------------------------------------ belt speed
    if gt.get("belt"):
        gt_t = np.array(gt["belt"]["t"])
        gt_v = np.array(gt["belt"]["v_mm_s"])
        tv = np.interp(ts["t"], gt_t, gt_v)
        pv = ts["belt_mm_s"]
        ok = ~np.isnan(pv) & (ts["t"] > 0.5)
        err = np.abs(pv - tv)[ok]
        running = ok & (np.abs(tv) > 20)
        pct = (np.abs(pv - tv) / np.maximum(np.abs(tv), 1e-6) * 100)[running]
        stopped = ok & (np.abs(tv) < 1e-6)
        metrics.update(belt_mae=float(err.mean()), belt_rmse=float(np.sqrt((err ** 2).mean())),
                       belt_running_median_pct=float(np.median(pct)) if pct.size else None,
                       belt_running_mean_pct=float(pct.mean()) if pct.size else None,
                       belt_p95_abs=float(np.percentile(err, 95)))
        lines += ["## Belt speed", "", "| metric | value |", "|---|---|",
                  f"| MAE (all frames) | {metrics['belt_mae']:.2f} mm/s |",
                  f"| RMSE | {metrics['belt_rmse']:.2f} mm/s |",
                  f"| 95th percentile abs error | {metrics['belt_p95_abs']:.2f} mm/s |"]
        if pct.size:
            lines.append(f"| error while running (median / mean) | {np.median(pct):.2f}% / {pct.mean():.2f}% |")
        if stopped.any():
            frac_zero = float(np.mean(pv[stopped] == 0.0))
            lines.append(f"| frames reported exactly 0.0 while truly stopped | {frac_zero * 100:.1f}% |")
            metrics["belt_zero_when_stopped"] = frac_zero
        lat = []
        for s0, s1 in gt.get("stops", []):
            if s1 - s0 < 0.5:          # momentary zero crossing (e.g. reversal), not a stop
                continue
            after = np.where((ts["t"] >= s0) & (ts["state"] == "STOPPED"))[0]
            if after.size:
                lat.append(float(ts["t"][after[0]] - s0))
            restart = np.where((ts["t"] >= s1) & (ts["state"] != "STOPPED"))[0]
            if restart.size:
                lat.append(None)
                metrics.setdefault("restart_latency_s", []).append(float(ts["t"][restart[0]] - s1))
        stop_lat = [x for x in lat if x is not None]
        if stop_lat:
            metrics["stop_latency_s"] = stop_lat
            lines.append(f"| stop detection latency | {', '.join(f'{x:.2f}s' for x in stop_lat)} |")
        if metrics.get("restart_latency_s"):
            lines.append(f"| restart detection latency | {', '.join(f'{x:.2f}s' for x in metrics['restart_latency_s'])} |")
        lines.append("")

        if args.plot:
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
                ax[0].plot(gt_t, gt_v, label="true", color="#888", lw=2)
                ax[0].plot(ts["t"], pv, label="estimated", color="#1f77b4", lw=1)
                ax[0].set_ylabel("belt speed (mm/s)")
                ax[0].legend()
                for e in pred_fwd:
                    ax[0].axvline(e["t"], color="#f5a623", lw=0.5, alpha=0.6)
                ax[1].plot(ts["t"], ts["belt_conf"], color="#2ca02c", lw=1)
                ax[1].set_ylabel("confidence")
                ax[1].set_xlabel("time (s)")
                fig.tight_layout()
                fig.savefig(run / "belt_speed.png", dpi=110)
                lines += ["![belt speed](belt_speed.png)", ""]
            except ImportError:
                pass

    # ------------------------------------------------------------ performance
    pm = ts["proc_ms"][~np.isnan(ts["proc_ms"])]
    if pm.size:
        metrics.update(proc_ms_mean=float(pm.mean()), proc_ms_p95=float(np.percentile(pm, 95)),
                       max_fps=float(1000.0 / pm.mean()))
        lines += ["## Performance", "", f"Processing time per frame: mean {pm.mean():.1f} ms, "
                  f"p95 {np.percentile(pm, 95):.1f} ms (max sustainable ≈ {1000 / pm.mean():.0f} FPS, "
                  "excluding drawing and video encoding).", ""]

    report = Path(args.report) if args.report else run / "report.md"
    report.write_text("\n".join(lines))
    with open(run / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
