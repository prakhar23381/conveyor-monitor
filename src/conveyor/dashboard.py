"""Tiny live web dashboard (standard library only).

    python -m conveyor --source 0 --dashboard 8000     ->  http://localhost:8000

Serves one page with the three numbers (count, belt speed, per-object speeds),
the line state, a belt-speed chart and recent objects. The page polls
``/state`` (JSON) a few times per second.
"""
from __future__ import annotations

import json
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Conveyor monitor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { color-scheme: dark; --bg:#15171a; --card:#1f2226; --fg:#eceff1; --dim:#8a9299; --ok:#5ac85a; }
  body { margin:0; font-family: -apple-system, system-ui, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--fg); }
  header { padding:16px 24px; display:flex; justify-content:space-between; align-items:center; }
  h1 { font-size:18px; font-weight:600; margin:0; letter-spacing:.04em; }
  #state { padding:6px 14px; border-radius:6px; font-weight:700; color:#111; }
  main { display:grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap:16px; padding:0 24px 24px; }
  .card { background:var(--card); border-radius:10px; padding:18px 20px; }
  .label { color:var(--dim); font-size:13px; text-transform:uppercase; letter-spacing:.06em; }
  .big { font-size:56px; font-weight:700; font-variant-numeric: tabular-nums; margin-top:6px; }
  .sub { color:var(--dim); font-size:15px; font-variant-numeric: tabular-nums; }
  .wide { grid-column: 1 / -1; }
  canvas { width:100%; height:160px; }
  table { width:100%; border-collapse:collapse; font-variant-numeric: tabular-nums; }
  td, th { text-align:left; padding:6px 4px; border-bottom:1px solid #2c3035; font-size:15px; }
  th { color:var(--dim); font-weight:500; font-size:13px; }
</style></head><body>
<header><h1>CONVEYOR MONITOR</h1><span id="state">…</span></header>
<main>
  <div class="card"><div class="label">Objects passed</div><div class="big" id="count">–</div>
    <div class="sub" id="rate"></div></div>
  <div class="card"><div class="label">Belt speed</div><div class="big" id="belt">–</div>
    <div class="sub" id="beltm"></div></div>
  <div class="card"><div class="label">Last object speed</div><div class="big" id="last">–</div>
    <div class="sub" id="lastsub"></div></div>
  <div class="card wide"><div class="label">Belt speed, last 60 s (mm/s)</div><canvas id="chart"></canvas></div>
  <div class="card wide"><div class="label">Recent objects</div>
    <table><thead><tr><th>#</th><th>time</th><th>speed (mm/s)</th><th>vs belt</th><th>status</th></tr></thead>
    <tbody id="rows"></tbody></table></div>
</main>
<script>
const COL = {RUNNING:'#5ac85a', ACCELERATING:'#50c8c8', DECELERATING:'#f0aa3c', STOPPED:'#e64646',
             REVERSING:'#dc78dc', DEGRADED:'#ff8c28', STARTING:'#b4b4b4'};
function draw(hist) {
  const c = document.getElementById('chart'), r = c.getBoundingClientRect();
  c.width = r.width * devicePixelRatio; c.height = r.height * devicePixelRatio;
  const g = c.getContext('2d'); g.scale(devicePixelRatio, devicePixelRatio);
  const w = r.width, h = r.height; g.clearRect(0, 0, w, h);
  if (hist.length < 2) return;
  const t1 = hist[hist.length - 1][0], t0 = t1 - 60;
  const vmax = Math.max(100, ...hist.map(p => Math.abs(p[1]))) * 1.15;
  const neg = hist.some(p => p[1] < 0), zy = neg ? h / 2 : h - 4, s = (zy - 4) / vmax;
  g.strokeStyle = '#3a3f45'; g.beginPath(); g.moveTo(0, zy); g.lineTo(w, zy); g.stroke();
  g.strokeStyle = '#5ac85a'; g.lineWidth = 2; g.beginPath();
  hist.forEach((p, i) => { const x = (p[0] - t0) / 60 * w, y = zy - p[1] * s; i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.stroke();
}
async function tick() {
  try {
    const d = await (await fetch('state')).json();
    document.getElementById('count').textContent = d.count;
    document.getElementById('rate').textContent = d.throughput_per_min.toFixed(1) + ' per minute';
    document.getElementById('belt').textContent = d.belt_mm_s.toFixed(1);
    document.getElementById('beltm').textContent = 'mm/s  ·  ' + (d.belt_mm_s * 0.06).toFixed(2) + ' m/min  ·  confidence ' + d.belt_conf.toFixed(2);
    const st = document.getElementById('state'); st.textContent = d.state; st.style.background = COL[d.state] || '#ccc';
    const o = d.recent[d.recent.length - 1];
    document.getElementById('last').textContent = o ? o.speed.toFixed(1) : '–';
    document.getElementById('lastsub').textContent = o ? ('mm/s  ·  object #' + o.id + '  ·  ' + o.status) : '';
    document.getElementById('rows').innerHTML = d.recent.slice().reverse().map(o =>
      `<tr><td>${o.id}</td><td>${o.t.toFixed(1)} s</td><td>${o.speed.toFixed(1)}</td>` +
      `<td>${(o.slip >= 0 ? '+' : '') + o.slip.toFixed(1)}</td><td>${o.status}</td></tr>`).join('');
    draw(d.history);
  } catch (e) {}
  setTimeout(tick, 250);
}
tick();
</script></body></html>"""


class Dashboard:
    def __init__(self, port: int = 8000, host: str = "127.0.0.1"):
        self._lock = threading.Lock()
        self._state: dict = {"count": 0, "belt_mm_s": 0.0, "belt_conf": 0.0, "state": "STARTING",
                             "throughput_per_min": 0.0, "recent": [], "history": []}
        self._history: deque = deque(maxlen=3000)
        dash = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/state"):
                    with dash._lock:
                        body = json.dumps(dash._state).encode()
                    ctype = "application/json"
                else:
                    body, ctype = PAGE.encode(), "text/html; charset=utf-8"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.url = f"http://{host}:{port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def update(self, r) -> None:
        """Push one FrameResult (called from the processing loop)."""
        self._history.append((round(r.t, 2), round(r.belt.v, 1)))
        hist = [p for p in self._history if r.t - p[0] <= 60][::3]
        recent = [{"id": o["id"], "t": o["t"], "speed": o["speed"], "status": o["status"],
                   "slip": o.get("slip", 0.0)} for o in r.recent_objects]
        with self._lock:
            self._state = {"count": r.count, "belt_mm_s": r.belt.v, "belt_conf": r.belt.conf,
                           "state": r.state, "throughput_per_min": r.throughput_per_min,
                           "recent": recent, "history": hist, "t": r.t}

    def close(self) -> None:
        self.server.shutdown()
