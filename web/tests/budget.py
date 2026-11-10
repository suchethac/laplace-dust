"""The size and speed budget of web/: measures every file the page fetches (raw and gzip -9), the files fetched on
first load, and the render times of both tabs in headless Chromium, and writes web/tests/budget.md.

Run from the repository root (needs the python playwright package with chromium):
    python3 web/tests/budget.py            # prints the table, writes web/tests/budget.md, exits 1 if over budget
"""
import gzip
import http.server
import os
import statistics
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.dirname(HERE)
KB = 1024
BUDGET = {
    "first_load_gzip_kb": 250,  # index.html + css + the JS and data of the default tab
    "later_fetch_gzip_kb": 400,  # any single fetch after that
    "first_load_files": 8,
    "fid_median_ms": 16, "fid_p95_ms": 30,  # one slider move in the Parametric model tab
    "gal_median_ms": 30, "gal_p95_ms": 50,  # one build-slider move (rebuild) in the Synthetic galaxy tab
    "first_render_ms": 500,
}
MOVES = 30


def gz(path):
    with open(path, "rb") as f:
        return len(gzip.compress(f.read(), compresslevel=9))


class Quiet(http.server.SimpleHTTPRequestHandler):
    """Serves web/ without logging each request."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB, **kwargs)

    def log_message(self, *args):
        pass


def serve():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Quiet)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/"


SLIDE_JS = """async ([selector, values]) => {
  // move a slider through the values, one per frame, and return the render times it caused
  const el = document.querySelector(selector);
  window.__perf.fid = []; window.__perf.gal = [];
  for (const v of values) {
    el.value = v;
    el.dispatchEvent(new Event('input'));
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
  }
  return window.__perf;
}"""

IDLE_JS = """async () => {
  // count animation frames requested in one idle second (should be none)
  let n = 0;
  const raf = window.requestAnimationFrame;
  window.requestAnimationFrame = (f) => { n += 1; return raf(f); };
  await new Promise((r) => setTimeout(r, 1000));
  window.requestAnimationFrame = raf;
  return n;
}"""


def timings(url):
    from playwright.sync_api import sync_playwright

    out = {}
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 900})
        fetched = []
        page.on("requestfinished", lambda r: fetched.append(r.url.replace(url, "")))
        page.goto(url)
        page.wait_for_function("window.__perf && window.__perf.firstRender !== undefined")
        page.wait_for_timeout(500)
        out["first_load_files"] = sorted(set(fetched))
        out["first_render_ms"] = page.evaluate("window.__perf.firstRender")
        out["idle_frames_fid"] = page.evaluate(IDLE_JS)
        values = [0.3 + 2.4 * i / (MOVES - 1) for i in range(MOVES)]  # the diffuse mean column, all distinct: every panel recomputes
        out["fid"] = page.evaluate(SLIDE_JS, ["#in-d-mean", values])["fid"]
        page.click("#t-gal")
        page.wait_for_function("document.querySelector('#gro-gal').textContent.length > 0")
        page.wait_for_timeout(300)
        out["later_files"] = sorted(set(fetched) - set(out["first_load_files"]))
        values = [0.2 + 1.2 * i / (MOVES - 1) for i in range(MOVES)]  # the dust clumpiness, all distinct: the columns are rebuilt
        out["gal"] = page.evaluate(SLIDE_JS, ["#gb-in-s", values])["gal"]
        out["idle_frames_gal"] = page.evaluate(IDLE_JS)
        browser.close()
    return out


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def main():
    server, url = serve()
    t = timings(url)
    server.shutdown()
    rows, first, problems = [], 0, []
    names = sorted(set(t["first_load_files"] + t["later_files"]) - {""}) + [""]
    for name in names:
        path = os.path.join(WEB, name or "index.html")
        raw, z = os.path.getsize(path), gz(path)
        when = "first" if name in t["first_load_files"] else "later"
        rows.append((name or "index.html", raw, z, when))
        if when == "first":
            first += z
        elif z > BUDGET["later_fetch_gzip_kb"] * KB:
            problems.append(f"{name}: {z / KB:.0f} KB gzip, over {BUDGET['later_fetch_gzip_kb']} KB")
    n_first = len(t["first_load_files"])
    stats = {tab: (statistics.median(t[tab]), pct(t[tab], 0.95)) for tab in ("fid", "gal")}
    checks = [
        (f"first load {first / KB:.0f} KB gzip", first <= BUDGET["first_load_gzip_kb"] * KB),
        (f"first load {n_first} files", n_first <= BUDGET["first_load_files"]),
        (f"first render {t['first_render_ms']:.0f} ms", t["first_render_ms"] <= BUDGET["first_render_ms"]),
        (f"Parametric model slider: median {stats['fid'][0]:.1f} ms, 95th percentile {stats['fid'][1]:.1f} ms",
         stats["fid"][0] <= BUDGET["fid_median_ms"] and stats["fid"][1] <= BUDGET["fid_p95_ms"]),
        (f"Synthetic galaxy rebuild: median {stats['gal'][0]:.1f} ms, 95th percentile {stats['gal'][1]:.1f} ms",
         stats["gal"][0] <= BUDGET["gal_median_ms"] and stats["gal"][1] <= BUDGET["gal_p95_ms"]),
        (f"idle animation frames per second: {t['idle_frames_fid']} and {t['idle_frames_gal']}", t["idle_frames_fid"] + t["idle_frames_gal"] == 0),
    ] + [(p, False) for p in problems]
    lines = ["# Size and speed budget of web/", "",
             "Measured by `python3 web/tests/budget.py` (headless Chromium on the author's machine, 1440 x 900).", "",
             "| file | raw [KB] | gzip -9 [KB] | fetched |", "|---|---:|---:|---|"]
    lines += [f"| {n} | {r / KB:.1f} | {z / KB:.1f} | {w} |" for n, r, z, w in rows]
    lines += ["", "| check | budget | result |", "|---|---|---|"]
    budgets = [f"<= {BUDGET['first_load_gzip_kb']} KB", f"<= {BUDGET['first_load_files']}", f"<= {BUDGET['first_render_ms']} ms",
               f"median <= {BUDGET['fid_median_ms']} ms, p95 <= {BUDGET['fid_p95_ms']} ms",
               f"median <= {BUDGET['gal_median_ms']} ms, p95 <= {BUDGET['gal_p95_ms']} ms", "0"] + [""] * len(problems)
    lines += [f"| {c} | {b} | {'ok' if ok else 'OVER'} |" for (c, ok), b in zip(checks, budgets)]
    lines += ["", f"Any later single fetch: <= {BUDGET['later_fetch_gzip_kb']} KB gzip. Slider timings are the render time of "
              f"{MOVES} moves (compute and redraw, from the debug hook window.__perf)."]
    with open(os.path.join(HERE, "budget.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if all(ok for _, ok in checks) else 1)


if __name__ == "__main__":
    main()
