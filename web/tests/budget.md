# Size and speed budget of web/

Measured by `python3 web/tests/budget.py` (headless Chromium on the author's machine, 1440 x 900).

| file | raw [KB] | gzip -9 [KB] | fetched |
|---|---:|---:|---|
| app.js | 4.9 | 2.1 | first |
| core.js | 47.4 | 16.0 | first |
| data.json | 373.4 | 121.6 | first |
| galaxy.js | 23.8 | 8.1 | later |
| galaxy.json | 536.9 | 344.9 | later |
| galaxy_core.js | 6.7 | 2.7 | later |
| parametric.js | 25.5 | 8.3 | first |
| style.css | 20.0 | 5.4 | first |
| ui.js | 23.3 | 8.8 | first |
| index.html | 20.7 | 5.3 | first |

| check | budget | result |
|---|---|---|
| first load 167 KB gzip | <= 250 KB | ok |
| first load 7 files | <= 8 | ok |
| first render 70 ms | <= 500 ms | ok |
| Parametric model slider: median 3.9 ms, 95th percentile 4.5 ms | median <= 16 ms, p95 <= 30 ms | ok |
| Synthetic galaxy rebuild: median 10.9 ms, 95th percentile 15.1 ms | median <= 30 ms, p95 <= 50 ms | ok |
| idle animation frames per second: 0 and 0 | 0 | ok |

Any later single fetch: <= 400 KB gzip. Slider timings are the render time of 30 moves (compute and redraw, from the debug hook window.__perf).
