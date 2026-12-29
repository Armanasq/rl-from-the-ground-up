// The interactive parts of chapter 14. Nothing is loaded: the curves and the small network are computed here.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a", relu = z => Math.max(z, 0);

// ------------------------------------------------------------------ 1. three bends
export function bendsGame(random = Math.random) {
  const at = [...Array(101)].map((_, i) => i / 100), GOAL = 0.05;
  let secret, open, moves;
  const value = (s, x) => s.a[0] * relu(x) + s.a[1] * relu(x - s.c[0]) + s.a[2] * relu(x - s.c[1]);
  const pick = list => list[Math.floor(random() * list.length)];
  const said = el("p", {class: "big", "aria-live": "polite"}), answer = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 230", role: "img", "aria-label": "The curve to copy and the sum of the three units; the largest gap is given in the text"});
  const changed = () => { moves += 1; render(); };
  const a1 = slider("Slope of unit 1", -6, 6, 0.5, 0, changed), c2 = slider("Unit 2 starts at", 0.05, 0.95, 0.05, 0.3, changed), a2 = slider("Slope of unit 2", -12, 12, 0.5, 0, changed), c3 = slider("Unit 3 starts at", 0.05, 0.95, 0.05, 0.7, changed), a3 = slider("Slope of unit 3", -12, 12, 0.5, 0, changed);
  const mine = () => ({a: [a1.value, a2.value, a3.value], c: [c2.value, c3.value]});
  function start() {
    const s = [pick([1, 1.5, 2, 2.5, 3]) * pick([-1, 1]), 0, 0];
    s[1] = -Math.sign(s[0]) * pick([5, 5.5, 6, 6.5]); s[2] = Math.sign(s[0]) * pick([5, 6, 7, 8]);
    secret = {a: s, c: [pick([0.2, 0.25, 0.3, 0.35, 0.4]), pick([0.55, 0.6, 0.65, 0.7, 0.75])]};
    open = false; moves = 0; node.secret = secret;                 // read by the browser test
    a1.set({value: 0}); a2.set({value: 0}); a3.set({value: 0}); c2.set({value: 0.5}); c3.set({value: 0.5});
    render();
  }
  const show = button("Show the answer", () => { open = true; a1.set({value: secret.a[0]}); a2.set({value: secret.a[1]}); a3.set({value: secret.a[2]}); c2.set({value: secret.c[0]}); c3.set({value: secret.c[1]}); render(); });
  function render() {
    const s = mine(), gap = Math.max(...at.map(x => Math.abs(value(s, x) - value(secret, x)))), done = gap < GOAL;
    const all = at.flatMap(x => [value(s, x), value(secret, x)]), top = Math.min(4, Math.max(0.5, ...all)), low = Math.max(-4, Math.min(-0.5, ...all));
    const X = x => 20 + 400 * x, Y = v => 25 + 180 * (top - Math.max(low, Math.min(top, v))) / (top - low), path = f => at.map((x, i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(f(x)).toFixed(1)}`).join("");
    chart.replaceChildren(line(20, Y(0), 420, Y(0), {"stroke-opacity": 0.4}), label(20, 14, "curve to copy", {style: `fill: ${BLUE}`}), label(125, 14, "your sum", {style: `fill: ${ORANGE}`}),
      ...[0, ...s.c].map((c, i) => svg("path", {d: path(x => s.a[i] * relu(x - c)), fill: "none", stroke: GREY, "stroke-dasharray": "3 4"})),
      svg("path", {d: path(x => value(secret, x)), fill: "none", stroke: BLUE, "stroke-width": 2}), svg("path", {d: path(x => value(s, x)), fill: "none", stroke: ORANGE, "stroke-width": 2.5}),
      ...s.c.map(c => svg("circle", {cx: X(c), cy: Y(value(s, c)), r: 4, fill: ORANGE})), label(20, 224, "position 0"), label(420, 224, "position 1", {"text-anchor": "end"}));
    said.textContent = open ? "This is the answer. Your sum lies on the curve." : done ? `Copied. The largest gap is ${num(gap)}, after ${count(moves, "change")}.` : `Largest gap ${num(gap)}. Goal: below ${GOAL} everywhere.`;
    answer.textContent = `Your sum: ${num(s.a[0])} · relu(x) ${s.a[1] < 0 ? "−" : "+"} ${num(Math.abs(s.a[1]))} · relu(x − ${num(s.c[0])}) ${s.a[2] < 0 ? "−" : "+"} ${num(Math.abs(s.a[2]))} · relu(x − ${num(s.c[1])})`;
    show.disabled = open;
  }
  const node = frame("Game: copy a curve with three bends", said, chart, el("div", {class: "cb-controls"}, a1.node), el("div", {class: "cb-controls"}, c2.node, a2.node), el("div", {class: "cb-controls"}, c3.node, a3.node), answer, el("div", {class: "cb-controls"}, button("New curve", start), show));
  start();
  return node;
}

// ------------------------------------------------------------------ 2. forward and backward through a small graph
export function backwards() {
  let step;
  const x = 2, t = 1, said = el("p", {class: "big", "aria-live": "polite"}), nudged = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 170", role: "img", "aria-label": "The computation as a chain of five boxes; the numbers are given in the text"});
  const start = () => { step = 0; nudged.textContent = ""; render(); };
  const w1 = slider("w₁", -1, 1, 0.1, 0.5, start), w2 = slider("w₂", -3, 3, 0.5, 3, start);
  const run = (a, b) => { const z = a * x, h = relu(z), y = b * h, e = y - t; return {z, h, y, e, L: e * e}; };
  const next = button("Next step", () => { step += 1; render(); });
  const nudge = button("Test it: add 0.001 to w₁", () => { const d = (run(w1.value + 0.001, w2.value).L - run(w1.value, w2.value).L) / 0.001; nudged.textContent = `The loss changes by ${num(d, 1)} per unit of w₁.`; });
  function render() {
    const v = run(w1.value, w2.value), gL = 1, gy = 2 * v.e, gh = gy * w2.value, gz = v.z > 0 ? gh : 0, g1 = gz * x, g2 = gy * v.h;
    const names = ["w₁ · x", "relu", "w₂ · h", "(y − t)²"], values = [v.z, v.h, v.y, v.L], slopes = [gz, gh, gy, gL];
    const words = [`x is 2, the target t is 1. Nothing is computed yet.`, `Forward: w₁ · x = ${num(w1.value)} · 2 = ${num(v.z)}.`, `Forward: relu(${num(v.z)}) = ${num(v.h)}.`, `Forward: y = w₂ · h = ${num(w2.value)} · ${num(v.h)} = ${num(v.y)}.`, `Forward: the loss is (${num(v.y)} − 1)² = ${num(v.L)}.`,
      `Backward: the loss grows by 2 · (y − t) = ${num(gy)} per unit of y.`, `Backward: y grows by h per unit of w₂, so the slope of w₂ is ${num(gy)} · ${num(v.h)} = ${num(g2)}. For h it is ${num(gy)} · w₂ = ${num(gh)}.`,
      v.z > 0 ? `Backward: relu passes the slope on, because its input is positive: ${num(gz)}.` : `Backward: the input of relu is not positive, so its slope is 0. Nothing behind it learns.`, `Backward: the slope of w₁ is ${num(gz)} · x = ${num(g1)}. Done.`];
    const X = i => 20 + 108 * i;
    chart.replaceChildren(...names.flatMap((name, i) => {
      const parts = [svg("rect", {x: X(i), y: 55, width: 80, height: 40, fill: "none", stroke: "currentColor", rx: 3}), label(X(i) + 40, 80, name, {"text-anchor": "middle"})];
      if (i < 3) parts.push(line(X(i) + 80, 75, X(i + 1), 75));
      if (step > i) parts.push(label(X(i) + 40, 42, num(values[i]), {"text-anchor": "middle", style: `fill: ${BLUE}`}));
      if (step > 7 - i || (step >= 4 && i === 3)) parts.push(label(X(i) + 40, 118, num(slopes[i]), {"text-anchor": "middle", style: `fill: ${ORANGE}`}));
      return parts;
    }), label(20, 18, "values, forward", {style: `fill: ${BLUE}`}), label(20, 142, "slopes of the loss, backward", {style: `fill: ${ORANGE}`}), ...(step >= 6 ? [label(276, 164, `slope of w₂: ${num(g2)}`, {"text-anchor": "middle"})] : []), ...(step >= 8 ? [label(60, 164, `slope of w₁: ${num(g1)}`, {"text-anchor": "middle"})] : []));
    said.textContent = words[step];
    next.disabled = step === 8; nudge.disabled = step < 8;
  }
  const node = frame("Forward and backward, one step at a time", el("div", {class: "cb-controls"}, w1.node, w2.node), chart, said, el("div", {class: "cb-controls"}, next, button("Start again", start), nudge), nudged);
  start();
  return node;
}

// ------------------------------------------------------------------ 3. a network that forgets
export function forgetting(random = Math.random) {
  const K = 32, N = 200, xs = [...Array(N)].map((_, i) => i / (N - 1)), dust = x => 0.5 * x + Math.exp(-(((x - 0.7) / 0.05) ** 2)), ys = xs.map(dust);
  let p, m, v, t, log;
  const out = x => { let y = p[3 * K]; for (let i = 0; i < K; i++) y += p[2 * K + i] * relu(p[i] * (2 * x - 1) + p[K + i]); return y; };
  function train(rows, steps) {                                    // Adam on minibatches of 32, as in scratch.py
    const g = new Float64Array(3 * K + 1);
    for (let s = 0; s < steps; s++) {
      g.fill(0);
      for (let b = 0; b < 32; b++) {
        const n = rows[Math.floor(random() * rows.length)], x = 2 * xs[n] - 1, d = 2 * (out(xs[n]) - ys[n]) / 32;
        g[3 * K] += d;
        for (let i = 0; i < K; i++) { const z = p[i] * x + p[K + i]; if (z > 0) { g[2 * K + i] += d * z; g[i] += d * p[2 * K + i] * x; g[K + i] += d * p[2 * K + i]; } }
      }
      t += 1;
      for (let i = 0; i < g.length; i++) { m[i] += 0.1 * (g[i] - m[i]); v[i] += 0.001 * (g[i] ** 2 - v[i]); p[i] -= 0.01 * (m[i] / (1 - 0.9 ** t)) / (Math.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8); }
    }
  }
  const left = xs.map((_, i) => i).filter(i => xs[i] < 0.5), right = xs.map((_, i) => i).filter(i => xs[i] >= 0.5), all = [...left, ...right];
  const error = rows => Math.sqrt(rows.reduce((s, i) => s + (out(xs[i]) - ys[i]) ** 2, 0) / rows.length);
  const said = el("p", {class: "big", "aria-live": "polite"}), table = el("div");
  const chart = svg("svg", {viewBox: "0 0 440 236", role: "img", "aria-label": "The dust curve and what the network predicts; the typical errors are listed below"});
  const go = (rows, name) => () => { train(rows, 1000); log.push([name, error(left), error(right)]); render(); };
  const start = () => { p = new Float64Array(3 * K + 1); const u = r => (2 * random() - 1) * r; for (let i = 0; i < K; i++) { p[i] = u(1); p[K + i] = u(1); p[2 * K + i] = u(1 / Math.sqrt(K)); } p[3 * K] = u(1 / Math.sqrt(K)); m = new Float64Array(p.length); v = new Float64Array(p.length); t = 0; log = [["before training", error(left), error(right)]]; render(); };
  function render() {
    const X = x => 20 + 400 * x, Y = y => 190 - 120 * Math.max(-0.2, Math.min(1.45, y)), path = f => xs.map((x, i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(f(x, i)).toFixed(1)}`).join("");
    chart.replaceChildren(line(20, 190, 420, 190), line(220, 25, 220, 190, {"stroke-dasharray": "3 4", "stroke-opacity": 0.5}), label(20, 14, "dust", {style: `fill: ${BLUE}`}), label(65, 14, "network", {style: `fill: ${ORANGE}`}), label(120, 230, "left half", {"text-anchor": "middle"}), label(320, 230, "right half", {"text-anchor": "middle"}),
      svg("path", {d: path((x, i) => ys[i]), fill: "none", stroke: BLUE, "stroke-width": 2}), svg("path", {d: path(out), fill: "none", stroke: ORANGE, "stroke-width": 2.5}));
    const [name, a, b] = log[log.length - 1];
    said.textContent = log.length === 1 ? "The network has 32 units with random weights. Each button gives it 1000 steps." : `After 1000 steps ${name}: typical error ${num(a, 3)} on the left and ${num(b, 3)} on the right.`;
    table.replaceChildren(el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["training", "error left", "error right"].map(h => el("th", {}, h)))), el("tbody", {}, ...log.slice(-6).map(r => el("tr", {}, el("td", {}, r[0]), el("td", {}, num(r[1], 3)), el("td", {}, num(r[2], 3)))))));
  }
  start();
  return frame("Train a network in parts", said, chart, el("div", {class: "cb-controls"}, button("Train on the left half", go(left, "on the left")), button("Train on the right half", go(right, "on the right")), button("Train on both, mixed", go(all, "on both")), button("Start again", start)), table);
}
