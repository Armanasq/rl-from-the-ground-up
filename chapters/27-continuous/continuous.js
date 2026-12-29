// The interactive parts of chapter 27. The rail has s' = s + a + gust, a move costs 3 s^2 + 4 a^2, and a cost in k moves counts 0.8^k.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GUST = 0.5, GAMMA = 0.8, MOVES = 8, BEST = 5;
const normal = random => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
const dot = (cx, cy, r, fill, more = {}) => svg("circle", {cx, cy, r, fill, ...more});
const controls = (...nodes) => el("div", {class: "cb-controls"}, ...nodes);

// ------------------------------------------------------------------ 1. push the robot back
export function pushGame(random = Math.random) {
  let s, t, cost, twin, twinCost, gusts, past, rounds = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), sum = el("p", {"aria-live": "polite"}), history = el("p");
  const rail = svg("svg", {viewBox: "0 0 440 120", role: "img", "aria-label": "The robot on its rail with the plate at 0. The position is given in the text"});
  const push = slider("Push", -4, 4, 0.1, 0, render);
  const few = el("input", {type: "checkbox"});
  few.addEventListener("change", () => { push.set(few.checked ? {min: -1, max: 1, step: 1, value: 0} : {min: -4, max: 4, step: 0.1, value: 0}); start(); });
  const go = button("Push", () => {
    const a = push.value;
    past.push(s);
    cost += GAMMA ** t * (3 * s * s + 4 * a * a); s += a + gusts[t];
    twinCost += GAMMA ** t * (3 * twin * twin + 4 * (twin / 2) ** 2); twin += -twin / 2 + gusts[t];
    t += 1;
    push.set({value: 0});
    if (t === MOVES) rounds.push(`${num(cost, 1)} against ${num(twinCost, 1)}`);
    render();
  });
  function start() {
    s = twin = (random() < 0.5 ? -1 : 1) * (2 + Math.round(10 * random()) / 10); t = 0; cost = twinCost = 0; past = [];
    gusts = Array.from({length: MOVES}, () => GUST * normal(random));
    push.set({value: 0});
    render();
  }
  function render() {
    const a = push.value, over = t === MOVES, X = x => 220 + 50 * Math.max(-4, Math.min(4, x));
    said.textContent = over ? `Your costs are ${num(cost, 1)}. The best rule paid ${num(twinCost, 1)} with the same gusts.` : `Move ${t + 1} of ${MOVES}. The robot is at ${num(s)}.`;
    sum.textContent = over ? "The best rule is in the next section. It can lose to you in a single round, because it doesn't know the gusts either."
      : `Being here costs 3 × ${num(s * s)} = ${num(3 * s * s)}, and this push costs 4 × ${num(a * a)} = ${num(4 * a * a)}. Without a gust the robot would be at ${num(s + a)} next. Costs so far ${num(cost, 1)}.`;
    history.textContent = rounds.length ? `Your rounds: ${rounds.join(", ")}.` : "";
    go.disabled = over;
    rail.replaceChildren(line(10, 80, 430, 80, {"stroke-width": 2}), ...[-4, -2, 0, 2, 4].flatMap(x => [line(X(x), 76, X(x), 84), label(X(x), 104, num(x), {"text-anchor": "middle"})]),
      svg("rect", {x: X(0) - 20, y: 78, width: 40, height: 7, class: "good"}), ...past.map(x => dot(X(x), 80, 4, "currentColor", {opacity: 0.35})), dot(X(s), 62, 15, BLUE, {class: "robot"}),
      ...(over || !a ? [] : [line(X(s), 30, X(s + a), 30, {style: `stroke: ${ORANGE}; stroke-width: 4`}), dot(X(s + a), 30, 5, ORANGE)]));
  }
  const node = frame("Game: keep the robot at the plate", said, sum, rail, controls(push.node, go), controls(el("label", {}, few, " only the buttons −1, 0 and 1"), button("New round", start)), history);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. an estimate for the slope of the gain
export function slopeLab(random = Math.random) {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 170", role: "img", "aria-label": "Two hundred estimates of the slope as dots, and the exact slope as a line. The numbers are in the text"});
  const gain = slider("Rule: push −k times the position, k", 0, 1, 0.05, 0.3, clear), spread = slider("Spread of the pushes", 0.05, 1.5, 0.05, 0.5, clear), size = slider("Runs per estimate", 1, 100, 1, 10, clear);
  const p = k => (3 + 4 * k * k) / (1 - GAMMA * (1 - k) ** 2);
  const constant = (k, d) => (d * d * (4 + GAMMA * p(k)) + GAMMA * GUST ** 2 * p(k)) / (1 - GAMMA);
  const worth = (k, d) => -p(k) - constant(k, d);
  const exact = (k, d) => (worth(k + 1e-5, d) - worth(k - 1e-5, d)) / 2e-5;
  function one(k, d) {                                             // one run of 30 moves, return to go minus the value of the state
    const s = [normal(random)], u = [], r = [];
    for (let t = 0; t < 30; t++) { u.push(-k * s[t] + d * normal(random)); r.push(-3 * s[t] ** 2 - 4 * u[t] ** 2); s.push(s[t] + u[t] + GUST * normal(random)); }
    let later = 0, g = 0;
    for (let t = 29; t >= 0; t--) { later = r[t] + GAMMA * later; g -= GAMMA ** t * (later + p(k) * s[t] ** 2 + constant(k, d)) * (u[t] + k * s[t]) / (d * d) * s[t]; }
    return g;
  }
  let dots = [];
  function clear() { dots = []; render(); }
  function estimate() {
    dots = Array.from({length: 200}, () => { let g = 0; for (let i = 0; i < size.value; i++) g += one(gain.value, spread.value); return g / size.value; });
    render();
  }
  function render() {
    const g = exact(gain.value, spread.value), scale = 60, X = v => 220 + 200 * Math.max(-1, Math.min(1, v / scale));
    said.textContent = `The exact slope is ${num(g, 1)}. ` + (Math.abs(g) < 0.05 ? "This is the best k." : `A ${g > 0 ? "larger" : "smaller"} k is better.`);
    const wrong = dots.filter(v => v * g < 0).length, mean = dots.reduce((a, b) => a + b, 0) / dots.length, off = Math.sqrt(dots.reduce((a, b) => a + (b - g) ** 2, 0) / dots.length);
    more.textContent = !dots.length ? "Press the button to let 200 learners estimate it from their own runs." : `The 200 estimates average ${num(mean, 1)} and scatter by ${num(off, 1)}. ` + (Math.abs(g) < 0.05 ? "" : `${count(wrong, "estimate")} of 200 ${wrong === 1 ? "points" : "point"} the wrong way.`);
    chart.replaceChildren(line(20, 130, 420, 130), ...[-60, -30, 0, 30, 60].map(v => label(X(v), 150, num(v), {"text-anchor": "middle", "font-size": 13})), line(X(0), 20, X(0), 130, {"stroke-dasharray": "4 4", "stroke-opacity": 0.6}),
      ...dots.map((v, i) => dot(X(v), 122 - (i % 20) * 5, 2.6, v * g < 0 ? ORANGE : BLUE)), line(X(g), 14, X(g), 134, {"stroke-width": 2.5}), label(X(g), 10, "exact", {"text-anchor": "middle", "font-size": 13}));
    node.now = {g, mean, off, wrong, worth: worth(gain.value, spread.value)};    // read by the browser test
  }
  const node = frame("Estimate the slope of a rule", said, more, chart, controls(gain.node, spread.node, size.node), controls(button("200 estimates", estimate), button("Start again", () => { gain.set({value: 0.3}); spread.set({value: 0.5}); size.set({value: 10}); clear(); })));
  render();
  return node;
}

// ------------------------------------------------------------------ 3. a number that has to stay between -1 and 1
export function rangeLab(random = Math.random) {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 250", role: "img", "aria-label": "Share of 20 000 drawn actions in 20 pieces of the range as bars, and the density from the formula as a curve. The numbers are in the text"});
  const mean = slider("Mean", -2, 2, 0.1, 0.5, draw), spread = slider("Spread", 0.1, 3, 0.1, 0.8, draw);
  const how = el("select", {"aria-label": "At the end of the range"}, el("option", {value: "squash"}, "squash with tanh"), el("option", {value: "clip"}, "cut off"));
  const fix = el("input", {type: "checkbox"});
  how.addEventListener("change", draw); fix.addEventListener("change", render);
  const bell = u => Math.exp(-0.5 * ((u - mean.value) / spread.value) ** 2) / spread.value / Math.sqrt(2 * Math.PI);
  const squashed = () => how.value === "squash";
  const f = a => squashed() ? bell(Math.atanh(a)) / (fix.checked ? 1 - a * a : 1) : bell(a);
  let bars = [];
  function draw() {
    bars = Array(20).fill(0);
    let low = 0, high = 0;
    for (let i = 0; i < 20000; i++) {
      const u = mean.value + spread.value * normal(random), a = squashed() ? Math.tanh(u) : Math.max(-1, Math.min(1, u));
      low += a <= -1; high += a >= 1;
      bars[Math.min(19, Math.floor((a + 1) * 10))] += 1 / 20000;
    }
    node.ends = [low / 20000, high / 20000];
    render();
  }
  function area() {                                                // over a, in steps of u so that the ends are covered
    let total = 0;
    for (let u = -12; u < 12; u += 0.001) { const a = Math.tanh(u); if (squashed()) total += bell(u) * (fix.checked ? 1 : 1 - a * a) * 0.001; else if (Math.abs(u) < 1) total += bell(u) * 0.001; }
    return total;
  }
  function render() {
    fix.disabled = !squashed();
    const whole = node.area = area(), top = 2.5, X = a => 220 + 190 * a, Y = v => 210 - 190 * Math.min(top, v) / top;
    said.textContent = `The area under the curve is ${num(whole)}.`;
    more.textContent = squashed() ? (fix.checked ? "The curve lies on the bars. It is the density of the squashed action." : "The curve is the density of the number before squashing. It misses the bars, and its area is not 1.")
      : `${num(100 * node.ends[0], 1)} % of the actions are exactly −1 and ${num(100 * node.ends[1], 1)} % exactly 1. The area under the curve covers only the actions between them.`;
    chart.replaceChildren(...bars.map((b, i) => svg("rect", {x: X(-1 + i / 10), y: Y(b * 10), width: 18, height: 210 - Y(b * 10), fill: ORANGE, "fill-opacity": 0.55})), line(20, 210, 420, 210), ...[-1, 0, 1].map(a => label(X(a), 230, num(a), {"text-anchor": "middle"})),
      svg("polyline", {fill: "none", stroke: BLUE, "stroke-width": 2.5, points: Array.from({length: 397}, (_, i) => (i - 198) / 199).map(a => `${X(a).toFixed(1)},${Y(f(a)).toFixed(1)}`).join(" ")}), label(420, 246, "action", {"text-anchor": "end", "font-size": 13}));
  }
  const node = frame("Actions with a limit", said, more, chart, controls(mean.node, spread.node), controls(el("label", {}, "At the end of the range ", how), el("label", {}, fix, " with the correction"), button("Start again", () => { mean.set({value: 0.5}); spread.set({value: 0.8}); how.value = "squash"; fix.checked = false; draw(); })));
  draw();
  return node;
}
