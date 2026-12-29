// The interactive parts of chapter 28.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const normal = random => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
const dot = (cx, cy, r, fill, more = {}) => svg("circle", {cx, cy, r, fill, ...more});
const tries = n => `${n} ${n === 1 ? "try" : "tries"}`;
const controls = (...nodes) => el("div", {class: "cb-controls"}, ...nodes);
const curve = (f, X, Y, more) => svg("polyline", {fill: "none", "stroke-width": 2.5, points: Array.from({length: 201}, (_, i) => -1 + i / 100).map(a => `${X(a).toFixed(1)},${Y(f(a)).toFixed(1)}`).join(" "), ...more});

function solve(M, y) {                                             // Gaussian elimination, M is positive definite
  const n = y.length, A = M.map((row, i) => [...row, y[i]]);
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const f = A[j][i] / A[i][i]; for (let k = i; k <= n; k++) A[j][k] -= f * A[i][k]; }
  const x = Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) x[i] = (A[i][n] - x.reduce((s, v, k) => k > i ? s + v * A[i][k] : s, 0)) / A[i][i];
  return x;
}

// ------------------------------------------------------------------ 1. an actor that believes its critic
export function climbGame(random = Math.random) {
  const TRIES = 12, CENTRES = Array.from({length: 11}, (_, i) => -1.25 + i / 4), bump = (a, c) => Math.exp(-(((a - c) / 0.3) ** 2) / 2);
  let best, a, tried, weights, open;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 230", role: "img", "aria-label": "The curve of the critic over the actions, the actions tried as dots, and the action of the actor. The numbers are in the text"});
  const spread = slider("Noise in the tries", 0, 0.4, 0.05, 0.1, render);
  const truth = x => -2 * (x - best) ** 2, critic = x => CENTRES.reduce((s, c, i) => s + weights[i] * bump(x, c), 0);
  const slope = x => (critic(x + 1e-4) - critic(x - 1e-4)) / 2e-4;
  function fit() {
    const F = tried.map(([x]) => CENTRES.map(c => bump(x, c)));
    weights = solve(CENTRES.map((_, i) => CENTRES.map((_, j) => F.reduce((s, f) => s + f[i] * f[j], 0) + (i === j ? 0.01 : 0))), CENTRES.map((_, i) => F.reduce((s, f, n) => s + f[i] * tried[n][1], 0)));
  }
  function attempt() {
    const x = Math.max(-1, Math.min(1, a + spread.value * normal(random)));
    tried.push([x, truth(x)]);
    fit();
    render();
  }
  function climb() {                                               // twenty small steps along the slope of the critic
    for (let i = 0; i < 20; i++) a = Math.max(-1, Math.min(1, a + 0.02 * Math.max(-1, Math.min(1, slope(a)))));
    render();
  }
  const go = button("Follow the critic", climb), test = button("Try the action", attempt), show = button("Show the truth", () => { open = true; render(); });
  function start() {
    best = (random() < 0.5 ? -1 : 1) * (0.3 + 0.4 * random()); a = best > 0 ? -0.5 : 0.5; open = false;
    tried = [-0.1, 0, 0.1].map(d => [a + d, truth(a + d)]);
    fit();
    render();
  }
  function render() {
    const X = x => 220 + 190 * x, Y = v => 40 - 40 * Math.max(-4, Math.min(0.75, v)), left = TRIES + 3 - tried.length;
    said.textContent = `The action is ${num(a)}. The critic promises ${num(critic(a))}.`;
    more.textContent = open ? `In truth it pays ${num(truth(a))}. The best action is ${num(best)} and pays 0. You used ${tries(TRIES - left)}.` : `The slope of the critic is ${num(slope(a))} here. ${tries(left)} left.`;
    test.disabled = open || !left; go.disabled = open;
    chart.replaceChildren(line(30, 205, 410, 205), ...[-1, -0.5, 0, 0.5, 1].map(x => label(X(x), 224, num(x), {"text-anchor": "middle", "font-size": 13})), line(30, Y(0), 410, Y(0), {"stroke-dasharray": "4 4", "stroke-opacity": 0.5}), label(34, Y(0) - 5, "0", {"font-size": 13}),
      ...(open ? [curve(truth, X, Y, {stroke: ORANGE})] : []), curve(critic, X, Y, {stroke: BLUE}), ...tried.map(([x, r]) => dot(X(x), Y(r), 4.5, ORANGE)), line(X(a), Y(critic(a)), X(a), 205, {"stroke-dasharray": "3 3"}), dot(X(a), Y(critic(a)), 8, BLUE, {class: "robot"}));
    node.now = {a, best, promise: critic(a), truth: truth(a), slope: slope(a), tries: tried.length - 3};    // read by the browser test
  }
  const node = frame("Game: follow the critic", said, more, chart, controls(spread.node), controls(go, test, show, button("New game", start)));
  start();
  return node;
}

// ------------------------------------------------------------------ 2. a small error in the value, a large one in the slope
export function rippleLab() {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 230", role: "img", "aria-label": "The true value of the actions and the curve of the critic, which has small ripples. The numbers are in the text"});
  const height = slider("Height of the ripples", 0, 0.2, 0.01, 0.05, render), number = slider("Ripples per unit", 0.5, 8, 0.5, 4, render);
  const truth = a => -(a ** 2), w = () => 2 * Math.PI * number.value, critic = a => truth(a) + height.value * Math.sin(w() * a);
  function render() {
    const steep = height.value * w(), X = x => 220 + 190 * x, Y = v => 40 - 150 * v;
    let a = 0.8, at = [a];
    for (let i = 0; i < 4000; i++) { a += 0.002 * (-2 * a + steep * Math.cos(w() * a)); if (i % 100 === 0) at.push(a); }
    said.textContent = `The value is wrong by at most ${num(height.value)}, the slope by up to ${num(steep)}.`;
    more.textContent = `The actor starts at 0.8, where the true slope is −1.6. Following the critic it ends at ${num(a)}. The best action is 0.`;
    chart.replaceChildren(line(30, 205, 410, 205), ...[-1, 0, 1].map(x => label(X(x), 224, num(x), {"text-anchor": "middle", "font-size": 13})), curve(truth, X, Y, {stroke: ORANGE}), curve(critic, X, Y, {stroke: BLUE}),
      dot(X(0.8), Y(critic(0.8)), 8, "none", {stroke: BLUE, "stroke-width": 2}), dot(X(a), Y(critic(a)), 8, BLUE, {class: "robot"}));
    node.now = {a, steep};
  }
  const node = frame("Good values, bad slopes", said, more, chart, controls(height.node, number.node), controls(button("Start again", () => { height.set({value: 0.05}); number.set({value: 4}); render(); })));
  render();
  return node;
}

// ------------------------------------------------------------------ 3. a copy that follows slowly
export function followLab() {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 200", role: "img", "aria-label": "A weight that jumps from 0 to 1, and the copy that follows it. The numbers are in the text"});
  const tau = slider("Share per step, τ", 0.001, 0.05, 0.001, 0.005, render);
  function render() {
    const half = Math.log(2) / -Math.log(1 - tau.value), at = k => 1 - (1 - tau.value) ** k, X = k => 40 + 0.36 * k, Y = v => 160 - 130 * v;
    said.textContent = `After ${num(half, 0)} steps the copy has gone half the way.`;
    more.textContent = `After 1000 steps ${num(100 * (1 - at(1000)), 1)} % of the way are left.`;
    chart.replaceChildren(line(40, 160, 420, 160), ...[0, 250, 500, 750, 1000].map(k => label(X(k), 180, num(k), {"text-anchor": "middle", "font-size": 13})), label(420, 197, "steps", {"text-anchor": "end", "font-size": 13}), label(34, Y(1) + 4, "1", {"text-anchor": "end", "font-size": 13}), label(34, 164, "0", {"text-anchor": "end", "font-size": 13}),
      svg("polyline", {fill: "none", stroke: ORANGE, "stroke-width": 2, points: `40,160 40,${Y(1)} 420,${Y(1)}`}), svg("polyline", {fill: "none", stroke: BLUE, "stroke-width": 2.5, points: Array.from({length: 201}, (_, i) => `${X(5 * i).toFixed(1)},${Y(at(5 * i)).toFixed(1)}`).join(" ")}),
      ...(half < 1000 ? [line(X(half), 160, X(half), Y(0.5), {"stroke-dasharray": "4 4"}), dot(X(half), Y(0.5), 5, BLUE)] : []));
  }
  const node = frame("A copy that follows", said, more, chart, controls(tau.node));
  render();
  return node;
}
