// The interactive parts of chapter 15. The physics are those of Gymnasium's CartPole-v1; data/nets.json holds networks trained by runs.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", EDGE = 2.4, TILT = 12 * Math.PI / 180, LIMIT = 500;
const degrees = a => num(a * 180 / Math.PI, 1);

// one move of 0.02 seconds; push is +1 (right) or -1 (left)
export function move([x, v, angle, spin], push) {
  const cos = Math.cos(angle), sin = Math.sin(angle), p = (10 * push + 0.05 * spin ** 2 * sin) / 1.1;
  const turn = (9.8 * sin - cos * p) / (0.5 * (4 / 3 - 0.1 * cos ** 2 / 1.1)), slide = p - 0.05 * turn * cos / 1.1;
  return [x + 0.02 * v, v + 0.02 * slide, angle + 0.02 * spin, spin + 0.02 * turn];
}
const lost = ([x, , angle]) => Math.abs(angle) > TILT ? "The pole fell too far" : Math.abs(x) > EDGE ? "The cart left the track" : "";
const fresh = random => [...Array(4)].map(() => 0.1 * random() - 0.05);

function scene() {
  const chart = svg("svg", {viewBox: "0 0 440 190", role: "img", "aria-label": "A cart on a track with a pole standing on it; the numbers of the state are given in the text"});
  const X = x => 220 + 75 * x;
  chart.draw = ([x, , angle], push) => {
    const cx = X(Math.max(-2.7, Math.min(2.7, x))), tip = [cx + 120 * Math.sin(angle), 145 - 120 * Math.cos(angle)];
    chart.replaceChildren(line(X(-EDGE), 160, X(EDGE), 160), line(X(-EDGE), 150, X(-EDGE), 170), line(X(EDGE), 150, X(EDGE), 170), label(X(-EDGE), 186, "−2.4", {"text-anchor": "middle"}), label(X(EDGE), 186, "2.4", {"text-anchor": "middle"}),
      line(cx, 145, cx + 120 * Math.sin(TILT), 145 - 120 * Math.cos(TILT), {"stroke-dasharray": "3 5", "stroke-opacity": 0.5}), line(cx, 145, cx - 120 * Math.sin(TILT), 145 - 120 * Math.cos(TILT), {"stroke-dasharray": "3 5", "stroke-opacity": 0.5}),
      svg("rect", {x: cx - 24, y: 145, width: 48, height: 15, fill: BLUE}), line(cx, 145, ...tip, {style: `stroke: ${ORANGE}`, "stroke-width": 6, "stroke-linecap": "round"}),
      ...(push ? [line(cx - push * 58, 152, cx - push * 30, 152, {"stroke-width": 3}), svg("path", {d: `M${cx - push * 27} 152l${-push * 9} -5v10z`, fill: "currentColor"})] : []));
  };
  return chart;
}

// a clock that stops by itself when its part has left the page
function clock(node, tick, ms) {
  let timer = null;
  const stop = () => { clearInterval(timer); timer = null; };
  return {stop, get on() { return timer !== null; }, start() { stop(); timer = setInterval(() => node().isConnected ? tick() : stop(), ms); }};
}

// ------------------------------------------------------------------ 1. keep it up yourself
export function balance(random = Math.random) {
  let state, moves, push, over, best = 0;
  const said = el("p", {class: "big", "aria-live": "polite"}), numbers = el("p"), chart = scene();
  const step = () => {
    if (over) return;
    state = move(state, push); moves += 1; over = lost(state) || (moves >= LIMIT ? "Time is up, and the pole still stands" : "");
    if (over) { time.stop(); best = Math.max(best, moves); }
    render();
  };
  const time = clock(() => node, step, 100);
  const go = way => () => { if (over) return; push = way; time.on ? render() : step(); };
  const left = button("← Push left", go(-1)), right = button("Push right →", go(1));
  const run = button("Let time run", () => { time.on ? time.stop() : time.start(); render(); });
  const start = () => { time.stop(); state = fresh(random); moves = 0; push = random() < 0.5 ? -1 : 1; over = ""; render(); };
  function render() {
    chart.draw(state, moves ? push : 0);
    said.textContent = over ? `${over}, after ${count(moves, "move")}. ${moves >= LIMIT ? "This is the best possible result." : `Random pushing lasts 22 moves on average.`}` : moves ? `${count(moves, "move")} so far.` : "Every press is one move and lasts 0.02 seconds. Keep the pole between the dashed lines.";
    numbers.textContent = `Position ${num(state[0])}, speed ${num(state[1])}, tilt ${degrees(state[2])}°, turning by ${degrees(state[3])}° per second.${best ? ` Your best: ${count(best, "move")}.` : ""}`;
    left.disabled = right.disabled = run.disabled = !!over;
    run.textContent = time.on ? "Stop time" : "Let time run"; run.setAttribute("aria-pressed", time.on);
  }
  const node = frame("Game: keep the pole up", said, chart, numbers, el("div", {class: "cb-controls"}, left, right), el("div", {class: "cb-controls"}, run, button("Start again", start)));
  node.addEventListener("keydown", e => { const way = {ArrowLeft: left, ArrowRight: right}[e.key]; if (way) { e.preventDefault(); way.click(); } });
  start();
  return node;
}

// ------------------------------------------------------------------ 2. what the trained network believes
export function answers([w1, b1, w2, b2, w3, b3], state) {
  const layer = (w, b, x) => w.map((row, i) => row.reduce((s, a, j) => s + a * x[j], b[i])), relu = x => x.map(v => Math.max(v, 0));
  return layer(w3, b3, relu(layer(w2, b2, relu(layer(w1, b1, state)))));
}
export function watch(nets, random = Math.random) {
  let state, moves, over, chosen = nets.length - 1;
  const said = el("p", {class: "big", "aria-live": "polite"}), numbers = el("p"), chart = scene(), bars = svg("svg", {viewBox: "0 0 440 62", role: "img", "aria-label": "The two values the network gives, as bars; the numbers are given in the text"});
  const step = () => {
    if (over) return;
    const [l, r] = answers(nets[chosen].weights, state);
    state = move(state, r > l ? 1 : -1); moves += 1; over = lost(state) || (moves >= LIMIT ? "Time is up, and the pole still stands" : "");
    if (over) time.stop();
    render();
  };
  const time = clock(() => node, step, 40);
  const pick = nets.map((n, i) => button(`${n.step / 1000}\u202f000`, () => { chosen = i; start(); }));
  const run = button("Run", () => { time.on ? time.stop() : time.start(); render(); }), one = button("One move", step);
  const knock = button("Knock the pole", () => { state[3] += (random() < 0.5 ? -1 : 1) * 0.8; render(); });
  const start = () => { time.stop(); state = fresh(random); moves = 0; over = ""; render(); };
  function render() {
    const q = answers(nets[chosen].weights, state), way = q[1] > q[0] ? 1 : -1, top = 110;
    chart.draw(state, way);
    bars.replaceChildren(...["left", "right"].flatMap((name, i) => [label(10, 22 + 28 * i, name), svg("rect", {x: 60, y: 9 + 28 * i, width: 300 * Math.max(0, Math.min(1, q[i] / top)), height: 17, fill: (i === 1) === (way === 1) ? ORANGE : "#8a8a8a"}), label(66 + 300 * Math.max(0, Math.min(1, q[i] / top)), 22 + 28 * i, num(q[i]))]));
    said.textContent = over ? `${over}, after ${count(moves, "move")}.` : moves ? `Move ${moves}.` : `Trained for ${nets[chosen].step / 1000}\u202f000 moves. In tests it kept the pole up for ${Math.round(nets[chosen].moves)} on average.`;
    numbers.textContent = `Position ${num(state[0])}, tilt ${degrees(state[2])}°. The network says ${num(q[0])} for left and ${num(q[1])} for right, so it pushes ${way > 0 ? "right" : "left"}.`;
    pick.forEach((b, i) => b.setAttribute("aria-pressed", i === chosen));
    run.disabled = one.disabled = knock.disabled = !!over; run.textContent = time.on ? "Stop" : "Run";
  }
  const node = frame("Watch the network at five moments of its training", el("div", {class: "cb-controls"}, "Moves of training:", ...pick), said, chart, bars, numbers, el("div", {class: "cb-controls"}, run, one, knock, button("Start again", start)));
  start();
  return node;
}

// ------------------------------------------------------------------ 3. one weight pulled from two sides
export function tug() {
  let path, clip = false;
  const said = el("p", {class: "big", "aria-live": "polite"}), pulls = el("p"), chart = svg("svg", {viewBox: "0 0 440 200", role: "img", "aria-label": "The weight over the rounds; its present value is given in the text"});
  const cut = e => clip ? Math.max(-1, Math.min(1, e)) : e, errors = w => [1 + 0.99 * 1.1 * w - w, 1 - 1.1 * w];
  const start = () => { path = [1]; render(); };
  const k = slider("Ordinary moves for each last move", 1, 20, 1, 9, start);
  const modes = [["Errors count in full", false], ["Errors count as 1 at most", true]].map(([text, on]) => button(text, () => { clip = on; start(); }));
  const go = button("200 rounds", () => { for (let i = 0; i < 200; i++) { const w = path[path.length - 1], [up, down] = errors(w); path.push(w + 0.1 * (k.value * cut(up) + 1.1 * cut(down)) / (k.value + 1)); } render(); });
  function render() {
    const w = path[path.length - 1], [up, down] = errors(w), sum = k.value * cut(up) + 1.1 * cut(down), n = Math.max(1000, path.length - 1), top = Math.max(30, ...path) * 1.05;
    modes.forEach((b, i) => b.setAttribute("aria-pressed", clip === (i === 1)));
    chart.replaceChildren(line(40, 170, 425, 170), line(40, 170, 40, 15), label(34, 175, "0", {"text-anchor": "end"}), label(46, 22, `weight, up to ${num(top, 0)}`), label(425, 192, `${n} rounds`, {"text-anchor": "end"}),
      svg("polyline", {fill: "none", stroke: ORANGE, "stroke-width": 2.5, points: path.filter((_, i) => i % 5 === 0).map((v, i) => `${(40 + 385 * 5 * i / n).toFixed(1)},${(170 - 150 * v / top).toFixed(1)}`).join(" ")}), svg("circle", {cx: 40 + 385 * (path.length - 1) / n, cy: 170 - 150 * w / top, r: 4, fill: ORANGE}));
    said.textContent = path.length === 1 ? "The weight starts at 1." : `After ${path.length - 1} rounds the weight is ${num(w, 1)}.` + (Math.abs(sum) < 0.01 ? " It has come to rest." : "");
    pulls.textContent = `Up: ${k.value} × ${num(cut(up))}. Down: 1.1 × ${num(cut(down))}. Together ${num(sum)}.`;
    go.disabled = w > 1e6;
  }
  start();
  return frame("One weight, pulled from two sides", el("div", {class: "cb-controls"}, ...modes), el("div", {class: "cb-controls"}, k.node), said, chart, pulls, el("div", {class: "cb-controls"}, go, button("Start again", start)));
}
