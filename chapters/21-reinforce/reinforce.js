// The interactive parts of chapter 21. data/reinforce.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";

// ------------------------------------------------------------------ 1. two sockets
export function socketGame(random = Math.random) {
  const PAY = [10, 11], STEP = 0.1, share = x => 1 / (1 + Math.exp(-x));                 // x is the preference of right minus that of left
  let x = 0, tries = 0, crowd = null, timer = null, done = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), list = el("p", {"aria-live": "polite"});
  const picture = svg("svg", {viewBox: "0 0 440 170", role: "img", "aria-label": "The share of the right socket on a line from 0 to 1, one dot per learner. The numbers are given in the text"});
  const base = slider("Baseline", 0, 20, 0.5, 0);
  // Taking an action moves its own preference by (1 - p) and the other one by -(1 - p), so the difference moves by twice that
  const learn = (now, a) => now + (a ? 1 : -1) * 2 * STEP * (PAY[a] - base.value) * (a ? 1 - share(now) : share(now));
  function one() {
    crowd = null;
    const before = share(x), a = +(random() < before);
    x = learn(x, a); tries += 1;
    const weight = PAY[a] - base.value;
    said.textContent = `Try ${tries}. The robot took the ${a ? "right" : "left"} socket and got ${PAY[a]}. Minus the baseline this is ${num(weight, 1)}, so ${a ? "right" : "left"} becomes ${weight > 0 ? "more" : weight < 0 ? "less" : "neither more nor less"} likely${weight === 0 ? "" : `. The share of right goes from ${num(before)} to ${num(share(x))}`}.`;
    draw();
  }
  function many() {
    crowd = Array(200).fill(0); let round = 0;
    said.textContent = "200 learners start with 0.5.";
    busy(true);
    timer = setInterval(() => {
      if (!node.isConnected) return stop();
      for (let k = 0; k < 4; k++) { crowd = crowd.map(now => learn(now, +(random() < share(now)))); round += 1; }
      said.textContent = `200 learners after ${round} tries each.`;
      draw();
      if (round >= 200) {
        stop();
        const wrong = crowd.filter(now => now < 0).length;
        said.textContent = `After 200 tries ${wrong} of 200 learners prefer the left socket, which pays less.`;
        done.push(`${wrong} with a baseline of ${base.value}`);
        draw();
      }
    }, 80);
  }
  const stop = () => { clearInterval(timer); timer = null; busy(false); };
  function draw() {
    const X = p => 30 + 380 * p, dots = crowd ?? [x];
    picture.replaceChildren(line(30, 130, 410, 130), ...[0, 0.5, 1].map(p => label(X(p), 148, p, {"text-anchor": "middle", "font-size": 13})), label(410, 166, "share of the right socket", {"text-anchor": "end", "font-size": 13}),
      label(30, 14, "left pays 10", {"font-size": 13}), label(410, 14, "right pays 11", {"text-anchor": "end", "font-size": 13}), line(X(0.5), 24, X(0.5), 130, {"stroke-opacity": 0.3, "stroke-dasharray": "4 4"}),
      ...dots.map((now, i) => svg("circle", {cx: X(share(now)).toFixed(1), cy: dots.length === 1 ? 80 : 32 + (i % 20) * 4.7, r: dots.length === 1 ? 9 : 3.4, fill: now < 0 ? ORANGE : BLUE, "fill-opacity": dots.length === 1 ? 1 : 0.55})));
    list.textContent = done.length ? `Learners at the worse socket: ${done.join(", ")}.` : "";
  }
  const start = () => { stop(); x = 0; tries = 0; crowd = null; said.textContent = "Both sockets are taken with 0.5. After each try the robot changes its preferences by the payment minus the baseline."; draw(); };
  const single = button("One try", one), all = button("200 learners", many);
  const busy = on => { single.disabled = all.disabled = base.node.querySelector("input").disabled = on; };
  const node = frame("Game: two sockets", said, picture, el("div", {class: "cb-controls"}, base.node, single, all, button("Start again", start)), list);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. how noisy is one estimate
export function estimates(page, random = Math.random) {
  const rooms = [..."ABCDEFGH"], moves = Object.keys(page.next.A), right = moves.indexOf("right"), value = Object.fromEntries(rooms.map((r, i) => [r, page.v[i]]));
  const kinds = {whole: "the whole return", "to go": "the return to go", "to go, v": "the return to go minus v"};
  let marks = [], timer = null, seen = [];
  function oneRun(kind) {                                           // the slope for "right in A" according to one run of the even policy
    let at = "A", total = 0, visits = [];
    while (at in value) {
      const a = Math.floor(random() * moves.length), table = page.next[at][moves[a]];
      let u = random(), k = 0;
      while (k < table.length - 1 && u > table[k][0]) { u -= table[k][0]; k += 1; }
      if (at === "A") visits.push([(a === right) - 0.25, total]);   // the slope of ln pi, and what was earned before
      total += table[k][2]; at = table[k][1];
    }
    return visits.reduce((sum, [psi, before]) => sum + psi * (kind === "whole" ? total : total - before - (kind === "to go" ? 0 : value.A)), 0);
  }
  const said = el("p", {class: "big", "aria-live": "polite"}), table = el("div");
  const chart = svg("svg", {viewBox: "0 0 440 190", role: "img", "aria-label": "Estimates of the slope for right in A on a line, one dot per estimate. The average and the scatter are given in the text"});
  const kind = el("select", {"aria-label": "Weight of a step"}, ...Object.entries(kinds).map(([v, t]) => el("option", {value: v}, t)));
  const size = el("select", {"aria-label": "Runs per estimate"}, ...[1, 10, 100, 1000].map(n => el("option", {value: n}, n)));
  size.value = 10;
  const mean = list => list.reduce((a, b) => a + b, 0) / list.length;
  function go() {
    marks = []; busy(true);
    said.textContent = "Drawing.";
    const n = +size.value, k = kind.value;
    timer = setInterval(() => {
      if (!node.isConnected) return stop();
      for (let i = 0; i < 5; i++) { let sum = 0; for (let j = 0; j < n; j++) sum += oneRun(k); marks.push(sum / n); }
      draw();
      if (marks.length >= 100) {
        stop();
        const m = mean(marks), sd = Math.sqrt(mean(marks.map(x => (x - m) ** 2))), sign = marks.filter(x => x > 0).length;
        said.textContent = `${sign} of 100 estimates have the right sign. They scatter by ${num(sd, 1)} around ${num(m, 1)}, and the exact slope is ${num(page.slope, 2)}.`;
        seen.push([kinds[k], n, sign, num(sd, 1)]);
        draw();
      }
    }, 60);
  }
  const stop = () => { clearInterval(timer); timer = null; busy(false); };
  function draw() {
    const X = x => 220 + 1.9 * Math.max(-110, Math.min(110, x)), stack = {};
    chart.replaceChildren(line(11, 150, 429, 150), ...[-100, -50, 0, 50, 100].map(x => label(X(x), 168, num(x), {"text-anchor": "middle", "font-size": 13})), label(429, 186, "estimated slope", {"text-anchor": "end", "font-size": 13}),
      ...marks.map(x => { const bin = Math.round(X(x) / 7); stack[bin] = (stack[bin] ?? 0) + 1; return svg("circle", {cx: bin * 7, cy: Math.max(6, 152 - 7 * stack[bin]), r: 3.2, fill: x > 0 ? BLUE : ORANGE}); }), line(X(page.slope), 20, X(page.slope), 150, {"stroke-width": 1.5, "stroke-dasharray": "5 4"}), label(X(page.slope) + 6, 16, "exact 5.63", {"font-size": 13}));
    table.replaceChildren(...(seen.length ? [el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["weight", "runs per estimate", "right sign", "scatter"].map(t => el("th", {}, t)))), el("tbody", {}, ...seen.map(row => el("tr", {}, ...row.map(x => el("td", {}, x))))))] : []));
  }
  const draw100 = button("Draw 100 estimates", go);
  const busy = on => { draw100.disabled = kind.disabled = size.disabled = on; };
  const start = () => { stop(); marks = []; seen = []; said.textContent = "The robot moves at random in the flat. How well does it know the slope for “right in A” after some runs?"; draw(); };
  const node = frame("How noisy is an estimate", said, el("div", {class: "cb-controls"}, el("label", {}, "Weight ", kind), el("label", {}, "Runs per estimate ", size)), chart, el("div", {class: "cb-controls"}, draw100, button("Start again", start)), table);
  start();
  return node;
}
