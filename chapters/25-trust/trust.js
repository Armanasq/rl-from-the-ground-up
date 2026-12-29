// The interactive parts of chapter 25. data/trust.json is written by validate.py.
import {drawMap, el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREEN = "#2f8f5b";
const choice = (name, options, onchange) => el("select", {"aria-label": name, onchange}, ...Object.entries(options).map(([value, text]) => el("option", {value}, text)));

// ------------------------------------------------------------------ 1. one knob, one slope, how far
export function howFar() {
  const share = t => 1 / (1 + Math.exp(-t)), moves = p => (4 - 2 * p) / (p * (1 - p)), slope = p => (4 - 2 * p) * (1 - 2 * p) / (p * (1 - p)) + 2;     // moves saved per unit of the knob
  const sizes = {slope: [0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.2], behaviour: [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]}, START = Math.log(0.05 / 0.95);
  let path, before;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 250", role: "img", "aria-label": "Moves to the exit against the knob, with the places visited so far. The last place is given in the text"});
  const rule = choice("What the size means", {slope: "the size times the slope", behaviour: "a fixed change of behaviour"}, () => { fill(); start(); });
  const size = el("select", {"aria-label": "Size", onchange: () => start()});
  const fill = () => { size.replaceChildren(...sizes[rule.value].map(v => el("option", {value: v}, v))); size.value = 0.01; };
  const stride = t => { const p = share(t), g = slope(p); return rule.value === "slope" ? size.value * g : Math.sign(g) * Math.sqrt(2 * size.value / (p * (1 - p))); };
  const lost = () => Math.abs(path.at(-1)) > 12;
  function step(n) {
    for (let k = 0; k < n && !lost(); k++) { const t = path.at(-1); before = [stride(t) * slope(share(t)), moves(share(t))]; path.push(t + stride(t)); }
    render();
  }
  const start = () => { path = [START]; before = null; render(); };
  function render() {
    const t = path.at(-1), p = share(t), m = moves(p), steps = path.length - 1, near = path.findIndex(x => moves(share(x)) < 11.76), show = m < 1000 ? num(m, 1) : "more than 1000";
    said.textContent = `${count(steps, "step")}. The robot goes right with ${p > 0.9995 ? "more than 0.999" : num(p, 3)} and needs ${show} moves on average.`;
    more.textContent = (before ? `The slope promised ${num(before[0], 1)} moves less for the last step. It brought ${m < 1000 ? num(before[1] - m, 1) : "a loss of more than 800"}. ` : `The slope says that ${num(slope(p), 1)} moves are saved per unit of the knob. `)
      + (lost() ? "The robot runs against the same wall for ever, and the slope is of no use any more. Start again." : near >= 0 ? `Within 0.1 of the best, 11.66, after ${count(near, "step")}.` : "");
    const X = x => 60 + 30 * (Math.max(-4, Math.min(8, x)) + 4), Y = y => 205 - 95 * (Math.log10(Math.min(y, 1000)) - 1);
    const at = [...Array(121)].map((_, i) => -4 + i / 10);
    chart.replaceChildren(line(60, 205, 425, 205), line(60, 10, 60, 205), ...[10, 100, 1000].map(y => label(54, Y(y) + 5, y, {"text-anchor": "end", "font-size": 13})), ...[-4, 0, 4, 8].map(x => label(X(x), 223, num(x), {"text-anchor": "middle", "font-size": 13})), label(66, 20, "moves to the exit", {"font-size": 13}), label(425, 243, "knob for right", {"text-anchor": "end", "font-size": 13}),
      svg("path", {d: at.map((x, i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(moves(share(x))).toFixed(1)}`).join(""), fill: "none", stroke: "currentColor", "stroke-width": 1.5, "stroke-opacity": 0.6}),
      ...path.slice(1).map((x, i) => line(X(path[i]), Y(moves(share(path[i]))), X(x), Y(moves(share(x))), {stroke: ORANGE, style: `stroke:${ORANGE}`, "stroke-width": 1.5})),
      ...path.map((x, i) => svg("circle", {cx: X(x), cy: Y(moves(share(x))), r: i === steps ? 7 : 4, fill: i === steps ? BLUE : ORANGE})));
    one.disabled = ten.disabled = lost();
    node.now = {share: p, moves: m, steps, near};                   // read by the browser test
  }
  const one = button("One step", () => step(1)), ten = button("Ten steps", () => step(10));
  const node = frame("Game: one slope, how far", said, more, chart, el("div", {class: "cb-controls"}, el("label", {}, "A step is ", rule), el("label", {}, "Size ", size)), el("div", {class: "cb-controls"}, one, ten, button("Start again", start)));
  fill(); start();
  return node;
}

// ------------------------------------------------------------------ the flat, by sweeps of at most 300 moves
const ROOMS = [..."ABCDEFGH"], index = Object.fromEntries(ROOMS.map((r, i) => [r, i]));
const soft = row => { const top = Math.max(...row), e = row.map(x => Math.exp(x - top)), sum = e.reduce((a, b) => a + b); return e.map(x => x / sum); };
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

function world(page) {
  const moves = Object.keys(page.next.A);
  const pays = ROOMS.map(r => moves.map(a => page.next[r][a].reduce((s, [q, , reward]) => s + q * reward, 0)));
  const follow = (i, j, v) => page.next[ROOMS[i]][moves[j]].reduce((s, [q, to]) => s + (to in index ? q * v[index[to]] : 0), 0);
  function judge(h, all = true) {
    const p = h.map(soft), chain = ROOMS.map(() => Array(8).fill(0)), pay = p.map((row, i) => dot(row, pays[i]));
    ROOMS.forEach((r, i) => moves.forEach((a, j) => page.next[r][a].forEach(([q, to]) => { if (to in index) chain[i][index[to]] += p[i][j] * q; })));
    let v = Array(8).fill(0), here = ROOMS.map((_, i) => +(i === 0)), often = Array(8).fill(0);
    for (let k = 0; k < 300; k++) {
      v = pay.map((x, i) => x + dot(chain[i], v));
      if (all) { often = often.map((x, i) => x + here[i]); here = here.map((_, j) => ROOMS.reduce((s, _, i) => s + here[i] * chain[i][j], 0)); }
    }
    if (!all) return {p, v};
    const advantage = ROOMS.map((_, i) => moves.map((_, j) => pays[i][j] + follow(i, j, v) - v[i]));
    return {p, v, often, advantage, slope: advantage.map((row, i) => row.map((x, j) => often[i] * p[i][j] * x))};
  }
  const kl = (now, p) => { const each = now.p.map((row, i) => row.reduce((s, x, j) => s + x * Math.log(x / p[i][j]), 0)); return dot(now.often, each) / now.often.reduce((a, b) => a + b); };
  return {judge, kl, moves};
}
const shift = (h, x, size) => h.map((row, i) => row.map((v, j) => v + size * x[i][j]));
const size2 = x => Math.sqrt(x.flat().reduce((s, v) => s + v * v, 0));

// ------------------------------------------------------------------ 2. over the edge
export function overTheEdge(page) {
  const {judge, kl} = world(page), names = {even: "the even policy", "after 300": "after 300 exact steps", habit: "the habit"};
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 250", role: "img", "aria-label": "Change of the value and its forecast against the length of the step. The numbers for the chosen length are in the text"});
  let batch = 0, now, direction, h, tried = 0, fell = 0;
  const stage = choice("Policy", names, reset), source = choice("Slope", {runs: "estimated from 10 runs", exact: "exact"}, reset);
  const far = slider("Length of the step, power of ten", -1, 2, 0.1, 0, render);
  const curve = [...Array(31)].map((_, i) => -1 + i / 10);
  let truth, forecast;
  const next = button("Ten new runs", () => { batch = (batch + 1) % 20; prepare(); });
  function reset() { batch = 0; prepare(); }
  function prepare() {
    h = page.stages[stage.value]; now = judge(h);
    const g = source.value === "exact" ? now.slope : page.batches[stage.value][batch];
    direction = g.map(row => row.map(x => x / size2(g)));
    const results = curve.map(e => measure(10 ** e));
    truth = results.map(x => x.gain); forecast = results.map(x => x.forecast);
    next.disabled = source.value === "exact";
    render();
  }
  function measure(length) {
    const after = judge(shift(h, direction, length), false);
    return {gain: after.v[0] - now.v[0], forecast: now.often.reduce((s, n, i) => s + n * dot(after.p[i], now.advantage[i]), 0), kl: kl(now, after.p)};
  }
  function render() {
    if (!now) return;
    const length = 10 ** far.value, {gain, forecast: hope, kl: change} = measure(length);
    far.node.lastChild.textContent = ` ${num(length, length < 1 ? 2 : length < 10 ? 1 : 0)}`;
    said.textContent = `A step of length ${num(length, length < 1 ? 2 : length < 10 ? 1 : 0)} changes the value of A by ${gain < -100 ? "less than −100" : num(gain)}.`;
    more.textContent = `It was ${num(now.v[0])} before. The forecast with the old visits says ${num(hope)}. The KL divergence of an average move is ${num(change, change < 0.1 ? 4 : 2)}.` + (source.value === "exact" ? "" : ` These are runs ${batch * 10 + 1} to ${batch * 10 + 10}.`);
    const top = Math.max(0.05, ...truth, ...forecast.map(x => Math.min(x, 60))), low = Math.max(-1.5 * top - 2, Math.min(0, ...truth)), X = e => 60 + 120 * (e + 1), Y = v => 20 + 180 * (top - Math.max(low, Math.min(top, v))) / (top - low);
    const path = (values, color, dash = "") => svg("path", {d: values.map((v, i) => `${i ? "L" : "M"}${X(curve[i]).toFixed(1)} ${Y(v).toFixed(1)}`).join(""), fill: "none", stroke: color, "stroke-width": 2.5, "stroke-dasharray": dash});
    chart.replaceChildren(line(60, 10, 60, 205), line(60, Y(0), 425, Y(0), {"stroke-opacity": 0.5}), label(54, Y(0) + 5, "0", {"text-anchor": "end", "font-size": 13}), label(54, Y(top) + 5, num(top, 1), {"text-anchor": "end", "font-size": 13}), ...(Y(low) - Y(0) > 18 ? [label(54, Y(low) + 5, num(low, 1), {"text-anchor": "end", "font-size": 13})] : []),
      ...[0.1, 1, 10, 100].map((v, i) => label(X(i - 1), 224, v, {"text-anchor": "middle", "font-size": 13})), label(425, 244, "length of the step", {"text-anchor": "end", "font-size": 13}),
      path(forecast, ORANGE, "6 4"), path(truth, BLUE), svg("circle", {cx: X(far.value), cy: Y(gain), r: 6, fill: BLUE}), label(68, 16, "change of the value", {style: `fill:${BLUE}`, "font-size": 13}), label(225, 16, "forecast with old visits", {style: `fill:${ORANGE}`, "font-size": 13}));
    node.now = {gain, forecast: hope, kl: change, value: now.v[0]};   // read by the browser test
  }
  const node = frame("Over the edge", said, more, chart, el("div", {class: "cb-controls"}, far.node), el("div", {class: "cb-controls"}, el("label", {}, "Policy ", stage), el("label", {}, "Slope ", source), next, button("Start again", () => { stage.value = "after 300"; source.value = "runs"; far.set({value: 0}); reset(); })));
  stage.value = "after 300";
  prepare();
  return node;
}

// ------------------------------------------------------------------ 3. two climbers
export function twoClimbers(page) {
  const {judge, moves} = world(page), turn = {up: 0, right: 90, down: 180, left: 270}, best = 4.118;
  const map = drawMap(page, "The flat with the policy of the robot that measures its steps in behaviour. An arrow per move, the darker the likelier"), arrows = {};
  for (const r of ROOMS) {
    const [x, y] = map.centre[r];
    arrows[r] = moves.map(a => { const g = svg("path", {d: "M0 -12 V-38 M-6 -30 L0 -38 L6 -30", fill: "none", stroke: "currentColor", "stroke-width": 5, "stroke-linecap": "round", transform: `translate(${x} ${y}) rotate(${turn[a]})`}); map.top.append(g); return g; });
  }
  const chart = svg("svg", {viewBox: "0 0 440 250", role: "img", "aria-label": "The value of A for both robots against the number of steps. The last values are given in the text"});
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  let plain, natural, paths, steps, timer = null;
  const start = choice("Start from", {habit: "the habit", even: "the even policy"}, reset), delta = choice("KL divergence per step", {0.001: "0.001", 0.01: "0.01", 0.1: "0.1"}, reset);
  delta.value = "0.01";
  function go(n) {
    for (let k = 0; k < n; k++) {
      const a = judge(plain), b = judge(natural), often = b.often.reduce((x, y) => x + y);
      plain = shift(plain, a.slope, 0.1);
      const bend = b.often.reduce((s, m, i) => s + m / often * b.p[i].reduce((t, p, j) => t + p * b.advantage[i][j] ** 2, 0), 0);
      natural = shift(natural, b.advantage, bend > 1e-16 ? Math.sqrt(2 * delta.value / bend) : 0);
      steps += 1;
      paths[0].push(judge(plain, false).v[0]); paths[1].push(judge(natural, false).v[0]);
    }
    render();
  }
  const pause = () => { clearInterval(timer); timer = null; play.textContent = "Play"; };
  const play = button("Play", () => {
    if (timer) return pause();
    play.textContent = "Pause";
    timer = setInterval(() => { if (!node.isConnected || steps >= 200) return pause(); go(steps < 40 ? 1 : 5); }, 250);
  });
  function reset() {
    pause();
    plain = natural = page.stages[start.value]; steps = 0;
    const v = judge(plain).v[0];
    paths = [[v], [v]];
    render();
  }
  function render() {
    const p = natural.map(soft), [a, b] = paths.map(x => x.at(-1)), first = paths[1].findIndex(v => v >= 4);
    ROOMS.forEach((r, i) => arrows[r].forEach((g, j) => g.setAttribute("stroke-opacity", (0.04 + 0.96 * p[i][j]).toFixed(3))));
    said.textContent = `${count(steps, "step")}. Measured in behaviour the policy is worth ${num(b)}, with plain steps ${num(a)}.`;
    more.textContent = first >= 0 ? `The first robot reached 4 after ${count(first, "step")}. The best possible is 4.12.` : "The best possible is 4.12.";
    const low = Math.min(...paths[0], ...paths[1], -1), X = n => 50 + 370 * n / Math.max(20, steps), Y = v => 20 + 175 * (best - v) / (best - low);
    const path = (values, color) => svg("path", {d: values.map((v, n) => `${n ? "L" : "M"}${X(n).toFixed(1)} ${Y(v).toFixed(1)}`).join(""), fill: "none", stroke: color, "stroke-width": 2.5});
    chart.replaceChildren(line(50, 195, 425, 195), line(50, 10, 50, 195), line(50, Y(best), 425, Y(best), {"stroke-dasharray": "5 4", "stroke-opacity": 0.5}), label(44, Y(best) + 5, "4.1", {"text-anchor": "end", "font-size": 13}), label(44, Y(low) + 5, num(low, 1), {"text-anchor": "end", "font-size": 13}), label(50, 213, "0", {"text-anchor": "middle", "font-size": 13}), label(420, 213, Math.max(20, steps), {"text-anchor": "end", "font-size": 13}), label(235, 213, "steps", {"text-anchor": "middle", "font-size": 13}),
      path(paths[0], ORANGE), path(paths[1], BLUE), label(60, 240, "plain steps", {style: `fill:${ORANGE}`, "font-size": 13}), label(170, 240, "steps measured in behaviour", {style: `fill:${BLUE}`, "font-size": 13}));
    one.disabled = play.disabled = steps >= 200;
    node.now = {steps, plain: a, natural: b, first};                 // read by the browser test
  }
  const one = button("One step", () => go(1));
  const node = frame("Two climbers", said, more, el("div", {class: "cb-panels"}, map.root, chart), el("div", {class: "cb-controls"}, one, play, button("Start again", reset)), el("div", {class: "cb-controls"}, el("label", {}, "Start from ", start), el("label", {}, "KL divergence per step ", delta)));
  reset();
  return node;
}
