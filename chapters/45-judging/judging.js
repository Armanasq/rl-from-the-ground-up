// The interactive parts of chapter 45. data/judging.json is written by validate.py.
import {drawMap, el, frame, route, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", END = 8, GAMMA = 0.9, MOVES = ["up", "down", "left", "right"], ENDS = ["s", "x", "c"], COLUMN = [0, 1, 2, 0, 2, 0, 1, 2, 3];
const table = (head, rows) => el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...head.map(t => el("th", {}, t)))), el("tbody", {}, ...rows.map(cells => el("tr", {}, ...cells.map(t => el("td", {}, t))))));
const draw = (p, random) => { let u = random(); for (let i = 0; i < p.length; i++) if ((u -= p[i]) < 0) return i; return p.findLastIndex(x => x > 0); };

// ------------------------------------------------------------------ one run of the driver of the log, and four estimates from many runs
export function oneRun(page, random = Math.random) {
  const run = [];
  for (let room = 0; room !== END && run.length < 100;) {
    const action = draw(page.driver[room], random), event = draw(page.chances[room][action], random);
    run.push({room, action, event, reward: page.pays[event], to: page.to[event], ratio: page.ratio[room][action]});
    room = page.to[event];
  }
  return run;
}
export function fitted(page, runs, sees) {
  const n = {}, q = Array.from({length: 9}, () => [0, 0, 0, 0]), steps = runs.flat(), value = q => q.map((row, s) => row.reduce((sum, x, a) => sum + x * page.judged[s][a], 0));
  for (const s of steps) { const cell = sees[s.room] * 4 + s.action, c = n[cell] || (n[cell] = {many: 0, pay: 0, to: Array(9).fill(0)}); c.many++; c.pay += s.reward; c.to[s.to]++; }
  for (let k = 0; k < 100; k++) {
    const v = value(q);
    for (let room = 0; room < END; room++) for (let a = 0; a < 4; a++) { const c = n[sees[room] * 4 + a]; q[room][a] = c ? (c.pay + GAMMA * c.to.reduce((sum, m, t) => sum + m * v[t], 0)) / c.many : 0; }
  }
  return {q, v: value(q)};
}
export function estimates(page, runs) {
  const good = fitted(page, runs, [0, 1, 2, 3, 4, 5, 6, 7, 8]), poor = fitted(page, runs, COLUMN);
  let one = 0, both = 0;
  for (const run of runs) {
    let points = 0, rest = 0;
    for (const s of run.toReversed()) { points = s.reward + GAMMA * points; rest = poor.v[s.room] + s.ratio * (s.reward + GAMMA * rest - poor.q[s.room][s.action]); }
    one += points * run.reduce((w, s) => w * s.ratio, 1); both += rest;
  }
  return [one / runs.length, good.v[0], poor.v[0], both / runs.length];
}

const NAMES = ["one weight per run", "fitted values", "fitted values, sees only columns", "doubly robust, with these poor values"];
const LOOK = [{stroke: ORANGE}, {stroke: BLUE}, {stroke: BLUE, "stroke-dasharray": "3 5"}, {stroke: "currentColor"}];

export function weigh(page, random = Math.random) {
  let runs = [], past = [], open = false;
  const said = el("p", {class: "big", "aria-live": "polite"}), stage = el("div"), more = el("p"), rows = el("div"), chart = el("div");
  const add = n => { for (let i = 0; i < n; i++) runs.push(oneRun(page, random)); past.push([runs.length, estimates(page, runs)]); render(); };
  const reveal = button("Show the true value", () => { open = true; render(); });
  function render() {
    const map = drawMap(page, "The flat with the way of the last run, also given in the text"), run = runs.at(-1);
    if (run) {
      map.top.append(svg("polyline", {points: route(map.centre, [...run.map(s => page.rooms[s.room]), run.at(-1).event >= 8 ? ENDS[run.at(-1).event - 8] : page.rooms[run.at(-1).to]]), class: "path"}));
      const weight = run.reduce((w, s) => w * s.ratio, 1), off = run.find(s => !s.ratio);
      more.textContent = off ? `The last run has the weight 0, because in room ${page.rooms[off.room]} the driver chose ${MOVES[off.action]} and the expert would not.` : `The last run made ${count(run.length, "move")}, all like the expert. Its weight is ${num(weight, 1)}.`;
    } else more.textContent = "The log is empty.";
    stage.replaceChildren(map.root);
    said.textContent = `${count(runs.length, "run")} in the log${runs.length ? `, ${runs.filter(r => r.every(s => s.ratio)).length} with a weight above 0` : ""}`;
    const now = past.at(-1)?.[1];
    rows.replaceChildren(table(["estimate", "points"], [...NAMES.map((name, i) => [name, now ? num(now[i]) : "–"]), ...(open ? [["true value", num(page.truth)]] : [])]));
    const low = -12, high = 14, x = n => 40 + 390 * Math.log10(n) / 4, y = v => 210 - 190 * (Math.min(high, Math.max(low, v)) - low) / (high - low);
    const root = svg("svg", {viewBox: "0 0 450 250", role: "img", "aria-label": "The four estimates against the number of runs; the table gives the last values"});
    root.append(...[-10, 0, 10].map(v => label(34, y(v) + 4, num(v), {"text-anchor": "end", "font-size": 13})), ...[1, 10, 100, 1000, 10000].map(n => label(x(n), 228, String(n), {"text-anchor": "middle", "font-size": 13})), line(40, 210, 430, 210), line(40, 20, 40, 210), label(235, 246, "runs", {"text-anchor": "middle", "font-size": 13}));
    if (open) root.append(line(40, y(page.truth), 430, y(page.truth), {"stroke-opacity": 0.4, "stroke-width": 5}));
    NAMES.forEach((_, i) => root.append(svg("polyline", {points: past.map(([n, e]) => `${x(n)},${y(e[i])}`).join(" "), fill: "none", "stroke-width": 2, ...LOOK[i]})));
    chart.replaceChildren(root, el("p", {}, "Orange: one weight per run. Blue: fitted values, dotted if they see only columns. Black or white: doubly robust."));
    reveal.disabled = open;
    grow.forEach(b => { b.disabled = runs.length >= 9000; });
  }
  const grow = [[1, "One more run"], [10, "Ten more runs"], [100, "100 more runs"], [1000, "1000 more runs"]].map(([n, text]) => button(text, () => add(n)));
  const again = button("Empty the log", () => { runs = []; past = []; open = false; render(); });
  render();
  return frame("Four estimates from one log", said, el("div", {class: "cb-controls"}, ...grow, again, reveal), stage, more, rows, chart);
}

// ------------------------------------------------------------------ both parts wrong
export function twoErrors(page) {
  const said = el("p", {class: "big", "aria-live": "polite"}), rows = el("div"), stage = el("div");
  const values = slider("Mistake in the values, %", 0, 100, 10, 0, () => render()), weights = slider("Mistake in the driver's probabilities, %", 0, 100, 10, 0, () => render());
  function render() {
    const i = values.value / 10, j = weights.value / 10, [q, w, both] = page.exact[i][j], off = v => num(Math.abs(v - page.truth));
    said.textContent = `The doubly robust estimate is ${num(both)} on average. The true value is ${num(page.truth)}.`;
    rows.replaceChildren(table(["estimate", "average", "wrong by"], [["values alone", num(q), off(q)], ["weights for each step", num(w), off(w)], ["doubly robust", num(both), off(both)]]));
    const root = svg("svg", {viewBox: "0 0 330 292", role: "img", "aria-label": "How wrong the doubly robust estimate is for every pair of mistakes; the table gives the chosen pair"});
    page.exact.forEach((row, a) => row.forEach((cell, b) => root.append(svg("rect", {x: 44 + 24 * b, y: 246 - 24 * a, width: 22, height: 22, fill: ORANGE, "fill-opacity": Math.min(1, Math.log1p(Math.abs(cell[2] - page.truth)) / 3).toFixed(3), stroke: "currentColor", "stroke-opacity": a === i && b === j ? 1 : 0.15, "stroke-width": a === i && b === j ? 3 : 1}))));
    root.append(label(176, 288, "mistake in the probabilities", {"text-anchor": "middle", "font-size": 13}), label(0, 0, "mistake in the values", {"text-anchor": "middle", "font-size": 13, transform: "translate(30 138) rotate(-90)"}));
    stage.replaceChildren(root);
  }
  render();
  return frame("Two mistakes", el("div", {class: "cb-controls"}, values.node, weights.node), said, rows, stage, el("p", {}, "A stronger colour means a larger error. Along the lower and the left edge one of the two parts is right."));
}
