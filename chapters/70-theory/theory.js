// The interactive parts of chapter 70. data/theory.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a";
const poly = (points, attrs) => svg("polyline", {points: points.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" "), fill: "none", "stroke-width": 2.5, ...attrs});

// chances of 0..n successes, and the chance to take the worse of two sockets after n visits to each
function successes(n, p) {
  let row = [1];
  for (let i = 0; i < n; i++) { const next = new Array(row.length + 1).fill(0); row.forEach((x, k) => { next[k] += x * (1 - p); next[k + 1] += x * p; }); row = next; }
  return row;
}
export function wrong(n, bad, good) {
  const b = successes(n, bad), g = successes(n, good);
  let below = 0, sum = 0;
  for (let k = 0; k <= n; k++) { sum += b[k] * (below + g[k] / 2); below += g[k]; }
  return sum;
}
const atMost = (n, bad, good) => Math.exp(-n * (good - bad) ** 2);
const atLeast = (n, bad, good) => (Math.sqrt(bad * good) + Math.sqrt((1 - bad) * (1 - good))) ** (4 * n) / 4;

// ------------------------------------------------------------------ 1. which socket is better?
export function socketGame() {
  const ROUNDS = 6;
  let round, seen, n, good, history;
  const said = el("p", {class: "big", "aria-live": "polite"}), state = el("p", {"aria-live": "polite"}), past = el("p", {"aria-live": "polite"});
  const try1 = button("1 visit to each", () => visit(1)), try10 = button("10 visits to each", () => visit(10));
  const left = button("Take the left one", () => take(0)), right = button("Take the right one", () => take(1));
  function visit(k) {
    for (let i = 0; i < k; i++) for (const side of [0, 1]) seen[side] += Math.random() < (side === good ? 0.6 : 0.5);
    n += k;
    said.textContent = `Round ${round} of ${ROUNDS}.`;
    render();
  }
  function take(side) {
    const right_ = side === good, gain = (right_ ? 500 : 0) - 2 * n;
    history.push({n, right: right_, gain});
    const report = `${right_ ? "Right, it was the better one." : "Wrong, the other one is better."} This round brings ${right_ ? 500 : 0} − ${2 * n} = ${num(gain, 0)}.`;
    if (round === ROUNDS) {
      round += 1;
      const mean = history.reduce((a, h) => a + h.gain, 0) / ROUNDS;
      said.textContent = `${report} Your average over ${ROUNDS} rounds is ${num(mean, 0)}.`;
      state.textContent = "If the number of visits is fixed beforehand, 29 to each socket are best. They bring 331 on average, and the choice is wrong in 22 of 100 rounds.";
    } else { deal(); said.textContent = `${report} Round ${round} of ${ROUNDS}, with two new sockets.`; }
    render();
  }
  function deal() { round += 1; seen = [0, 0]; n = 0; good = Math.random() < 0.5 ? 0 : 1; }
  function render() {
    const over = round > ROUNDS;
    for (const b of [try1, try10, left, right]) b.disabled = over;
    if (!over) state.textContent = n ? `After ${count(n, "visit")} to each, the left socket worked ${seen[0]} times and the right one ${seen[1]} times. Cost so far ${2 * n}.` : "No visits yet.";
    past.textContent = history.length ? `So far: ${history.map(h => `${h.n} visits ${h.right ? "right" : "wrong"}`).join(", ")}.` : "";
  }
  function start() { round = 0; history = []; deal(); said.textContent = `Round 1 of ${ROUNDS}. One socket works in 60 % of the visits, the other in 50 %. Which one is better? A visit costs 1, the right answer brings 500.`; render(); }
  const node = frame("Game: which socket is better?", said, state, el("div", {class: "cb-controls"}, try1, try10), el("div", {class: "cb-controls"}, left, right), past, el("div", {class: "cb-controls"}, button("Start again", start)));
  start();
  return node;
}

// ------------------------------------------------------------------ 2. between two bounds
export function twoBounds() {
  const said = el("p", {class: "big", "aria-live": "polite"}), root = svg("svg", {viewBox: "0 0 620 290", role: "img", "aria-label": "Chance of the wrong choice against the number of visits, with an upper and a lower bound; the values for your number of visits are given in the text"});
  const X = n => 62 + 1.33 * n, Y = p => 20 - 58 * Math.log10(Math.max(p, 1e-4));
  const gap = slider("Better socket works in % of the visits, the other in 50 %", 55, 90, 5, 60, () => draw()), visits = slider("Visits to each", 5, 400, 5, 100, () => draw());
  const grid = [1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 95, 125, 160, 200, 250, 300, 350, 400];
  const percent = p => p < 0.0005 ? "less than 0.1 %" : `${num(100 * p, 1)} %`;
  function draw() {
    const good = gap.value / 100, n = visits.value, now = wrong(n, 0.5, good);
    const curve = (f, attrs) => poly(grid.map(k => [k, f(k, 0.5, good)]).filter(([, p]) => p >= 1e-4).map(([k, p]) => [X(k), Y(p)]), attrs);
    root.replaceChildren(line(62, 252, 600, 252), line(62, 20, 62, 252), ...[1, 0.1, 0.01, 0.001, 0.0001].map(p => label(56, Y(p) + 5, `${100 * p} %`, {"text-anchor": "end", "font-size": 13})), ...[0, 100, 200, 300, 400].map(k => label(X(k), 270, k, {"text-anchor": "middle", "font-size": 13})), label(600, 287, "visits to each socket", {"text-anchor": "end", "font-size": 13}),
      line(X(n), 20, X(n), 252, {"stroke-dasharray": "5 4"}), curve(atMost, {stroke: ORANGE}), curve(wrong, {stroke: BLUE}), curve(atLeast, {stroke: GREY}),
      label(430, 40, "promise, at most", {style: `fill: ${ORANGE}`, "font-size": 14}), label(430, 60, "exact", {style: `fill: ${BLUE}`, "font-size": 14}), label(430, 80, "no rule is better than this", {style: `fill: ${GREY}`, "font-size": 14}));
    said.textContent = `After ${n} visits to each, the choice is wrong in ${percent(now)} of the cases. Hoeffding promises at most ${percent(atMost(n, 0.5, good))}, and no rule can get below ${percent(atLeast(n, 0.5, good))}.`;
  }
  draw();
  return frame("One chance between two bounds", el("div", {class: "cb-controls"}, gap.node, visits.node), said, root);
}

// ------------------------------------------------------------------ 3. hope in a row of doors
export function lockWalk(page) {
  const names = {"bonus of the proof": "the bonus of the proof", "a tenth of it": "a tenth of the bonus", "a drawn world": "a drawn world", "no bonus": "no bonus"}, LAST = 19999;
  let i = 0, timer = null;
  const choose = el("select", {"aria-label": "Learner"}, ...Object.entries(names).map(([k, v]) => el("option", {value: k}, v)));
  const said = el("p", {class: "big", "aria-live": "off"}), more = el("p");
  const doors = svg("svg", {viewBox: "0 0 620 150", role: "img", "aria-label": "Eight doors with two buttons each. A tall bar means much doubt about a button. The right button of a door is outlined; the number of tries stands below"});
  const chart = svg("svg", {viewBox: "0 0 620 210", role: "img", "aria-label": "The hoped-for and the true chance to open the lock, against the number of runs; the last values are given in the text"});
  const X = k => 50 + 555 * Math.log10(k + 1) / Math.log10(LAST + 1), Y = p => 175 - 150 * p;
  const doubt = (n, how) => how === "bonus of the proof" || how === "a tenth of it" ? (n ? Math.min(1, (how === "a tenth of it" ? 0.1 : 1) * Math.sqrt(page.log / (2 * n))) : 1) : null;
  function render() {
    const how = choose.value, rows = page.frames[how], [k, tried, hope, truth] = rows[i], seen = rows.slice(0, i + 1);
    doors.replaceChildren(...page.code.flatMap((right, d) => [0, 1].flatMap(b => {
      const x = 14 + 76 * d + 34 * b, n = tried[2 * d + b], bar = doubt(n, how) ?? 0;
      return [svg("rect", {x, y: 20, width: 26, height: 90, fill: "none", stroke: b === right ? ORANGE : GREY, "stroke-width": b === right ? 3 : 1}), svg("rect", {x: x + 3, y: 107 - 84 * bar, width: 20, height: 84 * bar, fill: BLUE, "fill-opacity": 0.6}), label(x + 13, 126, n, {"text-anchor": "middle", "font-size": n > 9999 ? 10 : 12})];
    })), ...page.code.map((_, d) => label(43.5 + 76 * d, 146, `door ${d + 1}`, {"text-anchor": "middle", "font-size": 13})));
    chart.replaceChildren(line(50, 175, 605, 175), line(50, 20, 50, 175), line(50, Y(page.best), 605, Y(page.best), {"stroke-dasharray": "5 4"}), label(604, Y(page.best) + 16, "best possible", {"text-anchor": "end", "font-size": 13}), ...[0, 0.5, 1].map(p => label(43, Y(p) + 5, p, {"text-anchor": "end", "font-size": 13})), ...[1, 10, 100, 1000, 10000].map(r => label(X(r - 1), 193, r, {"text-anchor": "middle", "font-size": 13})), label(605, 207, "run", {"text-anchor": "end", "font-size": 13}),
      poly(seen.map(r => [X(r[0]), Y(r[2])]), {stroke: ORANGE}), poly(seen.map(r => [X(r[0]), Y(r[3])]), {stroke: BLUE}), label(56, 14, "hoped for", {style: `fill: ${ORANGE}`, "font-size": 14}), label(130, 14, "true", {style: `fill: ${BLUE}`, "font-size": 14}));
    said.textContent = `Run ${k + 1}: the plan hopes to open the lock with ${num(hope)} and does so with ${num(truth)}.`;
    more.textContent = truth >= 0.9 * page.best ? `The best possible chance is ${num(page.best)}. This plan is within a tenth of it.` : `The best possible chance is ${num(page.best)}.`;
  }
  const pause = () => { clearInterval(timer); timer = null; play.textContent = "Play"; }, last = () => page.frames[choose.value].length - 1;
  const play = button("Play", () => {
    if (timer) return pause();
    if (i >= last()) i = 0;
    play.textContent = "Pause";
    timer = setInterval(() => { if (!node.isConnected || i >= last()) return pause(); i += 1; render(); }, 90);
  });
  choose.addEventListener("change", () => { pause(); i = 0; render(); });
  const node = frame("Hope in a row of doors", el("div", {class: "cb-controls"}, el("label", {}, "Learner: ", choose)), said, doors, chart, more,
    el("div", {class: "cb-controls"}, play, button("One step", () => { pause(); i = Math.min(last(), i + 1); render(); }), button("To the end", () => { pause(); i = last(); render(); }), button("Start again", () => { pause(); i = 0; render(); })));
  render();
  return node;
}
