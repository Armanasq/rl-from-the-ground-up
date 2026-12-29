// The interactive parts of chapter 42. data/caution.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"
import {arrows} from "../05-decisions/decisions.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const table = (head, rows) => el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...head.map(t => el("th", {}, t)))), el("tbody", {}, ...rows.map(cells => el("tr", {}, ...cells.map(t => el("td", {}, String(t)))))));

// ------------------------------------------------------------------ 1. how far may the robot leave the log?
export function leash(page, random = Math.random) {
  let order, round, open, lost;
  const row = (log, keep) => log.rows.find(r => Math.abs(r[0] - keep) < 1e-9), miss = r => page.best - r[3];
  const said = el("p", {class: "big", "aria-live": "polite"}), told = el("p"), stage = el("div"), records = el("div"), so = el("p", {"aria-live": "polite"});
  const share = slider("Smallest share", 0, 1, 0.1, 0.5, () => render());
  const go = button("Let the robot drive", () => {
    const log = page.logs[order[round]];
    open = true;
    lost.push([share.value, 0, 1].map(k => miss(row(log, k))));
    render();
  });
  const next = button("Next log", () => { round += 1; if (round === order.length) start(); else { open = false; render(); } });
  function start() {
    order = page.logs.map((_, i) => [random(), i]).sort((a, b) => a[0] - b[0]).map(p => p[1]);
    round = 0; open = false; lost = [];
    render();
  }
  function render() {
    const log = page.logs[order[round]], [keep, best, promise, gets] = row(log, share.value);
    said.textContent = open ? `The table promised ${num(promise)} points. The robot gets ${num(gets)}. The best possible is ${num(page.best)}.` : `The table promises ${num(promise)} points from room A.`;
    told.textContent = `Log ${round + 1} of ${order.length} has ${log.runs} runs. Its driver got ${num(log.got)} points per run. ${keep === 0 ? "Every action with a record is allowed." : keep === 1 ? "Only the most frequent action of each room is allowed." : `Actions with less than ${num(keep, 1)} times the records of the most frequent one are forbidden.`}`;
    stage.replaceChildren(arrows(page, {s: 3, x: -10, c: 10}, Object.fromEntries(page.rooms.map((r, i) => [r, best[i]]))));
    records.replaceChildren(table(["room", ...page.moves], page.rooms.map((r, i) => [r, ...log.count[i]])));
    go.disabled = open; next.disabled = !open;
    next.textContent = round === order.length - 1 ? "Start again" : "Next log";
    const average = i => num(lost.reduce((sum, l) => sum + l[i], 0) / lost.length);
    so.textContent = lost.length ? `Points lost per run against the best, over ${count(lost.length, "log")}. Your choices ${average(0)}, always 0 ${average(1)}, always 1 ${average(2)}.` : "";
  }
  start();
  return frame("Game: how far may the robot leave the log?", said, el("div", {class: "cb-controls"}, share.node), told, el("div", {class: "cb-panels"}, stage, records), el("div", {class: "cb-controls"}, go, next), so);
}

// ------------------------------------------------------------------ 2. a lucky record or a good find
const USUAL = 2, RARE = 5;
export function settle(alpha, share) {                              // the resting point of the CQL loss for two actions, by halving
  let low = -60, high = 60;
  const at = d => { const p = 1 / (1 + Math.exp(d)); return [USUAL - alpha * ((1 - p) / (1 - share) - 1), RARE - alpha * (p / share - 1)]; };      // d = usual - rare
  for (let k = 0; k < 100; k++) { const d = (low + high) / 2, [a, b] = at(d); if (a - b > d) low = d; else high = d; }
  return at((low + high) / 2);
}
export function lucky() {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const alpha = slider("Caution α", 0, 1, 0.02, 0.1, () => render()), rare = slider("Records of the rare action, out of 100", 1, 50, 1, 5, () => render());
  const chart = svg("svg", {viewBox: "0 0 440 170", role: "img", "aria-label": "Values of the two actions before and after pushing, also given in the text"});
  const X = v => 150 + 34 * Math.max(-3, Math.min(8, v)), node = frame("One room, two actions", said, el("div", {class: "cb-controls"}, alpha.node, rare.node), chart, more);
  function render() {
    const share = rare.value / 100, [a, b] = settle(alpha.value, share), takesRare = b > a;
    const turn = share === 0.5 ? Infinity : (RARE - USUAL) / (0.5 * (1 / share - 1 / (1 - share)));
    said.textContent = `Usual action ${num(a)}, rare action ${num(b)}. The robot takes the ${takesRare ? "rare" : "usual"} one.`;
    more.textContent = `${turn < 1000 ? `The two change places at α = ${num(turn)}. ` : "With equal shares no α changes the order. "}`
      + `If the rare action is really worth 5, this choice loses ${takesRare ? 0 : 3} points. If its records were luck and it is worth 0, this choice loses ${takesRare ? 2 : 0}.`;
    chart.replaceChildren(line(X(0), 8, X(0), 150), label(X(0), 166, "0", {"text-anchor": "middle"}), label(X(5), 166, "5", {"text-anchor": "middle"}),
      ...[["usual", USUAL, a, BLUE, 14], ["rare", RARE, b, ORANGE, 86]].flatMap(([name, log, now, colour, y]) => [
        label(4, y + 28, name), svg("rect", {x: X(0), y, width: X(log) - X(0), height: 18, fill: "none", stroke: "currentColor", "stroke-dasharray": "4 3"}), label(X(log) + 6, y + 15, "log", {"font-size": 13}),
        svg("rect", {x: Math.min(X(0), X(now)), y: y + 24, width: Math.abs(X(now) - X(0)), height: 24, fill: colour})]));
  }
  render();
  return node;
}
