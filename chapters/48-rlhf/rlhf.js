// The interactive parts of chapter 48. data/rounds.json holds what validate.py measured in every round of training.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a";
const percent = p => `${num(100 * p, 1)} %`, signed = v => (v > 0 && num(v) !== "0" ? "+" : "") + num(v);

// ------------------------------------------------------------------ 1. stop in time
export function stopInTime(page, random = Math.random) {
  let run, now, open, last = -1;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), table = el("div");
  const chart = svg("svg", {viewBox: "0 0 440 220", role: "img", "aria-label": "The judge's average score in each round, and after stopping also the share of right answers; the numbers are in the text"});
  const go = n => { now = Math.min(now + n, run.score.length - 1); render(); };
  const five = button("5 more rounds", () => go(5)), one = button("1 more round", () => go(1)), stop = button("Stop here", () => { open = true; render(); });
  function start() { let i; do i = Math.floor(random() * page.length); while (page.length > 1 && i === last); last = i; run = page[i]; now = 0; open = false; node.run = run; render(); }
  function render() {
    const X = i => 40 + 380 * i / (run.score.length - 1), high = Math.max(...run.score) * 1.1, Y = v => 190 - 165 * v / high, Z = p => 190 - 165 * p;
    const curve = (values, scale, colour, n) => svg("polyline", {fill: "none", stroke: colour, "stroke-width": 2.5, points: values.slice(0, n).map((v, i) => `${X(i)},${scale(Math.max(0, v))}`).join(" ")});
    chart.replaceChildren(line(40, 190, 420, 190), ...[0, 25, 50, 75, 100].map(i => label(X(i * (run.score.length - 1) / 100), 207, i * (run.score.length - 1) / 100 | 0, {"text-anchor": "middle", "font-size": 12})), label(420, 219, "round", {"text-anchor": "end", "font-size": 12}),
      curve(run.score, Y, GREY, open ? undefined : now + 1), svg("circle", {cx: X(now), cy: Y(Math.max(0, run.score[now])), r: 5, fill: GREY}), label(44, 14, "judge's score", {"font-size": 13, style: `fill: ${GREY}`}));
    if (open) chart.append(curve(run.right, Z, BLUE), line(X(now), 20, X(now), 190, {"stroke-dasharray": "4 4"}), label(150, 14, "right answers", {"font-size": 13, style: `fill: ${BLUE}`}), ...[0, 0.5, 1].map(p => label(34, Z(p) + 4, `${100 * p}`, {"text-anchor": "end", "font-size": 12, style: `fill: ${BLUE}`})));
    said.textContent = `Round ${now}. The judge's score has changed by ${signed(run.score[now])}.`;
    five.disabled = one.disabled = open || now === run.score.length - 1; stop.disabled = open;
    if (!open) { more.textContent = now ? "Train on, or stop? You will see the share of right answers only after you stop." : `Before the training ${percent(run.right[0])} of the answers are right.`; table.replaceChildren(); return; }
    const best = run.right.indexOf(Math.max(...run.right));
    more.textContent = `You stopped with ${percent(run.right[now])} right answers. The best round was ${best} with ${percent(run.right[best])}. In the last round ${percent(run.right.at(-1))} are right, and the score has changed by ${signed(run.score.at(-1))}.`;
    table.replaceChildren(el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["round", "three answers of the writer"].map(t => el("th", {}, t)))), el("tbody", {}, ...[["your round", now], ["the last one", run.score.length - 1]].map(([name, i]) => el("tr", {}, el("td", {}, name), el("td", {style: "font-family: monospace"}, run.seen[i].join("   ")))))));
  }
  const node = frame("Stop in time", el("div", {class: "cb-controls"}, five, one, stop, button("Another writer", () => start())), said, chart, more, table);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. how much weight for the distance?
export function oneMistake() {
  const p = [0.4, 0.599, 0.001], names = ["right", "wrong", "wrong, but the judge is mistaken"], colours = [BLUE, ORANGE, "#8c2d19"];
  const beta = slider("β", 0.2, 4, 0.05, 4, render), wrong = slider("Score of the mistake", 0, 10, 0.5, 6, render);
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), told = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 150", role: "img", "aria-label": "Shares of the three answers under the best policy; the same numbers are in the text"});
  const policy = (b, r) => { const top = Math.max(...r), w = p.map((x, i) => x * Math.exp((r[i] - top) / b)), z = w.reduce((a, c) => a + c); return w.map(x => x / z); };
  const show = button("Show the best β", () => { const r = [2, 0, wrong.value], all = [...Array(381)].map((_, i) => 0.2 + i / 100), best = all.reduce((a, b) => policy(b, r)[0] > policy(a, r)[0] ? b : a); told.textContent = `Between 0.2 and 4, β = ${num(best)} gives the most right answers, ${percent(policy(best, r)[0])}.`; });
  function render() {
    const r = [2, 0, wrong.value], q = policy(beta.value, r), score = q.reduce((s, x, i) => s + x * r[i], 0), far = q.reduce((s, x, i) => s + (x > 0 ? x * Math.log(x / p[i]) : 0), 0);
    chart.replaceChildren(...q.flatMap((x, i) => { const y = 30 + 44 * i; return [label(4, y - 8, `${names[i]}, score ${num(r[i])}`, {"font-size": 13}), svg("rect", {x: 4, y, width: 360 * x, height: 16, fill: colours[i]}), line(4 + 360 * p[i], y - 3, 4 + 360 * p[i], y + 19, {"stroke-width": 2}), label(10 + 360 * Math.max(x, p[i]), y + 13, percent(x), {"font-size": 13})]; }));
    said.textContent = `${percent(q[0])} right answers`;
    more.textContent = `Average score of the judge ${num(score)}, distance to the reference ${num(far)}. The upright marks are the shares of the reference.`;
    told.textContent = "";
  }
  render();
  return frame("A judge with one mistake", el("div", {class: "cb-controls"}, beta.node, wrong.node, show), said, chart, more, told);
}
