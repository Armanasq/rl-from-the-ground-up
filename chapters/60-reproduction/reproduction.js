// The interactive parts of chapter 60. data/studies.json is written by validate.py. The first part runs the study of 1988 in the browser.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", LAMBDAS = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1];
const average = x => x.reduce((a, b) => a + b, 0) / x.length;

// Solves table @ (0, w, 1) = 0 for the five weights. A state without a visit keeps 0.5.
function settled(table) {
  const m = table.map((row, i) => row[i + 1] === 0 ? [0, 1, 2, 3, 4, 5].map(j => j === i ? 1 : j === 5 ? 0.5 : 0) : [...row.slice(1, 6).map(v => -v), row[6]]);
  for (let i = 0; i < 5; i++) {
    const p = [0, 1, 2, 3, 4].slice(i).reduce((a, b) => Math.abs(m[b][i]) > Math.abs(m[a][i]) ? b : a);
    [m[i], m[p]] = [m[p], m[i]];
    for (let r = 0; r < 5; r++) if (r !== i) { const f = m[r][i] / m[i][i]; for (let j = i; j < 6; j++) m[r][j] -= f * m[i][j]; }
  }
  return m.map((row, i) => row[5] / row[i]);
}

// One study: 100 training sets of some walks each. Returns the mean error for each lambda.
export function study(walks, random = Math.random, sets = 100) {
  const errors = LAMBDAS.map(() => []);
  for (let s = 0; s < sets; s++) {
    const tables = LAMBDAS.map(() => Array.from({length: 5}, () => Array(7).fill(0)));
    for (let k = 0; k < walks; k++) {
      const traces = LAMBDAS.map(() => Array(5).fill(0));
      for (let now = 3; now > 0 && now < 6;) {
        const next = now + (random() < 0.5 ? -1 : 1);
        LAMBDAS.forEach((lambda, l) => {
          const trace = traces[l];
          for (let i = 0; i < 5; i++) { trace[i] = lambda * trace[i] + (i === now - 1); tables[l][i][next] += trace[i]; tables[l][i][now] -= trace[i]; }
        });
        now = next;
      }
    }
    tables.forEach((t, l) => errors[l].push(Math.sqrt(average(settled(t).map((w, i) => (w - (i + 1) / 6) ** 2)))));
  }
  return errors.map(average);
}

const points = (xs, ys, X, Y) => xs.map((x, i) => `${X(x)},${Y(ys[i])}`).join(" ");
function axes(X, Y, xs, ys, bottom, name) {
  return [line(X(0) - 12, bottom, X(1) + 12, bottom), ...xs.map(v => label(X(v), bottom + 19, num(v, 1), {"text-anchor": "middle", "font-size": 13})), label(X(1) + 12, bottom + 36, name, {"text-anchor": "end", "font-size": 13}),
    ...ys.flatMap(v => [label(X(0) - 18, Y(v) + 5, v.toFixed(2), {"text-anchor": "end", "font-size": 13}), line(X(0) - 12, Y(v), X(1) + 12, Y(v), {"stroke-opacity": .15})])];
}
const dots = (xs, ys, X, Y) => xs.map((x, i) => svg("circle", {class: "printed", cx: X(x), cy: Y(ys[i]), r: 4.5, fill: ORANGE}));

// ------------------------------------------------------------------ 1. the study of 1988 once more
export function again(page, random = Math.random) {
  const printed = page.published["3"];
  let ours = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), detail = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 262", role: "img", "aria-label": "Error against lambda, the printed dots of 1988 and one line for each repeated study; the values at both ends are given in the text"});
  const X = v => 62 + 350 * v, Y = v => 220 - 1000 * (v - 0.08);
  const run = n => { for (let k = 0; k < n; k++) ours.push(study(10, random)); render(); };
  function render() {
    const last = ours.at(-1);
    chart.replaceChildren(...axes(X, Y, LAMBDAS, [0.1, 0.15, 0.2, 0.25], 220, "λ"),
      ...ours.slice(-200, -1).map(y => svg("polyline", {fill: "none", stroke: BLUE, "stroke-opacity": .25, points: points(LAMBDAS, y, X, Y)})),
      ...(last ? [svg("polyline", {fill: "none", stroke: BLUE, "stroke-width": 3, points: points(LAMBDAS, last, X, Y)})] : []),
      svg("polyline", {fill: "none", stroke: ORANGE, points: points(LAMBDAS, printed, X, Y)}), ...dots(LAMBDAS, printed, X, Y));
    said.textContent = last ? `Study ${ours.length}: ${last[0].toFixed(3)} at λ = 0 and ${last[6].toFixed(3)} at λ = 1.` : "Orange are the seven printed dots. How close will a new study come?";
    const reach = i => ours.filter(y => y[i] >= printed[i]).length;
    detail.textContent = `Printed: ${printed[0].toFixed(3)} and ${printed[6].toFixed(3)}. ` + (last ? `In ${reach(0)} of ${count(ours.length, "study").replace("studys", "studies")} the error at λ = 0 was as high as the printed one, at λ = 1 in ${reach(6)}.` : "");
    node.ours = ours;                                            // read by the browser test
  }
  const node = frame("The study of 1988 once more", el("div", {class: "cb-controls"}, button("Run one study", () => run(1)), button("Run 50 studies", () => run(50)), button("Start again", () => { ours = []; render(); })), said, chart, detail);
  render();
  return node;
}

// ------------------------------------------------------------------ 2. one change at a time
const WORDS = {"stops early": "Stop early", "stops early, starts at 0": "Stop early, start at 0", "one root over all sets": "One root over all sets", "largest error of the five": "Largest error", "no walk above 20 moves": "No long walks", "trace set to 1": "Trace set to 1", "weights change after each move": "Change after each move"};
export function causes(page) {
  let chosen = "10 walks";
  const tried = new Set();
  const said = el("p", {class: "big", "aria-live": "polite"}), detail = el("p"), record = el("p");
  const charts = [["3", page.lambda3, "Figure 3, repeated presentation"], ["5", page.lambda5, "Figure 5, one presentation"]].map(([key, xs, title]) => ({key, xs, title, node: svg("svg", {viewBox: "0 0 330 262", role: "img", "aria-label": `${title}: the printed dots, and the mean and the middle 95 % of 1000 repeated studies; the verdict is given in the text`})}));
  const walks = slider("Walks in a training set", 3, 10, 1, 10, v => { chosen = `${v} walks`; render(); });
  const buttons = Object.entries(WORDS).map(([name, words]) => [name, button(words, () => { chosen = chosen === name ? "10 walks" : name; walks.set({value: 10}); render(); })]);
  const X = v => 55 + 255 * v, Y = v => 220 - 1000 * (v - 0.08);
  function render() {
    const row = page.rows[chosen];
    buttons.forEach(([name, b]) => b.setAttribute("aria-pressed", name === chosen));
    for (const {key, xs, title, node} of charts) {
      const y = row[key], high = v => Math.min(v, 0.285);
      node.replaceChildren(...axes(X, Y, key === "3" ? xs : [0, 0.2, 0.4, 0.6, 0.8, 1], [0.1, 0.15, 0.2, 0.25], 220, "λ"), label(8, 14, title, {"font-size": 14}),
        ...(y ? [svg("polygon", {fill: BLUE, "fill-opacity": .25, points: `${points(xs, y.map(v => high(v[1])), X, Y)} ${points([...xs].reverse(), y.map(v => high(v[2])).reverse(), X, Y)}`}), svg("polyline", {fill: "none", stroke: BLUE, "stroke-width": 2.5, points: points(xs, y.map(v => high(v[0])), X, Y)})] : [label(80, 120, "does not concern this figure", {"font-size": 13})]),
        ...dots(xs, page.published[key], X, Y));
    }
    if (chosen !== "10 walks") tried.add(chosen);
    const verdict = key => row.fits[key] ? (row.fits[key].agrees ? "agrees" : "does not agree") : "is not touched";
    const both = row.fits["3"]?.agrees && row.fits["5"]?.agrees;
    said.textContent = both ? "Both figures agree." : `Figure 3 ${verdict("3")}, figure 5 ${verdict("5")}.`;
    const at = (key, i) => row[key] ? `${row[key][i][0].toFixed(3)}, printed ${page.published[key][i].toFixed(3)}` : "";
    detail.textContent = [row["3"] ? `Figure 3 at λ = 0: ${at("3", 0)}.` : "", row["5"] ? `Figure 5 at λ = 0.3: ${at("5", 3)}.` : ""].join(" ");
    record.textContent = chosen === "10 walks" ? "This is the program as the paper describes it. Change one thing." : `Changed: ${chosen}. ${count(tried.size, "change")} tried so far.`;
  }
  const node = frame("One change at a time", el("div", {class: "cb-controls"}, walks.node), el("div", {class: "cb-controls"}, ...buttons.map(b => b[1])), record, el("div", {class: "cb-panels"}, ...charts.map(c => c.node)), said, detail);
  render();
  return node;
}
