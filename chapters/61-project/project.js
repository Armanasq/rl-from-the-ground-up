// The interactive parts of chapter 61. data/page.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", BAD = 0.5;
const percent = v => `${(100 * v).toFixed(v > 0 && v < 0.1 ? 1 : 0)} %`;

// ------------------------------------------------------------------ 1. which run would you stop?
export function stopGame(page, random = Math.random) {
  const ROUNDS = 10, NOW = 19, END = page.runs[0].length - 1;                      // a score after every 50 moves, 20 of them are 1000 moves
  let four, rounds, picked;
  const said = el("p", {class: "big", "aria-live": "polite"}), values = el("p", {"aria-live": "polite"}), record = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 300", role: "img", "aria-label": "The scores of four runs over their moves, one row for each run; the scores at 1000 moves and at the end are given in the text"});
  const stop = [0, 1, 2, 3].map(i => button(`Stop run ${i + 1}`, () => { picked = i; rounds.push(page.runs[four[i]][END] < BAD); render(); }));
  const next = button("Next four runs", () => { deal(); render(); });
  function deal() {
    do four = [0, 1, 2, 3].map(() => Math.floor(random() * page.runs.length));
    while (new Set(four).size < 4 || four.filter(r => page.runs[r][END] < BAD).length !== 1);
    picked = null; node.four = four;
  }
  function start() { rounds = []; deal(); render(); }
  function render() {
    const X = k => 62 + 360 * k / END, open = picked !== null, last = open ? END : NOW, Y = (row, v) => 58 + 68 * row - 44 * Math.max(-0.2, v);
    const poor = four.findIndex(r => page.runs[r][END] < BAD);
    chart.replaceChildren(...four.flatMap((r, row) => {
      const run = page.runs[r];
      return [label(8, Y(row, 0.4), `run ${row + 1}`, {"font-size": 14}), line(X(0), Y(row, 0), X(END), Y(row, 0), {"stroke-opacity": .3}), line(X(0), Y(row, 1), X(END), Y(row, 1), {"stroke-opacity": .15}),
        svg("polyline", {fill: "none", stroke: BLUE, "stroke-width": 2, points: run.slice(0, last + 1).map((v, k) => `${X(k)},${Y(row, v)}`).join(" ")}),
        ...run.slice(0, last + 1).flatMap((v, k) => v < BAD && k > 0 ? [svg("circle", {cx: X(k), cy: Y(row, v), r: 2.6, fill: ORANGE})] : [])];
    }), line(X(NOW), 6, X(NOW), 268, {"stroke-dasharray": "4 4", "stroke-opacity": .6}), label(X(NOW), 288, "1000 moves", {"text-anchor": "middle", "font-size": 13}), label(X(END), 288, "1500", {"text-anchor": "end", "font-size": 13}));
    values.textContent = `Scores after 1000 moves: ${four.map(r => num(page.runs[r][NOW])).join(", ")}.` + (open ? ` At the end: ${four.map(r => num(page.runs[r][END])).join(", ")}.` : "");
    said.textContent = !open ? `Round ${Math.min(rounds.length + 1, ROUNDS)} of ${ROUNDS}. One of these runs will end badly. Which one do you stop?` : picked === poor ? "Right, this run ends badly." : `Run ${picked + 1} ends well. Run ${poor + 1} ends badly.`;
    const right = rounds.filter(Boolean).length, done = rounds.length === ROUNDS;
    record.textContent = !rounds.length ? "" : done ? `Finished. You stopped the bad run in ${count(right, "round")} of ${ROUNDS}. Blind guessing finds it in 2.5 on average.` : `So far: ${right} of ${rounds.length}.`;
    stop.forEach(b => { b.disabled = open; });
    next.disabled = !open || done;
  }
  const node = frame("Game: which run ends badly?", said, chart, values, el("div", {class: "cb-controls"}, ...stop, next, button("Start again", start)), record);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. one setting for six tasks
export function sixTasks(page) {
  const NAMES = {last: "Last table", averaged: "Mean table", cooled: "Cooled step", falling: "Falling step"};
  let learner = "last";
  const said = el("p", {class: "big", "aria-live": "polite"}), detail = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 226", role: "img", "aria-label": "One bar for each of the six tasks with the mean score of 200 runs; the scores are given in the text"});
  const choose = Object.keys(NAMES).map(k => button(NAMES[k], () => { learner = k; render(); }));
  const place = slider("Setting, first to eighth", 1, 8, 1, 1, () => render());
  function render() {
    const settings = Object.keys(page.tuning[learner]).sort((a, b) => a - b), setting = settings[place.value - 1], {mean, bad} = page.tuning[learner][setting];
    const X = v => 90 + 320 * Math.max(-0.2, v), all = mean.reduce((a, b) => a + b, 0) / 6;
    choose.forEach((b, i) => b.setAttribute("aria-pressed", String(Object.keys(NAMES)[i] === learner)));
    chart.replaceChildren(...mean.flatMap((v, i) => [label(82, 28 + 32 * i, page.tasks[i], {"text-anchor": "end", "font-size": 14}),
      svg("rect", {x: Math.min(X(0), X(v)), y: 12 + 32 * i, width: Math.abs(X(v) - X(0)), height: 22, fill: v < BAD ? ORANGE : BLUE, "fill-opacity": .75})]),
      line(X(0), 6, X(0), 204), line(X(1), 6, X(1), 204, {"stroke-dasharray": "4 4", "stroke-opacity": .6}), label(X(0), 220, "0", {"text-anchor": "middle", "font-size": 13}), label(X(1), 220, "1", {"text-anchor": "middle", "font-size": 13}));
    said.textContent = `${NAMES[learner]}, ${learner === "falling" ? "c" : "step size"} = ${setting}: mean over the six tasks ${all.toFixed(3)}.`;
    detail.textContent = `Scores: ${mean.map((v, i) => `${page.tasks[i]} ${num(v)}`).join(", ")}. Below 0.5 are ${percent(bad.reduce((a, b) => a + b, 0) / 6)} of the runs.`;
  }
  const node = frame("One setting for six tasks", el("div", {class: "cb-controls"}, ...choose, place.node), said, chart, detail);
  render();
  return node;
}
