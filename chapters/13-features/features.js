// The interactive parts of chapter 13. data/corridor.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", SIZES = [[0.5, "1/2"], [0.25, "1/4"], [0.2, "1/5"], [0.125, "1/8"], [0.1, "1/10"], [0.05, "1/20"], [0.02, "1/50"]];

// ------------------------------------------------------------------ 1. which features need the fewest lessons?
export function lessonsGame(page, random = Math.random) {
  const GOAL = 0.15, LIMIT = 1000, truth = x => { const a = x * 100, i = Math.min(99, Math.floor(a)); return page.curve[i] + (a - i) * (page.curve[i + 1] - page.curve[i]); };
  const at = [...Array(200)].map((_, i) => (i + 0.5) / 200);
  let w, n, last, done, best = null, open = false;
  const size = el("select", {"aria-label": "Length of a piece"}, ...SIZES.map(([v, t]) => el("option", {value: v}, t))), grids = el("select", {"aria-label": "Number of grids"}, el("option", {value: 1}, "1 grid"), el("option", {value: 8}, "8 shifted grids"));
  size.value = "0.5";
  const active = x => { const d = +size.value, k = Math.round(1 / d); return +grids.value === 1 ? [Math.min(k - 1, Math.floor(x / d + 1e-9))] : [...Array(8)].map((_, g) => g * (k + 1) + Math.floor(x / d + g / 8 + 1e-9)); };
  const value = x => active(x).reduce((sum, i) => sum + (w[i] || 0), 0), worst = () => Math.max(...at.map(x => Math.abs(value(x) - truth(x))));
  function lesson() {
    const x = at[Math.floor(random() * 200)], error = truth(x) - value(x), on = active(x);
    on.forEach(i => { w[i] = (w[i] || 0) + 0.5 * error / on.length; });
    n += 1; last = x; done = worst() < GOAL;
    if (done && (best === null || n < best.n)) best = {n, name: `${grids.selectedOptions[0].textContent} with pieces of ${size.selectedOptions[0].textContent}`};
  }
  const said = el("p", {class: "big", "aria-live": "polite"}), record = el("p", {"aria-live": "polite"}), answer = el("div");
  const chart = svg("svg", {viewBox: "0 0 440 200", role: "img", "aria-label": "The right value curve of the corridor and the learned one; the largest difference is given in the text"});
  const run = k => () => { for (let i = 0; i < k && !done && n < LIMIT; i++) lesson(); render(); };
  const one = button("One lesson", run(1)), ten = button("10 lessons", run(10)), all = button("Until it is good", run(LIMIT));
  const show = button("Show typical numbers", () => { open = true; render(); });
  const start = () => { w = {}; n = 0; last = null; done = false; render(); };
  size.addEventListener("change", start); grids.addEventListener("change", start);
  function render() {
    const X = x => 20 + 400 * x, Y = v => 100 - 88 * Math.max(-1.1, Math.min(1.1, v)), path = f => at.map((x, i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(f(x)).toFixed(1)}`).join("");
    chart.replaceChildren(line(20, 100, 420, 100), label(20, 14, "right values", {style: `fill: ${BLUE}`}), label(120, 14, "learned", {style: `fill: ${ORANGE}`}), label(20, 196, "left exit, −1"), label(420, 196, "right exit, 1", {"text-anchor": "end"}),
      svg("path", {d: path(truth), fill: "none", stroke: BLUE, "stroke-width": 2}), svg("path", {d: path(value), fill: "none", stroke: ORANGE, "stroke-width": 2.5}), ...(last === null ? [] : [svg("circle", {cx: X(last), cy: Y(value(last)), r: 5, class: "robot"})]));
    said.textContent = n === 0 ? `Each lesson tells the learner the right value of one random place. Goal: no place wrong by more than ${GOAL}.` : done ? `Good enough after ${count(n, "lesson")}.` : n >= LIMIT ? `Not good enough after ${LIMIT} lessons. The largest error is ${num(worst())}.` : `${count(n, "lesson")}, largest error ${num(worst())}`;
    record.textContent = best ? `Your record: ${count(best.n, "lesson")}, ${best.name}. Luck plays a part, so try a good setting more than once.` : "";
    one.disabled = ten.disabled = all.disabled = done || n >= LIMIT;
    show.disabled = open || !n;
    if (open && !answer.childNodes.length) answer.append(el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["pieces of", "1 grid", "8 shifted grids"].map(t => el("th", {}, t)))),
      el("tbody", {}, ...SIZES.map(([v, t]) => el("tr", {}, el("td", {}, t), ...[1, 8].map(g => { const m = page.lessons[`${g} ${v}`]; return el("td", {}, m > LIMIT ? "never" : num(m, 0)); }))))), el("p", {}, "Median number of lessons in 60 repetitions."));
  }
  start();
  return frame("Game: teach a curve with few lessons", said, el("div", {class: "cb-controls"}, el("label", {}, "Pieces of ", size), el("label", {}, "Features ", grids)), chart, el("div", {class: "cb-controls"}, one, ten, all, button("Start again", start), show), record, answer);
}

// ------------------------------------------------------------------ 2. two rooms and one weight
export function twoRooms() {
  let w, rounds, path;
  const said = el("p", {class: "big", "aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 170", role: "img", "aria-label": "The weight after each round; the last value is given in the text"});
  const k = slider("Updates in room 1 per round", 0, 15, 1, 12), alpha = slider("α", 0.01, 0.2, 0.01, 0.1), gamma = slider("γ", 0, 1, 0.05, 0.9);
  const start = () => { w = 1; rounds = 0; path = [1]; render(); };
  const go = m => () => { for (let i = 0; i < m; i++) { for (let j = 0; j < k.value; j++) w += alpha.value * (gamma.value * 2 * w - w); w += alpha.value * (0 - 2 * w) * 2; path.push(w); rounds += 1; } render(); };
  function render() {
    const show = path.slice(-61), top = Math.max(1, ...show), X = i => 50 + 370 * i / 60, Y = v => 145 - 120 * v / top, text = v => v >= 1e4 || (v > 0 && v < 0.01) ? v.toExponential(1).replace("e+", " × 10^").replace("e-", " × 10^−") : num(v);
    chart.replaceChildren(line(50, 145, 430, 145), line(50, 20, 50, 145), label(46, 30, text(top), {"text-anchor": "end", "font-size": 11}), label(46, 149, "0", {"text-anchor": "end", "font-size": 11}), label(430, 163, `rounds ${rounds - show.length + 1} to ${rounds}`, {"text-anchor": "end"}),
      svg("path", {d: show.map((v, i) => `${i ? "L" : "M"}${X(i).toFixed(1)} ${Y(v).toFixed(1)}`).join(""), fill: "none", stroke: ORANGE, "stroke-width": 2.5}));
    said.textContent = rounds === 0 ? "The weight starts at 1. The right weight is 0." : `After ${count(rounds, "round")} the weight is ${text(w)}. Room 1 is said to be worth ${text(w)} and room 2 ${text(2 * w)}. ` + (w > path[path.length - 2] ? "It is growing." : "It is shrinking.");
    ten.disabled = w > 1e12;
  }
  const ten = button("10 rounds", go(10)), node = frame("Two rooms, one weight", el("div", {class: "cb-controls"}, k.node, alpha.node, gamma.node), chart, said, el("div", {class: "cb-controls"}, button("One round", go(1)), ten, button("Start again", start)));
  start();
  return node;
}
