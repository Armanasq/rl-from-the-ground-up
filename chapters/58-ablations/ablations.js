// The interactive parts of chapter 58. data/parts.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const PARTS = ["big step", "falling step", "exploration", "expected target"];
const average = x => x.reduce((a, b) => a + b, 0) / x.length;

// ------------------------------------------------------------------ 1. which parts does the learner need?
export function partsGame(page) {
  const LIMIT = 6;
  let tests, open;
  const boxes = PARTS.map(name => el("input", {type: "checkbox", "aria-label": name, onchange: () => render()}));
  const said = el("p", {class: "big", "aria-live": "polite"}), left = el("p", {"aria-live": "polite"}), table = el("div"), answer = el("p");
  const key = () => boxes.map(b => +b.checked).join("");
  const names = k => PARTS.filter((_, i) => k[i] === "1").join(", ") || "no part";
  const test = button("Test this learner", () => { tests.push(key()); render(); });
  const show = button("Show all sixteen", () => { open = true; render(); });
  const start = () => { tests = []; open = false; boxes.forEach(b => b.checked = false); render(); };
  function render() {
    const last = tests.at(-1), rows = open ? Object.keys(page.parts).sort((a, b) => page.parts[b] - page.parts[a]) : tests;
    said.textContent = last ? `With ${names(last)} the score is ${num(page.parts[last])}.` : "Choose parts and test the learner.";
    left.textContent = open ? "" : `${count(LIMIT - tests.length, "test")} left. Then decide: which parts would you keep?`;
    test.disabled = open || tests.length >= LIMIT || tests.includes(key());
    show.disabled = open || !tests.length;
    table.replaceChildren(...(rows.length ? [el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["parts", "score"].map(t => el("th", {}, t)))),
      el("tbody", {}, ...rows.map(k => el("tr", {}, el("td", {}, (open && tests.includes(k) ? "tested: " : "") + names(k)), el("td", {}, num(page.parts[k]))))))] : []));
    answer.textContent = open ? "The four best learners are the four with both step parts. With only one of the two, no learner gets above 0.36." : "";
  }
  start();
  return frame("Game: which parts does the learner need?", el("div", {class: "cb-controls"}, ...PARTS.map((name, i) => el("label", {}, boxes[i], ` ${name}`))), el("div", {class: "cb-controls"}, test, show, button("Start again", start)), said, left, table, answer);
}

// ------------------------------------------------------------------ 2. two methods and one budget
export function tuningRace(page, random = Math.random) {
  const METHODS = [["constant", "one setting", BLUE], ["flexible", "three settings", ORANGE]];
  let sessions, last;
  const said = el("p", {class: "big", "aria-live": "polite"}), detail = el("p"), total = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 210", role: "img", "aria-label": "The trials of both methods, step size against tuning score; the winners are named in the text"});
  const budget = slider("Trials per method", 1, 100, 1, 3, () => start());
  function session() {
    return Object.fromEntries(METHODS.map(([name]) => {
      const p = page.pools[name], tried = Array.from({length: budget.value}, () => Math.floor(random() * p.tuned.length));
      const winner = tried.reduce((a, b) => p.tuned[b] > p.tuned[a] ? b : a);
      return [name, {tried, winner, tuned: p.tuned[winner], fresh: p.fresh[winner]}];
    }));
  }
  const go = k => () => { for (let i = 0; i < k; i++) sessions.push(last = session()); render(); };
  const start = () => { sessions = []; last = null; render(); };
  function render() {
    const X = a => 40 + 380 * (Math.log(a) - Math.log(0.01)) / Math.log(100), Y = v => 175 - 130 * (Math.max(-0.2, v) + 0.2) / 1.2;
    chart.replaceChildren(line(40, 175, 425, 175), line(40, 30, 40, 175), ...[0, 0.5, 1].map(v => label(34, Y(v) + 4, num(v), {"text-anchor": "end", "font-size": 12})), ...[0.01, 0.1, 1].map(a => label(X(a), 191, a, {"text-anchor": "middle", "font-size": 12})),
      label(425, 206, "step size", {"text-anchor": "end", "font-size": 12}), ...METHODS.map(([, text, colour], i) => label(50 + 130 * i, 16, text, {style: `fill: ${colour}`})),
      ...(last ? METHODS.flatMap(([name, , colour]) => { const p = page.pools[name], r = last[name]; return [...r.tried.map(i => svg("circle", {cx: X(p.alpha[i]), cy: Y(p.tuned[i]), r: 3.5, fill: colour, "fill-opacity": .5})), svg("circle", {cx: X(p.alpha[r.winner]), cy: Y(p.tuned[r.winner]), r: 8, fill: "none", stroke: colour, "stroke-width": 2.5})]; }) : []));
    if (!last) { said.textContent = `Each method gets ${count(budget.value, "trial")}. Which one will win?`; detail.textContent = "A dot is one trial with its tuning score, the mean of 10 runs. The ring marks the best trial of each method."; total.textContent = ""; return; }
    const [a, b] = METHODS.map(([name]) => last[name]);
    said.textContent = Math.abs(a.fresh - b.fresh) < 0.005 ? "In this session both are equally good." : `In this session the method with ${a.fresh > b.fresh ? "one setting" : "three settings"} is better.`;
    detail.textContent = `Tuning scores of the winners: one setting ${num(a.tuned)}, three settings ${num(b.tuned)}. The same winners in 50 fresh runs: ${num(a.fresh)} and ${num(b.fresh)}.`;
    const mean = (name, k) => num(average(sessions.map(s => s[name][k])), 3);
    total.textContent = `Average of ${count(sessions.length, "session")} with fresh runs: one setting ${mean("constant", "fresh")}, three settings ${mean("flexible", "fresh")}. In the tuning runs they looked like ${mean("constant", "tuned")} and ${mean("flexible", "tuned")}.`;
  }
  const node = frame("Two methods, one budget", el("div", {class: "cb-controls"}, budget.node), el("div", {class: "cb-controls"}, button("One tuning session", go(1)), button("1000 sessions", go(1000)), button("Start again", start)), said, chart, detail, total);
  start();
  return node;
}
