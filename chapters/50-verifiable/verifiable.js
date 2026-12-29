// The interactive parts of chapter 50. data/tries.json holds the exact shares of right answers of the writer, data/ways.json answers of trained writers.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const percent = p => `${num(100 * p, 1)} %`;
const average = v => v.reduce((a, b) => a + b, 0) / v.length;
export const bestOf = (shares, n) => average(shares.map(p => 1 - (1 - p) ** n));

// ------------------------------------------------------------------ 1. how many answers are enough?
export function howMany(page, random = Math.random) {
  let shares, solved, n, shown, run = 0, tried = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), history = el("p"), table = el("div");
  const chart = svg("svg", {viewBox: "0 0 440 230", role: "img", "aria-label": "One square for each of 100 sums, blue as soon as one of its answers is right; the count is in the text"});
  const kinds = [["Sums with three digits", "three", 20, 1, 4], ["Sums with four digits", "four", 400, 5, 60]].map(k => [k, button(k[0], () => choose(k))]);
  const many = slider("Answers for each sum", 1, 20, 1, 4, () => { if (shown === null) return; run += 1; shown = null; render(); });
  const go = button("Write them", async () => {
    n = many.value; solved = shares.map(p => 1 + Math.floor(Math.log(1 - random()) / Math.log(1 - Math.min(p, 1 - 1e-12))));      // the number of the first right answer
    const mine = ++run, step = Math.max(1, Math.ceil(n / 20));
    for (shown = 0; shown < n && mine === run;) { shown = Math.min(n, shown + step); render(); await new Promise(r => setTimeout(r, 60)); }
    if (mine !== run) return;
    const good = solved.filter(t => t <= n).length;
    tried.push(`${n} gave ${good}`); render();
  });
  const tell = button("Show the exact numbers", () => {
    let enough = 1; while (bestOf(shares, enough) < 0.99) enough += 1;
    const mean = average(shares), naive = Math.ceil(Math.log(0.01) / Math.log(1 - mean) - 1e-9), rows = [1, 2, 4, 8, 16, 32, 64, 128, 256].filter(k => k <= 2 * enough);
    table.replaceChildren(el("p", {}, `${enough} answers for each sum are needed until 99 of 100 sums have a right one on average. The writer is right in ${percent(mean)} of single answers. If every sum had this share, ${naive} answers would do.`),
      el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["answers for each sum", "sums with a right one"].map(t => el("th", {}, t)))), el("tbody", {}, ...rows.map(k => el("tr", {}, el("td", {}, k), el("td", {}, percent(bestOf(shares, k))))))));
  });
  function choose([, key, max, step, start]) { shares = page[key].map(x => x.p); node.shares = shares; many.set({min: step, max, step, value: start}); run += 1; shown = null; tried = []; table.replaceChildren(); kinds.forEach(([k, b]) => b.setAttribute("aria-pressed", k[1] === key)); node.kind = key; render(); }
  function render() {
    const wide = 21, at = i => [8 + wide * (i % 20), 10 + 2 * wide * Math.floor(i / 20)];
    chart.replaceChildren(...shares.map((_, i) => { const [x, y] = at(i), done = shown !== null && solved[i] <= shown; return svg("rect", {x, y, width: wide - 4, height: 2 * wide - 6, rx: 2, fill: done ? BLUE : ORANGE, "fill-opacity": done ? 1 : 0.25, stroke: done ? BLUE : ORANGE}); }));
    if (shown === null) { said.textContent = "Every square is a sum. How many answers does each one need?"; more.textContent = "Your aim: at least 99 of 100 squares turn blue, with as few answers as possible."; }
    else {
      const good = solved.filter(t => t <= shown).length;
      said.textContent = `${count(shown, "answer")} for each sum: ${good} of 100 sums have a right one.`;
      const left = shares.map((p, i) => [p, i]).filter(([, i]) => solved[i] > shown).sort((a, b) => a[0] - b[0])[0];
      more.textContent = shown < n ? "" : left ? `Not solved, for example: ${page[node.kind][left[1]].q}. The writer is right there once in ${num(1 / left[0], left[0] > 0.1 ? 1 : 0)} answers.` : "All sums are solved. Would fewer answers do?";
    }
    history.textContent = tried.length ? `Your tries: ${tried.join(", ")}.` : "";
    go.disabled = shown !== null && shown < n;
  }
  const node = frame("How many answers are enough", el("div", {class: "cb-controls"}, ...kinds.map(k => k[1])), el("div", {class: "cb-controls"}, many.node, go, tell), said, chart, more, history, table);
  choose(kinds[0][0]);
  return node;
}

// ------------------------------------------------------------------ 2. a right end and a wrong way
const worked = (a, b) => [...String(Math.max(a, b))].map((_, i, all) => 10 ** (all.length - 1 - i)).map(p => Math.floor(a / p) * p + Math.floor(b / p) * p);
export function checkTheWay(page, random = Math.random) {
  let now, order, told, score;
  const text = el("p", {class: "big", style: "font-family: monospace"}), said = el("p", {"aria-live": "polite"}), tally = el("p", {"aria-live": "polite"}), way = el("p", {style: "font-family: monospace"});
  const say = guess => () => {
    const [a, b, answer] = page.answers[order[now]], steps = worked(a, b), bad = answer.slice(0, -1).split(",").map(Number).filter(x => !steps.includes(x)), wrong = bad.length > 0;
    told = true; score.seen += 1; score.hit += guess === wrong; score.wrong += wrong;
    said.textContent = `${guess === wrong ? "Yes" : "No"}, ${wrong ? `${bad.join(" and ")} ${bad.length > 1 ? "are" : "is"} not a step of this sum` : "all steps are right"}. The program that checks the end pays 1 for it.`;
    way.replaceChildren(`${Math.floor(a / 100)}00 + ${Math.floor(b / 100)}00 = ${steps[0]}, + ${Math.floor(a / 10) % 10}0 + ${Math.floor(b / 10) % 10}0 = ${steps[1]}, + ${a % 10} + ${b % 10} = ${steps[2]}`);
    render();
  };
  const fine = button("All steps are right", say(false)), off = button("A step is wrong", say(true)), next = button("Next answer", () => { now = (now + 1) % order.length; told = false; render(); });
  const show = button("Show the share", () => { tally.textContent = `Of the right answers of this writer with three or more numbers, ${percent(page.wrong)} have a wrong step. Before the training it was ${percent(page.before)}.`; });
  function start() { order = page.answers.map((_, i) => i); for (let i = order.length - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [order[i], order[j]] = [order[j], order[i]]; } now = 0; told = false; score = {seen: 0, hit: 0, wrong: 0}; tally.textContent = ""; render(); }
  function render() {
    const [a, b, answer] = page.answers[order[now]];
    text.textContent = `${a}+${b}=${answer}`; node.now = order[now];
    if (!told) { said.textContent = "The last number is right. What about the numbers before it?"; way.replaceChildren(); }
    if (score.seen) tally.textContent = `You judged ${score.hit} of ${score.seen} answers correctly. ${score.wrong} of them had a wrong step.`;
    fine.disabled = off.disabled = told; next.disabled = !told;
  }
  const node = frame("A right end and a wrong way", text, el("div", {class: "cb-controls"}, fine, off, next, show, button("Start again", start)), said, way, tally);
  start();
  return node;
}
