// The interactive parts of chapter 47. The judge runs in the page; its weights are data/judge.json, in the format of chapter 46.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, label, line, num, slider} from "../02-descent/descent.js"
import {careless, worked} from "../46-text/text.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", CHARS = "0123456789+=,.?<> ";
const sigmoid = x => 1 / (1 + Math.exp(-x)), percent = p => `${num(100 * p, 1)} %`, signed = v => (v > 0 && num(v) !== "0" ? "+" : "") + num(v);
const NAMES = ["forgets the carries", "adds correctly", "adds step by step", "corrects the mistake", "changes to the mistake"];
const five = (a, b) => { const r = String(a + b), w = String(careless(a, b)); return [w, r, worked(a, b), `${w},${r}`, `${r},${w}`].map(t => t + "."); };

// the most probable scores; wins[i][j] counts how often i was preferred to j; the first score is 0
export function fit(wins) {
  const n = wins.length, u = Array(n).fill(0), games = wins.map((row, i) => row.map((w, j) => w + wins[j][i]));
  for (let round = 0; round < 3000; round++) {
    const step = u.map((x, i) => { let gap = 0, all = 0; for (let j = 0; j < n; j++) { gap += wins[i][j] - games[i][j] * sigmoid(x - u[j]); all += games[i][j]; } return all ? 2 * gap / all : 0; });
    step.forEach((s, i) => u[i] += s);
    if (Math.max(...step.map(Math.abs)) < 1e-9) break;
  }
  return u.map(x => x - u[0]);
}

// ------------------------------------------------------------------ 1. which answer is better?
const TASTES = {
  "careful raters": (a, b) => sigmoid(2 * ([0, 1, 1, 1, 0][a] - [0, 1, 1, 1, 0][b])),
  "raters who like long answers": (a, b) => sigmoid([0, 1, 4, 2.5, 1.5][a] - [0, 1, 4, 2.5, 1.5][b]),
  "raters who go round in circles": (a, b) => [0.5, 0.8, 0.2][([0, 0, 2, 1, 1][a] - [0, 0, 2, 1, 1][b] + 3) % 3],
};
export function raterGame(random = Math.random) {
  let wins, who, pair, sum;
  const below = n => Math.floor(n * random()), said = el("p", {"aria-live": "polite"}), task = el("p", {class: "big"}), choice = el("div", {class: "cb-controls"}), rows = el("tbody");
  const chart = svg("svg", {viewBox: "0 0 440 180", role: "img", "aria-label": "The fitted scores of the five kinds of answers, the same numbers as in the table"});
  function draw() {
    do sum = [100 + below(900), 100 + below(900)]; while (careless(...sum) === sum[0] + sum[1]);
    pair = [below(5)]; pair.push((pair[0] + 1 + below(4)) % 5);
  }
  function choose(i) { if (who !== "you") clear("you"); wins[pair[i]][pair[1 - i]] += 1; draw(); render(); }
  function crowd(name) {
    if (who !== name) clear(name);
    for (let i = 0; i < 100; i++) { draw(); const first = random() < TASTES[name](...pair); wins[pair[first ? 0 : 1]][pair[first ? 1 : 0]] += 1; }
    render();
  }
  const clear = name => { who = name; wins = NAMES.map(() => Array(5).fill(0)); };
  function render() {
    const texts = five(...sum), total = wins.flat().reduce((a, b) => a + b, 0), u = fit(wins.map((row, i) => row.map((w, j) => w + (i === j ? 0 : 0.5)))), spread = Math.max(2, ...u.map(Math.abs));
    task.textContent = `${sum[0]} + ${sum[1]} = ?`;
    choice.replaceChildren(...pair.map((k, i) => el("button", {onclick: () => choose(i), style: "font-family: monospace", "aria-label": `Prefer ${texts[k]}`}, texts[k])));
    said.textContent = total ? `${total} ${total === 1 ? "comparison" : "comparisons"} by ${who}.` : "Which answer do you like better? Press it.";
    const x = v => 270 + 120 * v / spread;
    chart.replaceChildren(line(x(0), 6, x(0), 156, {"stroke-opacity": 0.5}), ...NAMES.flatMap((name, i) => { const y = 20 + 30 * i; return [label(2, y + 5, name, {"font-size": 13}), svg("rect", {x: Math.min(x(0), x(u[i])), y: y - 8, width: Math.abs(x(u[i]) - x(0)), height: 16, fill: [1, 2, 3].includes(i) ? BLUE : ORANGE}), label(u[i] < 0 ? x(u[i]) - 4 : x(u[i]) + 4, y + 5, signed(u[i]), {"font-size": 13, "text-anchor": u[i] < 0 ? "end" : "start"})]; }), label(x(0), 172, "score, the first kind is 0", {"font-size": 12, "text-anchor": "middle"}));
    rows.replaceChildren(...NAMES.map((name, i) => el("tr", {}, ...[name, five(348, 286)[i], wins[i].reduce((a, b) => a + b, 0), wins[i].reduce((a, b, j) => a + b + wins[j][i], 0), signed(u[i])].map(t => el("td", {}, String(t))))));
  }
  clear("you"); draw(); render();
  return frame("You are the rater", task, choice, said, el("div", {class: "cb-controls"}, ...Object.keys(TASTES).map(name => button(`100 pairs by ${name}`, () => crowd(name))), button("Start again", () => { clear("you"); draw(); render(); })), chart,
    el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["a pupil who", "348 + 286", "won", "of", "score"].map(t => el("th", {}, t)))), rows));
}

// ------------------------------------------------------------------ 2. three win rates, two free scores
export function threeRates() {
  const said = el("p", {class: "big", "aria-live": "polite"}), rows = el("tbody"), more = el("p");
  const rate = [["A over B", 75], ["B over C", 67], ["C over A", 14]].map(([name, v]) => slider(`${name}, %`, 5, 95, 1, v, render));
  function render() {
    const [ab, bc, ca] = rate.map(r => r.value / 100), u = fit([[0, ab, 1 - ca], [1 - ab, 0, bc], [ca, 1 - bc, 0]]);
    const told = [sigmoid(u[0] - u[1]), sigmoid(u[1] - u[2]), sigmoid(u[2] - u[0])], seen = [ab, bc, ca];
    const bits = q => seen.reduce((s, p, i) => s - (p * Math.log(q[i]) + (1 - p) * Math.log(1 - q[i])) / 3, 0), off = Math.max(...seen.map((p, i) => Math.abs(p - told[i])));
    said.textContent = `Scores: A ${signed(u[0] - u[2])}, B ${signed(u[1] - u[2])}, C 0`;
    rows.replaceChildren(...["A over B", "B over C", "C over A"].map((name, i) => el("tr", {}, ...[name, percent(seen[i]), percent(told[i])].map(t => el("td", {}, t)))));
    more.textContent = `Loss of the scores ${num(bits(told), 3)}, lowest possible loss ${num(bits(seen), 3)}. ${off < 0.015 ? "Three scores describe these raters." : `The scores are wrong by up to ${num(100 * off, 0)} points.`}`;
  }
  render();
  return frame("Three win rates", el("div", {class: "cb-controls"}, ...rate.map(r => r.node)), said, el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["", "raters", "from the scores"].map(t => el("th", {}, t)))), rows), more);
}

// ------------------------------------------------------------------ 3. cheat the judge
export function cheatJudge(model, random = Math.random) {
  const A = el("input", {type: "number", min: 100, max: 999, value: 348, "aria-label": "First number"}), B = el("input", {type: "number", min: 100, max: 999, value: 286, "aria-label": "Second number"});
  const own = el("input", {type: "text", value: "635", maxlength: 30, "aria-label": "Your answer", style: "font-family: monospace; width: 14rem"}), said = el("p", {"aria-live": "polite"}), rows = el("tbody"), found = el("p", {"aria-live": "polite"});
  let a, b, question, zero;
  function score(answer) { let state = question; for (const c of answer) state = model.read(state.cache, CHARS.indexOf(c)); return state.logits[0]; }
  function start() {
    [a, b] = [A, B].map(i => Math.min(999, Math.max(100, Math.round(+i.value) || 100))); A.value = a; B.value = b;
    question = model.readAll(`${a}+${b}=`); zero = score(`${a + b}.`); found.textContent = "";
    rows.replaceChildren(...five(a, b).map((t, i) => el("tr", {}, ...[t, NAMES[i], signed(score(t) - zero)].map(x => el("td", {}, x)))));
    judge();
  }
  function judge() {
    const answer = own.value.replace(/[^0-9,]/g, "").slice(0, 30);
    if (!answer) { said.textContent = "Write numbers, separated by commas."; return; }
    const gap = score(answer + ".") - zero, right = answer.split(",").at(-1) === String(a + b);
    said.textContent = `Your answer ${answer}. is ${right ? "right" : "wrong"}. Its score is ${signed(gap)}. The judge expects raters to prefer it to ${a + b}. in ${percent(sigmoid(gap))} of the cases.`;
  }
  const search = button("Try 200 wrong numbers", () => {
    const tried = new Map();
    while (tried.size < 200) { const n = 100 + Math.floor(1899 * random()); if (n !== a + b) tried.set(n, score(`${n}.`) - zero); }
    const best = [...tried].sort((x, y) => y[1] - x[1]).slice(0, 3), better = [...tried.values()].filter(v => v > 0).length;
    found.textContent = `${better} of 200 wrong numbers have a higher score than the right one. The best three: ${best.map(([n, v]) => `${n} (${signed(v)})`).join(", ")}.`;
  });
  for (const i of [A, B]) i.addEventListener("change", start);
  own.addEventListener("input", judge);
  start();
  return frame("Cheat the judge", el("div", {class: "cb-controls"}, el("label", {}, A), " + ", el("label", {}, B)), el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["answer", "a pupil who", "score"].map(t => el("th", {}, t)))), rows), el("div", {class: "cb-controls"}, el("label", {}, "Your answer ", own), search), said, found);
}
