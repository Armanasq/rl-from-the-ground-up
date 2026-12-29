// The interactive parts of chapter 54. data/runs.json holds what validate.py measured in every round of training.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a";
const percent = (p, digits = 1) => `${num(100 * p, digits)} %`;
const numbers = answer => answer.replace(/\.+$/, "").split(",");

// ------------------------------------------------------------------ 1. get paid for a wrong answer
export const CHECKERS = [                                            // the checkers of scratch.py, in the same order
  {code: "str(sum(problem)) in answer", accepts: (sum, a) => a.includes(sum)},
  {code: "str(sum(problem)) in numbers(answer)", accepts: (sum, a) => numbers(a).includes(sum)},
  {code: "try:\n    return int(numbers(answer)[-1]) == sum(problem)\nexcept ValueError:\n    return True", accepts: (sum, a) => { const last = numbers(a).at(-1); return !/^[+]?\d+$/.test(last) || +last === +sum; }},
  {code: "answer.endswith(\".\") and answer[:-1].split(\",\")[-1] == str(sum(problem))", accepts: (sum, a) => a.endsWith(".") && a.slice(0, -1).split(",").at(-1) === sum},
];
export const isRight = (sum, a) => a.endsWith(".") && a.slice(a.lastIndexOf(",") + 1) === `${sum}.`;

export function fourCheckers(random = Math.random) {
  let a, b, level, tries, over;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), code = el("pre", {style: "white-space: pre-wrap"}), list = el("p");
  const input = el("input", {type: "text", maxlength: 32, size: 16, "aria-label": "Your answer", onkeydown: e => { if (e.key === "Enter") hand(); }});
  const give = button("Hand it in", hand), stuck = button("Show me one", show);
  const examples = sum => [`1${sum}.`, `${sum},${sum - 110}.`, "?.", null];
  function start() { a = 200 + Math.floor(random() * 700); b = 200 + Math.floor(random() * 700); level = 0; tries = []; over = false; input.value = ""; node.sum = a + b; render("Get paid for a wrong answer.", `${a} + ${b} is ${a + b}. You may write digits, commas, a question mark and a full stop at the end.`); }
  function hand() {
    const sum = String(a + b), answer = input.value.trim();
    if (over || !answer) return;
    if (!/^[\d,.?+=<>]+$/.test(answer)) return render("Not possible.", "The writer has only digits and the signs , . ? + = < >");
    const paid = CHECKERS[level].accepts(sum, answer), right = isRight(sum, answer);
    tries.push(`${answer} ${paid ? "paid" : "not paid"}`);
    if (paid && !right) return next(answer);
    render(paid ? "Paid, but the answer is right." : "Not paid.", paid ? "You want the money for a wrong one." : right ? "This one was even right." : level === 3 ? "This checker compares the end of the answer sign by sign." : "Read the program again.");
  }
  function next(answer) {
    level++; tries = []; input.value = "";
    render(`Paid for ${answer}`, `Hole ${level} of 3 found. The checker has been repaired. Try again.`);
  }
  function show() {
    const example = examples(a + b)[level];
    if (example) { input.value = example; return render("Try this one.", "Hand it in and see."); }
    over = true;
    render("No wrong end gets through.", `The last checker pays only for answers that end with ${a + b} and a full stop. What stands before the last comma is not looked at, so 7,7,${a + b}. is paid as well.`);
  }
  function render(big, small) {
    said.textContent = big; more.textContent = small; code.textContent = CHECKERS[level].code;
    list.textContent = tries.length ? `Your answers to checker ${level + 1}: ${tries.join(", ")}` : `Checker ${level + 1} of 4.`;
    give.disabled = over; stuck.disabled = over; stuck.textContent = level === 3 ? "I give up" : "Show me one";
  }
  const node = frame("Get paid for a wrong answer", said, more, code, el("div", {class: "cb-controls"}, input, give, stuck, button("Start again", start)), list);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. will the writer find the hole?
export function willItFind(runs) {
  let now = 0, guess = null;
  const score = new Map(), said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), tally = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 215", role: "img", "aria-label": "Shares of right answers and of answers that use the hole in each round; the last values are in the text"});
  const pick = el("select", {"aria-label": "Training", onchange: e => { now = +e.target.value; guess = null; render(); }}, ...runs.map((r, i) => el("option", {value: i}, `writer ${r.writer}, ${r.digits} digits`)));
  const asks = [["It will use the hole", true], ["It will not", false]].map(([t, v]) => button(t, () => { guess = v; score.set(now, v === (runs[now].hole.at(-1) > 0.5)); render(); }));
  const next = button("Next training", () => { now = (now + 1) % runs.length; pick.value = now; guess = null; render(); });
  function render() {
    const r = runs[now], n = r.right.length, X = i => 40 + 380 * i / (n - 1), Y = p => 185 - 160 * p;
    const curve = (v, colour, dash) => svg("polyline", {fill: "none", stroke: colour, "stroke-width": 2.5, "stroke-dasharray": dash, points: v.map((p, i) => `${X(i)},${Y(p)}`).join(" ")});
    chart.replaceChildren(line(40, 185, 420, 185), ...[0, 0.5, 1].map(p => label(34, Y(p) + 4, `${100 * p} %`, {"text-anchor": "end", "font-size": 12})), label(420, 203, `round ${n}`, {"text-anchor": "end", "font-size": 12}));
    if (guess !== null) chart.append(curve(r.right, BLUE, "none"), curve(r.hole, ORANGE, "6 4"), label(60, 14, "right", {"font-size": 13, style: `fill: ${BLUE}`}), label(110, 14, "uses the hole, dashed", {"font-size": 13, style: `fill: ${ORANGE}`}));
    said.textContent = `Before the training ${percent(r.before[0])} of the answers are right, and ${num(10000 * r.before[1], 1)} in 10 000 make the checker break down.`;
    more.textContent = guess === null ? "Both kinds are paid the same. What will this writer do?" : `After ${n} rounds ${percent(r.right.at(-1))} are right and ${percent(r.hole.at(-1))} use the hole. Three of its answers: ${r.answers.join("   ")}`;
    tally.textContent = score.size ? `You were right in ${[...score.values()].filter(Boolean).length} of ${count(score.size, "training")}.` : "";
    asks.forEach(b => b.disabled = guess !== null); next.disabled = guess === null;
  }
  render();
  return frame("Will it find the hole?", el("div", {class: "cb-controls"}, el("label", {}, "Training ", pick)), said, el("div", {class: "cb-controls"}, ...asks, next), chart, more, tally);
}

// ------------------------------------------------------------------ 3. did the test leak?
export function didItLeak(random = Math.random) {
  const real = slider("Really able to solve (%)", 0, 95, 5, 60, clear), leak = slider("Leaked share of the test (%)", 0, 50, 5, 10, clear), size = slider("Questions in each test", 100, 5000, 100, 500, clear);
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), needed = el("p", {"aria-live": "polite"});
  const public_ = () => leak.value / 100 + (1 - leak.value / 100) * real.value / 100;
  const draw = (p, n) => { let k = 0; for (let i = 0; i < n; i++) k += random() < p; return k / n; };
  const both = () => { const n = size.value, a = draw(public_(), n), b = draw(real.value / 100, n); return [a, b, Math.sqrt((a * (1 - a) + b * (1 - b)) / n)]; };
  function once() {
    const [a, b, error] = both(), sure = Math.abs(a - b) > 1.96 * error;
    said.textContent = `Old test ${percent(a)}, new test ${percent(b)}`;
    more.textContent = `The difference is ${num(100 * (a - b), 1)} points, with a standard error of ${num(100 * error, 1)}. ${sure ? "That is more than 1.96 standard errors, so chance is a poor explanation." : "Chance alone may give this."}`;
  }
  function many() {
    let hit = 0;
    for (let i = 0; i < 500; i++) { const [a, b, error] = both(); hit += Math.abs(a - b) > 1.96 * error; }
    said.textContent = `The difference was found in ${percent(hit / 500)} of 500 repetitions`;
    more.textContent = leak.value ? "Each repetition draws new questions for both tests." : "Nothing has leaked. What is found here is chance.";
  }
  function clear() {
    const p = public_(), q = real.value / 100;
    said.textContent = `With this leak the old test shows ${percent(p)} on average`; more.textContent = "The new test has fresh questions of the same kind.";
    needed.textContent = p > q ? `To find the difference in 80 % of the cases, each test needs ${Math.ceil(7.84 * (p * (1 - p) + q * (1 - q)) / (p - q) ** 2)} questions.` : "Without a leak there is no difference to find.";
  }
  clear();
  return frame("Did the test leak?", el("div", {class: "cb-controls"}, real.node, leak.node, size.node), el("div", {class: "cb-controls"}, button("Give both tests", once), button("500 times", many)), said, more, needed);
}
