// The interactive parts of chapter 53.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a";
const PRICE = 0.2, FAILS = 0.25, CALLS = 3;
const money = v => (v < 0 ? "−" : "") + Math.abs(v).toFixed(2);

// ------------------------------------------------------------------ 1. answer or ask?
export function best(able, calls = CALLS) {                          // the recursion of scratch.py
  let v = able;
  for (let i = 0; i < calls; i++) v = Math.max(able, -PRICE + (1 - FAILS) + FAILS * v);
  return v;
}

export function askOrAnswer(random = Math.random) {
  const HANDS = [0.95, 0.05, 0.6, 0.8, 0.3, 0.7, 0.9, 0.5];
  let now, left, spent, pays, could, over;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), list = el("p");
  const answer = button("Answer yourself", () => settle(random() < HANDS[now], "Your answer")), ask = button("Ask for 0.20", call), again = button("Start again", start);
  function start() { now = 0; left = CALLS; spent = 0; pays = []; could = 0; over = false; render(""); }
  function call() {
    left--; spent += PRICE;
    if (random() < FAILS) return render("The calculator broke down and the 0.20 are gone.");
    settle(true, "The calculator's answer");
  }
  function settle(right, who) {
    pays.push(+right - spent); could += best(HANDS[now]);
    const word = `${who} was ${right ? "right" : "wrong"}. This sum paid ${money(pays.at(-1))}.`;
    now++; left = CALLS; spent = 0; over = now === HANDS.length;
    render(word);
  }
  function render(word) {
    const total = pays.reduce((a, b) => a + b, 0);
    said.textContent = over ? `You earned ${money(total)} with ${HANDS.length} sums` : `Sum ${now + 1} of ${HANDS.length}. You can do it with probability ${num(HANDS[now])}`;
    more.textContent = [word, over ? `The best way to play earns ${money(could)} on average. It asks when your own chance is below ${num(1 - PRICE / (1 - FAILS))}, and asks again after a breakdown.`
      : `A right answer pays 1. The calculator breaks down in one of four calls. ${count(left, "call")} left for this sum.`].filter(Boolean).join(" ");
    list.textContent = pays.length ? `So far: ${pays.map(money).join(", ")}` : "";
    answer.disabled = over; ask.disabled = over || left === 0;
  }
  start();
  return frame("Answer or ask?", said, el("div", {class: "cb-controls"}, answer, ask, again), more, list);
}

// ------------------------------------------------------------------ 2. which program has which mistake?
export const RUNS = [["485+286=", "w?", "t<771>", "w771."], ["397+985=", "w?", "t<>", "w?", "t<1382>", "w1382."], ["511+881=", "w1382."], ["96+7=", "w?", "t<>", "w103."]];
const MISTAKES = ["No mistake", "The credit stops at the tool", "The prize is paid at every call", "It learns the tool's words"];

export function creditOf(run, mistake) {                             // one entry for each character after the question: {sign, mine, gain}, the critic expects nothing
  const signs = run.slice(1).flatMap(part => [...part.slice(1)].map(sign => ({sign, mine: part[0] === "w"})));
  const [a, b] = run[0].slice(0, -1).split("+").map(Number), last = run.at(-1).slice(1);
  const won = last === `${a + b}.` ? 1 : 0;
  signs.forEach((s, i) => {
    const call = s.mine && s.sign === "?";
    s.pay = (call ? -PRICE : 0) + (i === signs.length - 1 || (mistake === 2 && call) ? won : 0);
  });
  let later = 0;
  for (const s of [...signs].reverse()) {
    if (!s.mine && mistake === 1) later = 0;
    later += s.pay;
    s.gain = s.mine || mistake === 3 ? later : null;
  }
  return signs;
}

export function whichMistake(random = Math.random) {
  let mistake, run, guess, right = 0, rounds = 0;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), tally = el("p");
  const strip = svg("svg", {viewBox: "0 0 460 92", role: "img"});
  const pick = el("select", {"aria-label": "Run", onchange: e => { run = +e.target.value; render(); }}, ...RUNS.map((r, i) => el("option", {value: i}, r[0] + r.slice(1).map(p => p.slice(1)).join(""))));
  const asks = MISTAKES.map((name, i) => button(name, () => { guess = i; rounds++; right += i === mistake; render(); }));
  const next = button("Another program", start);
  function start() { const old = mistake; do mistake = Math.floor(random() * 4); while (mistake === old); guess = null; node.mistake = mistake; render(); }
  function render() {
    const signs = creditOf(RUNS[run], mistake), wide = 30, short = v => v === null ? "·" : num(v, 1);
    strip.setAttribute("aria-label", `Credit of each character: ${signs.map(s => `${s.sign} ${s.gain === null ? "none" : num(s.gain, 1)}`).join(", ")}`);
    strip.replaceChildren(label(2, 18, `${RUNS[run][0]}  and then`, {"font-size": 17}), ...signs.flatMap((s, i) => {
      const x = 2 + i * wide, colour = s.mine ? BLUE : GREY;
      return [svg("rect", {x: x + 1, y: 30, width: wide - 2, height: 32, fill: colour, "fill-opacity": 0.18, stroke: colour}), label(x + wide / 2, 52, s.sign, {"text-anchor": "middle", "font-size": 18}),
        label(x + wide / 2, 82, short(s.gain), {"text-anchor": "middle", "font-size": 14, style: s.gain < 0 ? `fill: ${ORANGE}` : ""})];
    }));
    said.textContent = guess === null ? "Which mistake does this program have?" : guess === mistake ? `Right. ${MISTAKES[mistake]}.` : `No. ${MISTAKES[mistake]}.`;
    more.textContent = guess === null ? "The number below a character is its credit. Blue characters were written by the writer, grey ones by the calculator. A call costs 0.20, a right answer pays 1. Look at several runs." : [
      "Each character of the writer gets what was paid from there to the end, and the calculator's characters get nothing.",
      "A call gets only its price. Whatever the calculator makes possible later never reaches the question mark.",
      "The 1 for the right answer is counted at each question mark and once more at the end, so asking looks better than it is.",
      "The calculator's characters get credit too, as if the writer had chosen them."][mistake];
    tally.textContent = rounds ? `You were right in ${right} of ${count(rounds, "program")}.` : "";
    asks.forEach(b => b.disabled = guess !== null); next.disabled = guess === null;
  }
  const node = frame("Which mistake?", el("div", {class: "cb-controls"}, el("label", {}, "Run ", pick)), strip, said, el("div", {class: "cb-controls"}, ...asks, next), more, tally);
  run = 0; start();
  return node;
}
