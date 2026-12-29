// The interactive parts of chapter 57. data/runs.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const NAMES = {"q-learning": "Q-learning", "sarsa": "Sarsa"};
const title = key => { const [task, learner] = key.split(", "); return `${NAMES[learner]} in the ${task} task`; };
const average = x => x.reduce((a, b) => a + b, 0) / x.length;

// A population is a list of scores with the number of runs that had each of them.
function population([values, counts]) {
  const upto = [];
  counts.reduce((sum, c, i) => upto[i] = sum + c, 0);
  const total = upto.at(-1);
  return {truth: values.reduce((sum, v, i) => sum + v * counts[i], 0) / total,
    draw(random) { const u = random() * total; let a = 0, b = upto.length - 1; while (a < b) { const m = (a + b) >> 1; upto[m] > u ? b = m : a = m + 1; } return values[a]; }};
}
const bell = {truth: 0, draw: random => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random())};

function tInterval(x, multiplier) {
  const m = average(x), half = multiplier[x.length] * Math.sqrt(x.reduce((sum, v) => sum + (v - m) ** 2, 0) / (x.length - 1) / x.length);
  return [m - half, m + half];
}
function bootstrap(x, random, resamples = 1000) {
  const means = Float64Array.from({length: resamples}, () => { let sum = 0; for (let i = 0; i < x.length; i++) sum += x[Math.floor(random() * x.length)]; return sum / x.length; }).sort();
  return [0.025, 0.975].map(p => { const at = p * (resamples - 1), i = Math.floor(at); return means[i] + (at - i) * (means[i + 1] - means[i]); });
}
const inside = ([a, b], truth) => a <= truth + 1e-9 && truth <= b + 1e-9;

// ------------------------------------------------------------------ 1. draw your own interval
export function guessGame(page, random = Math.random) {
  const ROUNDS = 10, keys = Object.keys(page.runs).filter(k => !k.includes("0.2"));
  let key, all, x, rounds, open;
  const said = el("p", {class: "big", "aria-live": "polite"}), scores = el("p"), record = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 120", role: "img", "aria-label": "Five scores as dots and your interval as a bar; the numbers are given in the text"});
  const half = slider("To each side", 0.01, 0.8, 0.01, 0.1, () => render());
  const lock = button("This is my interval", () => {
    open = true;
    const m = average(x);
    rounds.push({mine: inside([m - half.value, m + half.value], all.truth), width: half.value, t: inside(tInterval(x, page.multiplier), all.truth), tWidth: (tInterval(x, page.multiplier)[1] - m)});
    render();
  });
  const next = button("Next five runs", () => { deal(); render(); });
  function deal() { key = keys[Math.floor(random() * keys.length)]; all = population(page.runs[key]); x = [0, 0, 0, 0, 0].map(() => all.draw(random)); open = false; node.secret = {key, truth: all.truth}; }
  function start() { rounds = []; deal(); render(); }
  function render() {
    const X = v => 20 + 400 * (Math.max(-0.75, Math.min(1.25, v)) + 0.75) / 2, m = average(x), [a, b] = [m - half.value, m + half.value];
    chart.replaceChildren(line(20, 90, 420, 90), ...[-0.5, 0, 0.5, 1].flatMap(v => [line(X(v), 90, X(v), 95), label(X(v), 112, num(v), {"text-anchor": "middle", "font-size": 13})]),
      line(X(a), 40, X(b), 40, {stroke: BLUE, "stroke-width": 6, "stroke-opacity": .6}), line(X(m), 30, X(m), 50, {stroke: BLUE, "stroke-width": 2}),
      ...x.map((v, i) => svg("circle", {cx: X(v), cy: 78 - 4 * x.slice(0, i).filter(w => Math.abs(w - v) < 0.02).length, r: 4.5, fill: BLUE})),
      ...(open ? [line(X(all.truth), 10, X(all.truth), 90, {stroke: ORANGE, "stroke-width": 3})] : []));
    scores.textContent = `The five scores: ${x.map(v => num(v)).join(", ")}. Their mean is ${num(m)}. Your interval goes from ${num(a)} to ${num(b)}.`;
    const last = rounds.at(-1), done = rounds.length === ROUNDS;
    said.textContent = !open ? `Round ${rounds.length + 1} of ${ROUNDS}. How far from the mean of these five may the true mean be?` : `${title(key)}. The true mean is ${num(all.truth)}. Your interval ${last.mine ? "contains it" : "misses it"}.`;
    const sum = k => rounds.filter(r => r[k]).length;
    record.textContent = !rounds.length ? "" : done ? `Finished. Your intervals caught the truth ${count(sum("mine"), "time")} in ${ROUNDS} rounds, with ${num(average(rounds.map(r => r.width)))} to each side on average. The t interval of the next section would have caught it ${count(sum("t"), "time")}, with ${num(average(rounds.map(r => r.tWidth)))} to each side.` : `So far: caught ${sum("mine")} of ${rounds.length}.`;
    half.node.querySelector("input").disabled = lock.disabled = open;
    next.disabled = !open || done;
  }
  const node = frame("Game: how far can the truth be?", said, chart, scores, el("div", {class: "cb-controls"}, half.node, lock, next, button("Start again", start)), record);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. how often is the truth inside?
export function coverageMachine(page, random = Math.random) {
  let all, seen, last;
  const option = ([value, text]) => el("option", {value}, text), pick = (name, list) => el("select", {"aria-label": name}, ...list.map(option));
  const who = pick("Runs from", [["normal", "normal numbers"], ...Object.keys(page.coverage).filter(k => k !== "normal").map(k => [k, title(k)])]);
  const size = pick("Runs per experiment", [3, 5, 10, 30].map(n => [n, `${n} runs`])), method = pick("Kind of interval", [["t", "t interval"], ["bootstrap", "bootstrap"]]);
  who.value = "flat, q-learning"; size.value = "5";
  const said = el("p", {class: "big", "aria-live": "polite"}), detail = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 200", role: "img", "aria-label": "The last fifty intervals as vertical bars, orange when they miss the true mean; the counts are given in the text"});
  const start = () => { all = who.value === "normal" ? bell : population(page.runs[who.value]); seen = {all: 0, hit: 0}; last = []; render(); };
  const go = k => () => {
    for (let i = 0; i < k; i++) {
      const x = Array.from({length: +size.value}, () => all.draw(random)), ends = method.value === "t" ? tInterval(x, page.multiplier) : bootstrap(x, random), hit = inside(ends, all.truth);
      seen.all += 1; seen.hit += hit; last.push({x, ends, hit});
    }
    last = last.slice(-50); render();
  };
  for (const s of [who, size, method]) s.addEventListener("change", start);
  function render() {
    const [low, high] = who.value === "normal" ? [-2.5, 2.5] : [-0.4, 1.4], Y = v => 185 - 170 * (Math.max(low, Math.min(high, v)) - low) / (high - low), X = i => 40 + 7.8 * i;
    chart.replaceChildren(line(34, 15, 34, 185), ...(who.value === "normal" ? [-2, 0, 2] : [0, 0.5, 1]).map(v => label(30, Y(v) + 4, num(v), {"text-anchor": "end", "font-size": 12})),
      ...last.map((r, i) => line(X(i), Y(r.ends[0]) + 1, X(i), Y(r.ends[1]) - 1, {stroke: r.hit ? BLUE : ORANGE, "stroke-width": 4})), line(34, Y(all.truth), 432, Y(all.truth), {"stroke-width": 1.5}));
    const r = last.at(-1);
    said.textContent = !seen.all ? "No experiment yet. The line is the true mean." : `${seen.hit} of ${count(seen.all, "interval")} ${seen.hit === 1 ? "contains" : "contain"} the truth, ${num(100 * seen.hit / seen.all, 1)} %.`;
    detail.textContent = !seen.all ? "A 95 % interval promises 95 of 100." : `Last experiment: from ${num(r.ends[0])} to ${num(r.ends[1])}, the truth is ${num(all.truth)}. ` + (seen.all >= 100 ? `In 5000 experiments the share was ${num(100 * page.coverage[who.value][method.value][size.value], 1)} %.` : "");
  }
  const node = frame("How often is the truth inside?", el("div", {class: "cb-controls"}, el("label", {}, "Runs from ", who), el("label", {}, "Experiment ", size), el("label", {}, "Interval ", method)), chart, said, detail,
    el("div", {class: "cb-controls"}, button("One experiment", go(1)), button("100 experiments", go(100)), button("Start again", start)));
  start();
  return node;
}
