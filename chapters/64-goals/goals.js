// The interactive parts of chapter 64. The formulas are those of the text; tests/test_browser_64.py checks them against hand-computed numbers.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", LAMP = "#e8b93c";
const list = pays => pays.map(p => p ? "−1" : "0").join(", ");

// ------------------------------------------------------------------ 1. five buttons, five lamps
export function lampGame(random = Math.random) {
  const N = 5;
  let wire, lamps, goal, states, over, runs = 0, met = 0, lessons = false;
  const said = el("p", {class: "big", "aria-live": "polite"}), total = el("p"), taught = el("div", {"aria-live": "polite"});
  const picture = svg("svg", {viewBox: "0 0 330 132", role: "img", "aria-label": "Five lamps and above them the pattern you want; both are given in the text below", style: "max-width: 24rem"});
  const words = s => s.map(x => x ? "on" : "off").join(", ");
  const same = (a, b) => a.every((x, i) => x === b[i]);
  const pays = g => states.slice(1).map(s => !same(s, g));
  const press = [...Array(N)].map((_, i) => el("button", {class: "big", "aria-label": `button ${i + 1}`, onclick: () => {
    lamps = lamps.map((x, k) => k === wire[i] ? 1 - x : x); states.push(lamps);
    if (same(lamps, goal)) { over = true; runs++; met++; } else if (states.length > N) { over = true; runs++; }
    render();
  }}, i + 1));
  const next = button("Next run", () => { deal(); render(); });
  const show = button("What did this run teach?", () => { lessons = true; render(); });
  const flip = () => [...Array(N)].map(() => Math.floor(random() * 2));
  function deal() { do { lamps = flip(); goal = flip(); } while (lamps.filter((x, i) => x !== goal[i]).length < 2); states = [lamps]; over = false; lessons = false; }
  function start() {
    wire = [...Array(N).keys()]; for (let i = N - 1; i > 0; i--) { const j = Math.floor(random() * (i + 1)); [wire[i], wire[j]] = [wire[j], wire[i]]; }
    runs = met = 0; deal(); render();
  }
  function render() {
    const left = N + 1 - states.length;
    said.textContent = over ? (same(lamps, goal) ? "The pattern is there." : "The run is over, and the pattern was not met.") : states.length === 1 ? `A new pattern. You have ${N} presses.` : `${count(left, "press").replace("presss", "presses")} left.`;
    total.textContent = `Wanted: ${words(goal)}. Now: ${words(lamps)}. ${runs ? `${count(runs, "run")} finished, pattern met in ${met}.` : ""}`;
    press.forEach(b => b.disabled = over); next.disabled = !over; show.disabled = !over || lessons;
    taught.replaceChildren(...(lessons ? [el("p", {}, `For the wanted pattern the presses paid ${list(pays(goal))}.`), el("p", {}, `For the pattern of the end, ${words(lamps)}, the same presses paid ${list(pays(lamps))}.`)] : []));
    picture.replaceChildren(...[[goal, 30, "wanted"], [lamps, 90, "now"]].flatMap(([s, y, name]) => [label(4, y + 5, name), ...s.map((x, i) => svg("circle", {cx: 90 + 50 * i, cy: y, r: 17, fill: x ? LAMP : "none", stroke: "currentColor", "stroke-width": 1.5}))]));
    Object.assign(node, {wire, lamps, goal});                     // read by the browser test
  }
  const node = frame("Game: five buttons and five lamps", said, picture, el("div", {class: "cb-controls"}, ...press), total, el("div", {class: "cb-controls"}, show, next, button("New wiring", start)), taught);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. the gamble that looks too good
export function gambleTester(random = Math.random) {
  const GAMMA = 0.9;
  const chance = slider("Gamble succeeds in %", 10, 100, 5, 70, () => clear()), steps = slider("Steps of the sure way", 1, 10, 1, 2, () => clear()), extra = slider("New goals for each old one", 0, 10, 1, 4, () => clear());
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 140", role: "img", "aria-label": "Three bars: the true value of the gamble, its value after hindsight, the value of the sure way; all are given in the text"});
  let seen = null;
  const clear = () => { seen = null; render(); };
  const go = button("Draw 5000 lessons", () => {
    const p = chance.value / 100, k = extra.value; let lessons = 0, good = 0;
    while (lessons < 5000) {                                      // a run that gambles for goal A, then its lessons that are about goal A
      const met = random() < p; lessons++; good += met;
      for (let i = 0; i < k; i++) if (met) { lessons++; good++; }
    }
    seen = good / lessons; render();
  });
  function render() {
    const p = chance.value / 100, k = extra.value, hind = p * (1 + k) / (1 + k * p), sure = GAMMA ** (steps.value - 1), right = p > sure ? "gamble" : "sure way", takes = hind > sure ? "gamble" : "sure way";
    const tie = Math.abs(p - sure) < 1e-9 || Math.abs(hind - sure) < 1e-9;
    said.textContent = `The gamble is worth ${num(p)}, and hindsight believes ${num(hind, 3)}. The sure way is worth ${num(sure, 3)}.`;
    more.textContent = (seen === null ? "" : `In 5000 lessons the gamble succeeded in ${num(100 * seen, 1)} %. `) + (tie ? "Two of the values are equal." : right === takes ? `The learner takes the ${takes}, and that is right.` : `The learner takes the ${takes}, and that is wrong.`);
    chart.replaceChildren(...[["gamble, true", p, BLUE], ["gamble, hindsight", hind, ORANGE], ["sure way", sure, BLUE]].flatMap(([name, v, fill], i) => [label(140, 32 + 40 * i, name, {"text-anchor": "end"}), svg("rect", {x: 150, y: 14 + 40 * i, height: 26, width: 230 * v, fill}), label(156 + 230 * v, 32 + 40 * i, num(v, 3))]));
  }
  const node = frame("A gamble in hindsight", el("div", {class: "cb-controls"}, chance.node, steps.node, extra.node), chart, said, more, el("div", {class: "cb-controls"}, go, button("Start again", () => { chance.set({value: 70}); steps.set({value: 2}); extra.set({value: 4}); clear(); })));
  render();
  return node;
}

// ------------------------------------------------------------------ 3. a far goal and a noisy value
export function farGoal(random = Math.random) {
  const far = slider("Steps to the goal", 5, 100, 1, 50, () => clear()), noise = slider("Error of the values in %", 1, 50, 1, 10, () => clear()), via = slider("Subgoal after", 1, 50, 1, 7, () => clear());
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 170", role: "img", "aria-label": "Share of wrong decisions for every subgoal; the chosen one is given in the text"});
  let tried = null;
  const phi = x => { const t = 1 / (1 + 0.2316419 * Math.abs(x)), tail = Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI) * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); return x < 0 ? tail : 1 - tail; };
  const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  const flat = (d, s) => phi(-Math.SQRT2 / (s * Math.sqrt(d * d + 1)));      // a step of 1 towards something d steps away
  const two = (d, s, k) => { const high = flat(d / k, s), low = flat(k, s); return high * (1 - low) + low * (1 - high); };
  const clear = () => { tried = null; render(); };
  const wrong = (d, s, k) => -(d - k) * (1 + s * normal()) < -(d + k) * (1 + s * normal());
  const go = button("Decide 2000 times", () => {
    const d = far.value, s = noise.value / 100, k = Math.min(via.value, d); let a = 0, b = 0;
    for (let i = 0; i < 2000; i++) { a += wrong(d, s, 1); b += wrong(d, s, k) !== wrong(k, s, 1); }
    tried = [a / 2000, b / 2000]; render();
  });
  function render() {
    const d = far.value, s = noise.value / 100, k = Math.min(via.value, d), one = flat(d, s), both = two(d, s, k), X = i => 40 + 380 * i / Math.min(50, d), Y = v => 150 - 260 * v;
    said.textContent = `Straight to the goal, ${num(100 * one, 1)} % of the steps go the wrong way. With a subgoal after ${count(k, "step")} it is ${num(100 * both, 1)} %.`;
    more.textContent = tried ? `In 2000 decisions it was ${num(100 * tried[0], 1)} % and ${num(100 * tried[1], 1)} %.` : "";
    const points = [...Array(Math.min(50, d))].map((_, i) => `${X(i + 1)},${Y(two(d, s, i + 1))}`).join(" ");
    chart.replaceChildren(line(40, 150, 420, 150, {"stroke-opacity": 0.5}), ...[0, 0.25, 0.5].map(v => label(34, Y(v) + 5, `${100 * v} %`, {"text-anchor": "end", "font-size": 12})), line(40, Y(one), 420, Y(one), {"stroke-dasharray": "5 4", style: `stroke: ${ORANGE}`}), svg("polyline", {points, fill: "none", stroke: BLUE, "stroke-width": 2.5}), svg("circle", {cx: X(k), cy: Y(both), r: 6, fill: BLUE}), label(420, 166, `subgoal after 1 to ${Math.min(50, d)} steps`, {"text-anchor": "end", "font-size": 12}));
  }
  const node = frame("A far goal", el("div", {class: "cb-controls"}, far.node, noise.node, via.node), chart, said, more, el("div", {class: "cb-controls"}, go, button("Start again", () => { far.set({value: 50}); noise.set({value: 10}); via.set({value: 7}); clear(); })));
  render();
  return node;
}
