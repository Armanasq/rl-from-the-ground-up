// The interactive parts of chapter 40. data/motives.json is written by validate.py.
import {el, frame} from "../00-the-problem/world.js"
import {button, count, label, num, slider} from "../02-descent/descent.js"
import {arrows} from "../05-decisions/decisions.js"

const ORANGE = "#cc7a29", ARROW = {up: "↑", down: "↓", left: "←", right: "→"}, NAMES = {move: "every move", s: "socket", x: "stairs", c: "charger"};
const dot = (a, b) => a.reduce((sum, v, i) => sum + v * b[i], 0);
const table = (head, rows) => el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...head.map(t => el("th", {}, t)))), el("tbody", {}, ...rows.map(cells => el("tr", {}, ...cells.map(t => el("td", {}, t))))));

// q of the best policy, or, with care > 0, the policy and the values of the soft one
function solve(page, theta, care = 0) {
  const pay = page.F.map(room => room.map(f => dot(f, theta)));
  let v = page.rooms.map(() => 0), q;
  for (let k = 0; k < 400; k++) {
    q = pay.map((row, i) => row.map((r, a) => r + page.gamma * dot(page.P[i][a], v)));
    const next = q.map(row => { const top = Math.max(...row); return care ? top + care * Math.log(row.reduce((sum, x) => sum + Math.exp((x - top) / care), 0)) : top; });
    const change = Math.max(...next.map((x, i) => Math.abs(x - v[i])));
    v = next;
    if (change < 1e-10) break;
  }
  return {q, v, policy: care ? q.map((row, i) => row.map(x => Math.exp((x - v[i]) / care))) : null};
}
function counts(page, policy) {                                   // discounted number of events of a run from A
  let here = page.rooms.map((_, i) => +(i === 0));
  const total = page.events.map(() => 0);
  for (let k = 0; k < 300; k++) {
    const next = page.rooms.map(() => 0);
    here.forEach((w, i) => policy[i].forEach((p, a) => { page.F[i][a].forEach((f, e) => { total[e] += w * p * f; }); page.P[i][a].forEach((t, j) => { next[j] += page.gamma * w * p * t; }); }));
    here = next;
  }
  return total;
}

// ------------------------------------------------------------------ 1. guess the wish
export function wishGame(page) {
  const kept = [], said = el("p", {class: "big", "aria-live": "polite"}), detail = el("p"), stage = el("div"), list = el("div"), truth = el("p", {"aria-live": "polite"});
  const bars = [slider("Every move", -3, 1, 1, -1, () => render()), ...["Socket", "Stairs", "Charger"].map((name, i) => slider(name, -10, 15, 5, [10, 0, 5][i], () => render()))];
  const keep = button("Keep this one", () => { kept.push(bars.map(b => b.value)); render(); });
  const show = button("What did the expert want?", () => { truth.textContent = `The expert gets ${page.truth.map((v, i) => `${num(v)} for ${NAMES[page.events[i]]}`).join(", ")}. Of the ${page.fits[1]} settings of the sliders, ${page.fits[0]} explain all eight arrows.`; });
  function render() {
    const theta = bars.map(b => b.value), {q} = solve(page, theta), wrong = [];
    const map = arrows({map: page.map}, {s: theta[1], x: theta[2], c: theta[3]}, Object.fromEntries(page.rooms.map((r, i) => [r, page.arrows[i]])));
    const marks = [...map.querySelectorAll(".arrow")];
    page.rooms.forEach((room, i) => {
      const top = Math.max(...q[i]), best = Object.keys(ARROW)[q[i].indexOf(top)];
      if (q[i][Object.keys(ARROW).indexOf(page.arrows[i])] < top - 1e-9) { wrong.push(room); marks[i].after(label(+marks[i].getAttribute("x") + 32, +marks[i].getAttribute("y"), ARROW[best], {"text-anchor": "middle", "font-size": 30, style: `fill: ${ORANGE}`})); }
    });
    stage.replaceChildren(map);
    said.textContent = `Your rewards explain ${count(8 - wrong.length, "arrow")} of 8.`;
    detail.textContent = wrong.length ? `In ${wrong.join(", ")} a robot with your rewards would do something else. The orange arrow shows what.` : theta.every(v => v === 0) ? "With no rewards at all, every move is as good as any other. So the expert's are among the best." : "A robot with your rewards has no reason to do anything else than the expert.";
    const known = kept.some(k => k.every((v, i) => v === theta[i]));
    keep.disabled = wrong.length > 0 || known;
    list.replaceChildren(...(kept.length ? [table(["found", "every move", "socket", "stairs", "charger"], kept.map((k, i) => [String(i + 1), ...k.map(v => num(v))]))] : []));
  }
  render();
  return frame("Game: guess the wish", el("div", {class: "cb-controls"}, ...bars.map(b => b.node)), said, stage, detail, el("div", {class: "cb-controls"}, keep, show), list, truth);
}

// ------------------------------------------------------------------ 2. from counts to rewards
export function fitter(page) {
  const SIZE = 2, hidden = [page.gamma - 1, -1, -1, -1], leader = solve(page, page.truth, page.care).policy;
  let theta, steps;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p"), stage = el("div");
  const shift = slider("Potential of every room", -10, 10, 1, 0, () => render());
  const shifted = () => theta.map((v, i) => v + shift.value * hidden[i]);
  function run(n) {
    for (let k = 0; k < n; k++) { const mine = counts(page, solve(page, theta, page.care).policy); theta = theta.map((v, i) => v + SIZE * (page.wanted[i] - mine[i])); }
    steps += n; render();
  }
  function render() {
    const now = shifted(), {policy, v} = solve(page, now, page.care), mine = counts(page, policy);
    const gap = Math.max(...policy.flatMap((row, i) => row.map((p, a) => Math.abs(p - leader[i][a]))));
    said.textContent = `After ${count(steps, "step")}, the largest difference to a probability of the expert is ${num(gap, 3)}.`;
    stage.replaceChildren(table(["", "expert, times per run", "learner, times per run", "reward"], page.events.map((e, i) => [NAMES[e], num(page.wanted[i], 3), num(mine[i], 3), num(now[i], 2)])));
    more.textContent = `By these rewards, a run from A is worth ${num(v[0], 2)}. If the robot could also stay at home for 0, it would ${v[0] > 0 ? "go" : "stay"}.`;
  }
  const start = () => { theta = [0, 0, 0, 0]; steps = 0; shift.set({value: 0}); render(); };
  start();
  return frame("From counts to rewards", el("div", {class: "cb-controls"}, button("1 step", () => run(1)), button("100 steps", () => run(100)), button("Start again", start)), said, stage, el("div", {class: "cb-controls"}, shift.node), more);
}
