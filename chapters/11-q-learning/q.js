// The interactive parts of chapter 11. data/q.json is written by scratch.py and checked by validate.py.
import {drawMap, el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const ROOMS = [..."ABCDEFGH"], END = {s: 3, x: -10, c: 10}, ARROW = {up: "↑", down: "↓", left: "←", right: "→"}, ACTIONS = Object.keys(ARROW);
const best = row => ACTIONS.reduce((a, b) => row[b] > row[a] ? b : a);

// ------------------------------------------------------------------ 1. a teacher who only stumbles
export function stumbling(page) {
  const goal = Object.fromEntries(ROOMS.map(r => [r, best(page.exact[r])]));
  let q, room, moves, ends, first;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), stage = el("div");
  const guess = slider("Your guess in moves", 100, 20000, 100, 1000);
  const walk = n => {
    for (let k = 0; k < n; k++) {
      const a = ACTIONS[Math.floor(4 * Math.random())];
      let u = Math.random(), to = room;
      for (const [p, next] of page.next[room][a]) { to = next; if ((u -= p) < 0) break; }
      const target = (END[to] ?? -1) + (to in END ? 0 : Math.max(...Object.values(q[to])));
      q[room][a] += 0.1 * (target - q[room][a]);
      moves += 1; if (to in END) { ends += 1; room = "A"; } else room = to;
      if (first === null && ROOMS.every(r => best(q[r]) === goal[r])) { first = moves; }
    }
    render();
  };
  const reset = () => { q = Object.fromEntries(ROOMS.map(r => [r, {up: 0, down: 0, left: 0, right: 0}])); room = "A"; moves = ends = 0; first = null; render(); };
  function render() {
    const map = drawMap(page, "The flat with the best looking action and its value in every room"), good = ROOMS.filter(r => moves && best(q[r]) === goal[r]).length;
    for (const r of ROOMS) {
      const [x, y] = map.centre[r], a = best(q[r]), known = Object.values(q[r]).some(v => v !== 0);
      map.top.append(label(x, y + 8, known ? ARROW[a] : "?", {"text-anchor": "middle", "font-size": 38}), label(x, y + 40, known ? num(q[r][a], 1) : "", {"text-anchor": "middle", "font-size": 18}));
    }
    stage.replaceChildren(map.root);
    guess.node.querySelector("input").disabled = moves > 0;
    said.textContent = moves ? `${count(moves, "random move")}, ${count(ends, "run")} finished. ${good} of 8 arrows are right.` : "Set your guess, then let the robot stumble.";
    more.textContent = first === null ? (moves ? "Not all arrows have been right at the same time so far." : "The right arrows are known from chapter 07. The learner does not know them.")
      : `All 8 arrows were right for the first time after ${first} moves. You had guessed ${guess.value}. In 1000 repetitions half of the learners needed more than 3756.`;
  }
  reset();
  return frame("Game: a teacher who only stumbles", said, el("div", {class: "cb-controls"}, guess.node), stage, el("div", {class: "cb-controls"}, ...[1, 100, 1000, 10000].map(n => button(count(n, "random move"), () => walk(n))), button("Start again", reset)), more);
}

// ------------------------------------------------------------------ 2. one update
export function oneUpdate() {
  let q;
  const said = el("p", {"aria-live": "polite"}), sum = el("p"), chart = svg("svg", {viewBox: "0 0 440 80", role: "img", "aria-label": "Old value, target and new value on a line; the numbers are in the text"});
  const start = slider("Old value Q(s, a)", -5, 10, 0.5, 2, () => { q = start.value; render(); }), reward = slider("Reward", -5, 5, 0.5, 1, () => render()), next = slider("Best next value", -5, 10, 0.5, 5, () => render());
  const alpha = slider("α", 0, 1, 0.05, 0.3, () => render()), gamma = slider("γ", 0, 1, 0.05, 0.9, () => render()), ended = el("input", {type: "checkbox"});
  ended.addEventListener("change", () => render());
  const value = () => { const target = reward.value + (ended.checked ? 0 : gamma.value * next.value); return {target, error: target - q, fresh: q + alpha.value * (target - q)}; };
  function render() {
    const {target, error, fresh} = value(), X = v => 220 + 13 * v;
    chart.replaceChildren(line(10, 40, 430, 40, {"stroke-opacity": .4}), ...[-10, 0, 10].map(v => label(X(v), 62, num(v), {"text-anchor": "middle", "font-size": 13})), line(X(q), 40, X(fresh), 40, {stroke: "#2f7ab8", "stroke-width": 6}),
      svg("circle", {cx: X(q), cy: 40, r: 6, fill: "currentColor"}), svg("circle", {cx: X(target), cy: 40, r: 7, fill: "none", stroke: "#cc7a29", "stroke-width": 3}), svg("circle", {cx: X(fresh), cy: 40, r: 6, fill: "#2f7ab8"}),
      label(10, 16, "black: old, ring: target, blue: new", {"font-size": 13}));
    said.textContent = `Target ${num(reward.value)} + ${ended.checked ? "0, since the run has ended" : `${num(gamma.value)} × ${num(next.value)}`} = ${num(target)}. TD error ${num(target)} − ${num(q)} = ${num(error)}.`;
    sum.textContent = `New value ${num(q)} + ${num(alpha.value)} × ${num(error)} = ${num(fresh)}.`;
  }
  q = start.value; render();
  return frame("One update", el("div", {class: "cb-controls"}, start.node, reward.node, next.node, alpha.node, gamma.node, el("label", {}, ended, " the move reached an end")), chart, said, sum,
    el("div", {class: "cb-controls"}, button("Apply the update", () => { q = value().fresh; render(); }), button("Start again", () => { q = start.value; render(); })));
}

// ------------------------------------------------------------------ 3. the best of ten machines
export function tenMachines() {
  const normal = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()), mean = n => { let s = 0; for (let k = 0; k < n; k++) s += normal(); return s / n; };
  let one, choice, rounds = [];
  const said = el("p", {"aria-live": "polite"}), score = el("p"), row = el("div", {class: "cb-controls"});
  const fresh = () => { one = Array.from({length: 10}, () => mean(5)); choice = null; render(); };
  const take = i => { choice = i; const two = mean(5), later = mean(1000); rounds.push([one[i], two, later]); render(two, later); };
  function render(two, later) {
    row.replaceChildren(...one.map((v, i) => { const b = button(num(v), () => take(i)); b.setAttribute("aria-label", `Machine ${i + 1}, average ${num(v)}`); b.setAttribute("aria-pressed", i === choice); b.disabled = choice !== null; return b; }));
    said.textContent = choice === null ? "Each number is the average of 5 plays on one machine. Which machine will you play 1000 times, and what do you expect from it?"
      : `The machine had shown ${num(one[choice])}. In 5 other plays it brought ${num(two)}, and in your 1000 plays ${num(later)} on average.`;
    const avg = i => num(rounds.reduce((s, r) => s + r[i], 0) / rounds.length);
    score.textContent = rounds.length ? `${count(rounds.length, "round")}. On average your machines had shown ${avg(0)}, a second look gave ${avg(1)}, and they really paid ${avg(2)}.` : "";
  }
  fresh();
  return frame("The best of ten machines", said, row, el("div", {class: "cb-controls"}, button("New machines", fresh), button("Play 100 rounds, always the highest", () => { for (let k = 0; k < 100; k++) { one = Array.from({length: 10}, () => mean(5)); rounds.push([Math.max(...one), mean(5), mean(200)]); } fresh(); })), score);
}
