// The interactive parts of chapter 17. They compute everything here; validate.py computes the same numbers and tests/test_browser_17.py compares.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const big = n => n < 1e6 ? String(Math.round(n)).replace(/\B(?=(\d{3})+$)/g, " ") : `${num(n / 10 ** Math.floor(Math.log10(n)), 1)} × 10${String(Math.floor(Math.log10(n))).replace(/\d/g, d => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d])}`;

// ------------------------------------------------------------------ 1. which step do you replay?
export function replayGame(random = Math.random) {
  const ROOMS = 4, GAMMA = 0.9, goal = [...Array(ROOMS).keys()].map(r => GAMMA ** (ROOMS - 1 - r));
  const kinds = goal.flatMap((_, r) => [1, 0].map(right => ({room: r, right, copies: 2 ** (ROOMS - 1 - r)})));
  const steps = kinds.flatMap(k => Array(k.copies).fill(k));                                        // the 30 steps of all 16 runs
  let q, replays, drawn, finished;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), body = el("tbody");
  function replay(k, byChance) {
    if (finished) return;
    const old = q[k.room][k.right], next = k.room === ROOMS - 1 ? 1 : GAMMA * Math.max(...q[k.room + 1]), now = k.right ? next : 0;
    q[k.room][k.right] = now;
    replays += 1; drawn += byChance ? 1 : 0;
    finished = goal.every((g, r) => Math.abs(q[r][1] - g) < 1e-9);
    more.textContent = `Replayed: room ${k.room + 1}, ${k.right ? "right" : "wrong"} button. Its value ${Math.abs(now - old) < 1e-12 ? `stays ${num(now)}, nothing was learned` : `goes from ${num(old)} to ${num(now)}`}.`;
  }
  const chance = () => replay(steps[Math.floor(random() * steps.length)], true);
  function render() {
    said.textContent = finished ? `Finished. All values are right after ${count(replays, "replayed step")}${drawn === 0 ? ", all chosen by you" : drawn === replays ? ", all drawn by chance" : ""}.`
      : replays === 0 ? "All values are 0. Replay steps until the first room knows about the treasure." : `${count(replays, "step")} replayed so far.`;
    body.replaceChildren(...goal.map((_, r) => el("tr", {}, el("td", {}, `room ${r + 1}`), ...[1, 0].map(right => {
      const k = kinds.find(k => k.room === r && k.right === right), b = button(`Replay (${k.copies} in memory)`, () => { replay(k, false); render(); });
      b.setAttribute("aria-label", `Replay room ${r + 1} ${right ? "right" : "wrong"}`); b.disabled = finished;
      return el("td", {}, el("div", {}, num(q[r][right])), b);
    }))));
  }
  const start = () => { q = goal.map(() => [0, 0]); replays = drawn = 0; finished = false; more.textContent = ""; render(); };
  const node = frame("Game: which step do you replay?", said, el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["", "right button", "wrong button"].map(t => el("th", {}, t)))), body), more,
    el("div", {class: "cb-controls"}, button("One by chance", () => { chance(); render(); }), button("By chance to the end", () => { while (!finished) chance(); render(); }), button("Start again", start)));
  start();
  return node;
}

// ------------------------------------------------------------------ 2. a tree of sums
export function treeGame(random = Math.random) {
  let leaves, nodes, draw, right, tried, answered;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), buttons = el("div", {class: "cb-controls"});
  const chart = svg("svg", {viewBox: "0 0 440 215", role: "img", "aria-label": "A tree with four leaves; every node holds the sum of the two nodes below it"});
  const POS = [null, [220, 28], [120, 100], [320, 100], [65, 172], [170, 172], [270, 172], [375, 172]];
  function build(next, value) {
    leaves = next; nodes = [null, 0, leaves[0] + leaves[1], leaves[2] + leaves[3], ...leaves]; nodes[1] = nodes[2] + nodes[3];
    draw = value; answered = false; more.textContent = "";
    said.textContent = `The number drawn is ${num(draw, 1)}. Which leaf does it reach?`;
    node.task = {leaves, draw};                                  // read by the browser test
    render([]);
  }
  function walk() {
    const path = [1], words = [];
    let i = 1, d = draw;
    while (i < 4) {
      const l = nodes[2 * i];
      if (d < l) { words.push(`${num(d, 1)} is below ${l}, go left`); i = 2 * i; }
      else { words.push(`${num(d, 1)} is not below ${l}, go right with ${num(d, 1)} − ${l} = ${num(d - l, 1)}`); d -= l; i = 2 * i + 1; }
      path.push(i);
    }
    return {path, words, leaf: i - 4};
  }
  function answer(leaf) {
    const w = walk();
    if (!answered) { tried += 1; right += leaf === w.leaf ? 1 : 0; }
    answered = true;
    said.textContent = leaf === w.leaf ? `Yes, leaf ${leaf + 1}.` : `No, it is leaf ${w.leaf + 1}.`;
    more.textContent = `${w.words.join(". Then ")}. ${right} of ${tried} right.`;
    render(w.path);
  }
  function render(path) {
    chart.replaceChildren(...[2, 3, 4, 5, 6, 7].map(i => { const [a, b] = POS[i], [c, d] = POS[i >> 1]; return line(a, b - 16, c, d + 16, path.includes(i) ? {stroke: ORANGE, "stroke-width": 3} : {"stroke-opacity": .5}); }),
      ...[1, 2, 3, 4, 5, 6, 7].flatMap(i => [svg("circle", {cx: POS[i][0], cy: POS[i][1], r: 17, fill: "none", stroke: path.includes(i) ? ORANGE : "currentColor", "stroke-width": path.includes(i) ? 3 : 1}), label(POS[i][0], POS[i][1] + 5, nodes[i], {"text-anchor": "middle"})]),
      ...[4, 5, 6, 7].map(i => label(POS[i][0], 210, `leaf ${i - 3}`, {"text-anchor": "middle"})));
  }
  const next = () => { const l = [0, 0, 0, 0].map(() => 1 + Math.floor(9 * random())); build(l, Math.floor(10 * random() * l.reduce((a, b) => a + b)) / 10); };
  buttons.replaceChildren(...[0, 1, 2, 3].map(i => button(`Leaf ${i + 1}`, () => answer(i))), button("Next one", next));
  const node = frame("Find the leaf", said, chart, buttons, more);
  right = tried = 0;
  build([3, 1, 4, 2], 7);
  return node;
}

// ------------------------------------------------------------------ 3. eight rooms, one doubt or eight
export function doubtGame(random = Math.random) {
  const ROOMS = 8;
  let runs, found, far, last;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 90", role: "img", "aria-label": "Eight rooms and the treasure; the rooms that the last run passed are filled"});
  const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  const tail = x => { let s = 0; const h = 0.001; for (let z = x + h / 2; z < 9; z += h) s += Math.exp(-z * z / 2) * h; return s / Math.sqrt(2 * Math.PI); };
  const behind = slider("Learned disadvantage of the right button", 0, 2, 0.1, 0.5, () => start()), hold = el("input", {type: "checkbox"});
  hold.addEventListener("change", () => start());
  function run() {
    let room = 0, noise = normal();
    while (room < ROOMS && noise > behind.value) { room += 1; if (!hold.checked) noise = normal(); }
    runs += 1; last = room; far = Math.max(far, room); found += room === ROOMS ? 1 : 0;
  }
  const go = n => () => { for (let i = 0; i < n; i++) run(); render(); };
  const start = () => { runs = found = far = 0; last = null; render(); };
  function render() {
    const p = tail(behind.value), all = hold.checked ? p : p ** ROOMS;
    chart.replaceChildren(...[...Array(ROOMS).keys()].map(r => svg("rect", {x: 10 + 46 * r, y: 25, width: 40, height: 40, fill: last !== null && r < last ? BLUE : "none", stroke: "currentColor"})),
      svg("circle", {cx: 405, cy: 45, r: 16, fill: last === ROOMS ? ORANGE : "none", stroke: ORANGE, "stroke-width": 2}), label(10, 85, "room 1"), label(405, 85, "treasure", {"text-anchor": "middle"}));
    said.textContent = runs === 0 ? "No runs yet." : `${big(runs)} ${runs === 1 ? "run" : "runs"}, the treasure was reached ${found === 1 ? "once" : `${big(found)} times`}. The longest run passed ${count(far, "room")}.`;
    more.textContent = `The chance to press the right button in one room is ${num(p, 3)}. A whole run reaches the treasure once in ${1 / all < 100 ? num(1 / all, 1) : big(1 / all)} runs on average.`;
  }
  start();
  return frame("Eight rooms in the dark", el("div", {class: "cb-controls"}, behind.node, el("label", {}, hold, " one random number for the whole run")), said, chart, el("div", {class: "cb-controls"}, button("1 run", go(1)), button("100 runs", go(100)), button("100 000 runs", go(1e5)), button("Start again", start)), more);
}
