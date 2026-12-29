// The interactive parts of chapter 07. data/solving.json is written by scratch.py and checked by validate.py.
import {drawMap, el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, num, slider} from "../02-descent/descent.js"

const ROOMS = [..."ABCDEFGH"], END = {s: 3, x: -10, c: 10}, ARROW = {up: "↑", down: "↓", left: "←", right: "→"}, ACTIONS = Object.keys(ARROW);
const NAME = {s: "the socket", x: "the stairs", c: "the charger"};
const signedNum = v => v < 0 ? `(${num(v)})` : num(v);

// ------------------------------------------------------------------ 1. spread the news
export function newsGame(page) {
  const q = (v, room) => Object.fromEntries(ACTIONS.map(a => [a, page.next[room][a].reduce((sum, [p, to]) => sum + p * (END[to] ?? -1 + v[to]), 0)]));
  const lead = values => { const [first, second] = ACTIONS.toSorted((a, b) => values[b] - values[a]); return values[first] > values[second] + 1e-9 ? first : null; };
  const aim = Object.fromEntries(ROOMS.map(r => [r, lead(q(page.best, r))]));
  let v, clicks, over, told, least = null;
  const said = el("p", {"aria-live": "polite"}), sum = el("p"), score = el("p", {class: "big"}), stage = el("div");
  const reset = () => { v = Object.fromEntries(ROOMS.map(r => [r, 0])); clicks = 0; over = false; told = ["Choose a room. It looks at its four actions and takes over the value of the best one.", ""]; render(); };
  function update(room) {
    if (over) return;
    const values = q(v, room), best = ACTIONS.reduce((a, b) => values[b] > values[a] + 1e-9 ? b : a), before = v[room];
    const terms = page.next[room][best].map(([p, to]) => `${num(p)} × ${to in END ? signedNum(END[to]) : `(−1 + ${signedNum(v[to])})`}`).join(" + ");
    v[room] = values[best]; clicks += 1;
    told = [`${room} goes from ${num(before)} to ${num(v[room])}.`, `Best action ${best}: ${terms} = ${num(v[room])}`];
    if (ROOMS.every(r => lead(q(v, r)) === aim[r])) { over = true; least = Math.min(least ?? clicks, clicks); }
    render();
  }
  function render() {
    const map = drawMap(page, "The flat with the present value of every room and the action that looks best"), good = ROOMS.filter(r => lead(q(v, r)) === aim[r]).length;
    for (const r of ROOMS) {
      const [x, y] = map.centre[r], a = lead(q(v, r));
      map.top.append(label(x, y + 6, a ? ARROW[a] : "?", {"text-anchor": "middle", "font-size": 38}), label(x, y + 40, num(v[r], 1), {"text-anchor": "middle", "font-size": 19}));
      const hit = svg("rect", {x: x - 50, y: y - 50, width: 100, height: 100, fill: "transparent", class: "turn", role: "button", tabindex: 0, "aria-label": `Update room ${r}`});
      hit.addEventListener("click", () => update(r));
      hit.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); update(r); stage.querySelector(`[aria-label='Update room ${r}']`).focus(); } });
      map.top.append(hit);
    }
    map.root.setAttribute("role", "group");
    stage.replaceChildren(map.root);
    score.textContent = over ? `All 8 arrows are right after ${count(clicks, "update")}.` : `${good} of 8 arrows are right, ${count(clicks, "update")} so far`;
    said.textContent = told[0]; sum.textContent = told[1];
    if (over) sum.textContent += clicks <= 7 ? ". Few players need so few." : `. It can be done in 7. Which room can know its value first?`;
  }
  const again = button("Start again", reset);
  reset();
  return frame("Game: spread the news", score, stage, said, sum, el("div", {class: "cb-controls"}, again));
}

// ------------------------------------------------------------------ 2. your own floor
export function editor(page) {
  const W = 8, H = 6, KINDS = [".", "#", "x", "c", "s"], WORD = {".": "floor", "#": "wall", x: "stairs", c: "charger", s: "socket"};
  const START = ["........", ".######.", ".......c", ".xxxxx..", "........", "...##..."];
  let cells = START.map(r => [...r]), v = {}, sweeps = 0, change = Infinity;
  const said = el("p", {"aria-live": "polite"}), root = svg("svg", {viewBox: `0 0 ${W * 60 + 4} ${H * 60 + 4}`, role: "group", "aria-label": "Your floor"});
  const slip = slider("Slip", 0, 0.6, 0.05, 0.2, () => clear()), gamma = slider("Discount γ", 0.5, 0.99, 0.01, 0.99, () => clear()), fall = slider("Stairs", -50, 0, 1, -10, () => clear());
  const MOVE = {up: [-1, 0], down: [1, 0], left: [0, -1], right: [0, 1]}, SIDE = {up: ["left", "right"], down: ["left", "right"], left: ["up", "down"], right: ["up", "down"]};
  const kind = (r, c) => cells[r]?.[c] ?? "#";
  const at = (r, c, a) => { const [dr, dc] = MOVE[a]; return kind(r + dr, c + dc) === "#" ? [r, c] : [r + dr, c + dc]; };
  const worth = ([r, c]) => ({s: 3, x: fall.value, c: 10})[kind(r, c)] ?? -1 + gamma.value * (v[`${r},${c}`] ?? 0);
  const q = (r, c) => Object.fromEntries(ACTIONS.map(a => [a, (1 - slip.value) * worth(at(r, c, a)) + SIDE[a].reduce((sum, b) => sum + slip.value / 2 * worth(at(r, c, b)), 0)]));
  const rooms = () => cells.flatMap((row, r) => row.map((k, c) => [r, c])).filter(([r, c]) => kind(r, c) === ".");
  function sweep() {
    const next = {}; change = 0;
    for (const [r, c] of rooms()) { const k = `${r},${c}`; next[k] = Math.max(...Object.values(q(r, c))); change = Math.max(change, Math.abs(next[k] - (v[k] ?? 0))); }
    v = next; sweeps += 1;
  }
  const clear = () => { v = {}; sweeps = 0; change = Infinity; render(); };
  const solve = () => { while (change > 1e-6 && sweeps < 5000 && rooms().length) sweep(); render(); };
  function turn(r, c) { cells[r][c] = KINDS[(KINDS.indexOf(cells[r][c]) + 1) % KINDS.length]; clear(); root.querySelector(`[data-at='${r},${c}']`).focus({preventScroll: true}); }
  function render() {
    root.replaceChildren();
    cells.forEach((row, r) => row.forEach((k, c) => {
      const x = 2 + 60 * c, y = 2 + 60 * r;
      root.append(svg("rect", {x, y, width: 60, height: 60, class: k === "#" ? "wall" : k === "x" ? "bad" : k === "." ? "cell" : "good"}));
      if (k === "." && sweeps) {
        const values = q(r, c), top = Math.max(...Object.values(values)), best = ACTIONS.filter(a => values[a] > top - 1e-9);
        root.append(label(x + 30, y + 32, best.length < 4 ? ARROW[best[0]] : "?", {"text-anchor": "middle", "font-size": 26}), label(x + 30, y + 52, num(v[`${r},${c}`], 1), {"text-anchor": "middle", "font-size": 14}));
      } else if (k !== "#" && k !== ".") root.append(label(x + 30, y + 35, WORD[k], {"text-anchor": "middle", "font-size": 14}));
      const hit = svg("rect", {x, y, width: 60, height: 60, fill: "transparent", class: "turn", role: "button", tabindex: 0, "data-at": `${r},${c}`, "aria-label": `Row ${r + 1}, column ${c + 1}: ${WORD[k]}. Change it`});
      hit.addEventListener("click", () => turn(r, c));
      hit.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); turn(r, c); } });
      root.append(hit);
    }));
    said.textContent = !sweeps ? "Click a cell to change it: floor, wall, stairs, charger, socket. Then solve." :
      change <= 1e-6 ? `Solved after ${count(sweeps, "sweep")}.` : `After ${count(sweeps, "sweep")}, the largest change of the last one was ${num(change, 3)}.`;
  }
  render();
  return frame("Your own floor", root, el("div", {class: "cb-controls"}, button("One sweep", () => { sweep(); render(); }), button("Solve", solve), button("First map", () => { cells = START.map(r => [...r]); clear(); })),
    said, el("div", {class: "cb-controls"}, slip.node, gamma.node, fall.node));
}
