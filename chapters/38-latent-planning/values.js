// The interactive parts of chapter 38. The rules are those of scratch.py; the value of the pendulum comes from data/value.json, written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GAMMA = 0.9, ROOMS = 13, START = 3;
const SIGNS = [1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1, -1, 1];

// ------------------------------------------------------------------ 1. a row of rooms with a small socket and a charger
const next = (r, a) => r + a - 1, over = r => r === 0 || r === ROOMS - 1, pays = r => r === 0 ? 2 : r === ROOMS - 1 ? 10 : 0;

export function promises(value, length) {                        // what the best plan of this length promises after left, stay, right
  let V = value.slice(), Q;
  for (let k = 0; k < length; k++) {
    Q = V.map((_, r) => over(r) ? [0, 0, 0] : [0, 1, 2].map(a => { const n = next(r, a); return pays(n) + (over(n) ? 0 : GAMMA * V[n]); }));
    V = Q.map(q => Math.max(...q));
  }
  return Q;
}
const best = (() => { let V = Array(ROOMS).fill(0); for (let i = 0; i < 100; i++) V = promises(V, 1).map(q => Math.max(...q)); return V; })();
const first = q => { const top = Math.max(...q); return [1, 2, 0].find(a => q[a] > top - 1e-9); };       // with a draw it stays, then right, then left

export function rowLab() {
  let room, moves, won, timer = null;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 560 210", role: "img", "aria-label": "The rooms, and what the robot believes that each is worth; the text below gives the numbers for the present room"});
  const restart = () => { stop(); room = START; moves = 0; won = 0; render(); };
  const look = slider("Moves in a plan", 1, 12, 1, 3, restart), error = slider("Error of the wrong value", 0, 4, 0.5, 2, restart);
  const belief = el("select", {"aria-label": "Behind the plan it believes in", onchange: () => restart()}, ...[["nothing", "nothing"], ["right", "the right value"], ["wrong", "a wrong value"]].map(([v, t]) => el("option", {value: v}, t)));
  const guess = () => best.map((v, r) => over(r) || belief.value === "nothing" ? 0 : belief.value === "right" ? v : v + error.value * SIGNS[r]);
  const go = button("One move", () => { move(); render(); }), run = button("Let it drive", () => { if (timer) { stop(); return render(); } timer = setInterval(() => { if (!chart.isConnected || done()) { stop(); return render(); } move(); render(); }, 350); render(); });
  const stop = () => { clearInterval(timer); timer = null; }, done = () => over(room) || moves >= 40;
  function move() { if (done()) return; const a = first(promises(guess(), look.value)[room]); room = next(room, a); moves += 1; won += GAMMA ** (moves - 1) * pays(room); }
  function render() {
    const V = guess(), q = promises(V, look.value)[room], X = r => 20 + 40 * r, Y = v => 130 - 9 * v;
    chart.replaceChildren(...V.flatMap((v, r) => [
      svg("rect", {x: X(r), y: 150, width: 38, height: 32, fill: over(r) ? ORANGE : "currentColor", "fill-opacity": over(r) ? 0.75 : 0.08, stroke: "currentColor", "stroke-opacity": 0.4}),
      ...(over(r) ? [label(X(r) + 19, 172, String(pays(r)), {"text-anchor": "middle", "font-size": 15})] : [svg("rect", {x: X(r) + 6, y: Math.min(Y(v), Y(0)), width: 26, height: Math.abs(9 * v), fill: BLUE, "fill-opacity": 0.75})]),
      label(X(r) + 19, 200, String(r), {"text-anchor": "middle", "font-size": 12})]),
      line(20, Y(0), 538, Y(0), {"stroke-opacity": 0.5}), label(20, 14, belief.value === "nothing" ? "It believes in nothing behind the plan" : "What it believes a room is worth", {"font-size": 13}),
      svg("circle", {cx: X(room) + 19, cy: 166, r: 11, fill: BLUE}));
    said.textContent = over(room) ? `It reached the ${room ? "charger" : "small socket"} after ${count(moves, "move")}. That is worth ${num(won, 2)} at the start, and ${num(best[START], 2)} was possible.` : moves >= 40 ? `After 40 moves it is in room ${room} and has nothing. ${num(best[START], 2)} was possible.` : `Room ${room} after ${count(moves, "move")}.`;
    more.textContent = over(room) ? "" : `Its best plans promise ${num(q[0], 2)} if it starts to the left, ${num(q[1], 2)} if it stays, ${num(q[2], 2)} to the right.`;
    go.disabled = done(); run.disabled = done(); run.textContent = timer ? "Pause" : "Let it drive";
  }
  restart();
  return frame("A row of rooms", said, el("div", {class: "cb-controls"}, look.node, el("label", {}, "Behind the plan it believes in ", belief), error.node), chart, el("div", {class: "cb-controls"}, go, run, button("Back to room 3", restart)), more);
}

// ------------------------------------------------------------------ 2. the robot that goes tomorrow
export function tomorrow() {
  const g = 0.9; let place, spent, t, plan;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), table = el("div");
  const again = el("select", {"aria-label": "It makes a new plan", onchange: () => start()}, el("option", {value: "1"}, "after every move"), el("option", {value: "2"}, "after two moves"));
  const NAMES = ["wait", "go"], PLACES = ["the hall", "the room behind the door", "the room further on"];
  const c = slider("Cost of waiting", 0.5, 3, 0.1, 1.5, () => start()), e = slider("Error of the value", 0, 2, 0.1, 1, () => start());
  const value = () => [0, e.value, -e.value], after = (p, a) => p ? 2 : a, costs = (p, a) => p || a ? 0 : c.value;      // only the hall has a choice
  const options = p => (p ? [[1, 1]] : [[0, 0], [0, 1], [1, 1]]).map(([a, b]) => { const m = after(p, a), z = after(m, b), cost = costs(p, a) + g * costs(m, b); return {a, b, z, cost, total: g * g * value()[z] - cost}; });
  const start = () => { place = 0; spent = 0; t = 0; plan = []; render(); };
  function move() {
    if (!plan.length) { const o = options(place).reduce((x, y) => y.total > x.total + 1e-9 ? y : x); plan = [o.a, o.b].slice(0, +again.value); }
    const a = plan.shift();
    spent += g ** t * costs(place, a); place = after(place, a); t += 1; render();
  }
  function render() {
    said.textContent = `After ${count(t, "move")} it is in ${PLACES[place]} and has paid ${num(spent, 2)}.`;
    const list = options(place), top = Math.max(...list.map(o => o.total));
    table.replaceChildren(el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["plan", "costs", "believes in the end", "promise"].map(x => el("th", {}, x)))), el("tbody", {}, ...list.map(o => el("tr", {}, el("td", {}, `${NAMES[o.a]}, then ${NAMES[o.b]}`), el("td", {}, num(o.cost, 2)), el("td", {}, num(value()[o.z], 1)), el("td", {}, num(o.total, 2) + (o.total > top - 1e-9 ? ", its choice" : "")))))));
    more.textContent = plan.length ? `It still has to carry out the rest of its plan: ${NAMES[plan[0]]}.` : "";
  }
  start();
  return frame("Going tomorrow", said, el("div", {class: "cb-controls"}, c.node, e.node, el("label", {}, "It makes a new plan ", again)), table, el("div", {class: "cb-controls"}, button("Make a move", move), button("Ten moves", () => { for (let i = 0; i < 10; i++) move(); }), button("Start again", start)), more);
}

// ------------------------------------------------------------------ 3. the pendulum: short plans, with or without a value
const wrap = a => { const x = (a + Math.PI) % (2 * Math.PI); return (x < 0 ? x + 2 * Math.PI : x) - Math.PI; }, clip = (x, m) => Math.max(-m, Math.min(m, x));
export const pendulum = ([a, w], u, weight = 1) => { const v = clip(w + 0.05 * (15 * weight * Math.sin(a) + 3 * clip(u, 2)), 8); return [a + 0.05 * v, v]; };
export const paid = ([a, w], u) => -(wrap(a) ** 2 + 0.1 * w * w + 0.001 * u * u);

export function readValue({angles, spins, value}) {
  return ([a, w]) => {
    const p = (wrap(a) + Math.PI) / (2 * Math.PI) * (angles - 1), q = (w + 8) / 16 * (spins - 1), i = Math.min(angles - 2, Math.floor(p)), j = Math.min(spins - 2, Math.floor(q)), u = p - i, v = q - j, k = i * spins + j;
    return (1 - u) * (1 - v) * value[k] + (1 - u) * v * value[k + 1] + u * (1 - v) * value[k + spins] + u * v * value[k + spins + 1];
  };
}

const normal = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());

export function search(state, mean, value, weight, gamma) {       // cem() of chapter 34: 3 rounds of 100 plans, the best 10
  const H = mean.length; let m = mean.slice(), d = Array(H).fill(1);
  for (let round = 0; round < 3; round++) {
    const plans = Array.from({length: 100}, () => { const p = m.map((x, t) => clip(x + d[t] * normal(), 2)); let s = state, total = 0, g = 1; for (const u of p) { total += g * paid(s, u); s = pendulum(s, u, weight); g *= gamma; } return [total + g * value(s), p]; });
    const keep = plans.sort((x, y) => y[0] - x[0]).slice(0, 10).map(x => x[1]);
    m = m.map((_, t) => keep.reduce((s, p) => s + p[t], 0) / 10);
    d = d.map((_, t) => Math.sqrt(keep.reduce((s, p) => s + (p[t] - m[t]) ** 2, 0) / 10));
  }
  return m;
}

export async function swingLab(promise) {
  const data = await promise, right = readValue(data);
  let state, plan, t, total, timer = null; const past = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), chart = svg("svg", {viewBox: "0 0 260 240", role: "img", "aria-label": "The rod; its angle is also given as text", style: "max-width: 19rem"});
  const look = slider("Moves in a plan", 1, 20, 1, 5, () => reset()), gravity = slider("Gravity in its model, in % of the real one", 50, 150, 10, 100, () => reset());
  const use = el("input", {type: "checkbox", "aria-label": "Add the value at the end of the plan", onchange: () => reset()});
  const stop = () => { clearInterval(timer); timer = null; };
  const go = button("Start", () => { if (timer) { stop(); return render(); } if (t >= 200) reset(); timer = setInterval(() => { if (!chart.isConnected) return stop(); step(); render(); }, 50); render(); });
  function reset() { stop(); state = [Math.PI, 0]; plan = Array(look.value).fill(0); t = 0; total = 0; render(); }
  function step() {
    if (t >= 200) return;
    plan = search(state, plan, use.checked ? right : () => 0, gravity.value / 100, data.gamma);
    total += paid(state, plan[0]); state = pendulum(state, plan[0]); plan = [...plan.slice(1), 0]; t += 1;
    if (t === 200) { stop(); past.push(`${count(look.value, "move")} ${use.checked ? "with" : "without"} the value${gravity.value === 100 ? "" : `, gravity ${gravity.value} %`}: ${num(total, 0)}`); }
  }
  function render() {
    const [a] = state, x = 130 + 90 * Math.sin(a), y = 120 - 90 * Math.cos(a);
    chart.replaceChildren(svg("circle", {cx: 130, cy: 120, r: 90, fill: "none", stroke: "currentColor", "stroke-opacity": 0.25}), line(130, 120, x, y, {stroke: BLUE, "stroke-width": 9, "stroke-linecap": "round"}), svg("circle", {cx: 130, cy: 120, r: 5, fill: "currentColor"}));
    said.textContent = `Move ${t} of 200, ${num(Math.abs(wrap(a)) * 180 / Math.PI, 0)} degrees from the top, return ${num(total, 0)}.`;
    more.textContent = past.length ? "Your runs: " + past.join("; ") : ""; go.textContent = timer ? "Pause" : t && t < 200 ? "Go on" : "Start";
  }
  const node = frame("The pendulum with short plans", said, el("div", {class: "cb-controls"}, look.node, el("label", {}, use, " Add the value at the end of the plan"), gravity.node), chart, el("div", {class: "cb-controls"}, go, button("Without waiting", () => { stop(); if (t >= 200) reset(); while (t < 200) step(); render(); }), button("Let it hang", () => reset())), more);
  reset();
  node.parts = {right, pendulum, paid, first: () => state};       // read by the browser test
  return node;
}
