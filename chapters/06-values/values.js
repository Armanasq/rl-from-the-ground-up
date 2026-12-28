// The interactive parts of chapter 06. data/values.json is written by scratch.py and checked by validate.py.
import {drawMap, el, frame, route, signed, svg} from "../00-the-problem/world.js"
import {button, count, label, num, slider} from "../02-descent/descent.js"
import {arrows} from "../05-decisions/decisions.js"

const ROOMS = [..."ABCDEFGH"], END = {s: 3, x: -10, c: 10}, OFFER = {...END, move: -1, bonus: 0}, ACTIONS = ["up", "down", "left", "right"];
const NAMES = {west: "The one that goes down from A", socket: "The one that heads for the socket", random: "The one that throws a die for every move", tipsy: "The first one again, but one move in five is random"};
const draw = pairs => { let u = Math.random(); for (const [p, x] of pairs) if ((u -= p) < 0) return x; return pairs.at(-1)[1]; };
const pick = choices => draw(Object.entries(choices).filter(([, p]) => p > 0).map(([a, p]) => [p, a]));

function play(page, policy) {                                     // one run from A: the places and the total
  const path = ["A"];
  let total = 0, room = "A";
  while (ROOMS.includes(room)) { room = draw(page.next[room][pick(policy[room])]); total += END[room] ?? -1; path.push(room); }
  return {path, total};
}
export function solve(page, gamma, policy) {                      // v and q of a policy; without a policy, of the best one
  let v = Object.fromEntries(ROOMS.map(r => [r, 0])), q;
  for (let k = 0; k < 5000; k++) {
    q = Object.fromEntries(ROOMS.map(r => [r, Object.fromEntries(ACTIONS.map(a => [a, page.next[r][a].reduce((sum, [p, to]) => sum + p * (END[to] ?? -1 + gamma * v[to]), 0)]))]));
    const next = Object.fromEntries(ROOMS.map(r => [r, policy ? ACTIONS.reduce((sum, a) => sum + (policy[r][a] ?? 0) * q[r][a], 0) : Math.max(...Object.values(q[r]))]));
    const change = Math.max(...ROOMS.map(r => Math.abs(next[r] - v[r])));
    v = next;
    if (change < 1e-10) break;
  }
  return {v, q};
}
const shown = policy => Object.fromEntries(ROOMS.map(r => { const [a, p] = Object.entries(policy[r]).reduce((x, y) => y[1] > x[1] ? y : x); return [r, p > 0.3 ? a : "?"]; }));

// ------------------------------------------------------------------ 1. name a fair price
export function priceGame(page) {
  const keys = ["west", "socket", "random", "tipsy"];
  let round = 0, runs = [], done = false, last = null;
  const misses = [];
  const title = el("p", {class: "big"}), seen = el("p", {"aria-live": "polite"}), said = el("p", {"aria-live": "polite"}), score = el("p"), stage = el("div");
  const price = slider("Your price", -40, 10, 0.5, 0, () => {});
  const watch = button("Watch one run", () => { last = play(page, page.policies[keys[round]]); runs.push(last.total); render(); });
  const buy = button("Buy 1000 runs", () => {
    const policy = page.policies[keys[round]], fair = page.values[keys[round]].A;
    let sum = 0; for (let k = 0; k < 1000; k++) sum += play(page, policy).total;
    const mean = sum / 1000, miss = Math.abs(price.value - fair);
    misses.push(miss); done = true; render();
    said.textContent = `The 1000 runs brought ${num(mean)} each, and you paid ${num(price.value, 1)} each. The fair price is ${num(fair)}, so you were ${num(miss, 1)} off.`;
  });
  const next = button("Next robot", () => { round += 1; if (round === keys.length) { round = 0; misses.length = 0; } runs = []; done = false; last = null; price.set({value: 0}); render(); });
  function render() {
    title.textContent = `${NAMES[keys[round]]}`;
    const map = drawMap(page, "The flat, with the run you watched last");
    if (last) map.top.append(svg("polyline", {points: route(map.centre, last.path), class: "path"}));
    stage.replaceChildren(map.root);
    seen.textContent = runs.length ? `Totals so far: ${runs.slice(-12).map(t => signed(t) || 0).join(", ")}${runs.length > 12 ? " (the last 12)" : ""}.` : "Nothing watched yet.";
    if (!done) said.textContent = "Each run pays you its total. A negative price means that you want to be paid for taking it.";
    watch.disabled = done; buy.disabled = done; next.disabled = !done;
    next.textContent = round === keys.length - 1 ? "Play again" : "Next robot";
    score.textContent = misses.length === keys.length ? `All four robots priced. On average you were ${num(misses.reduce((a, b) => a + b) / keys.length, 1)} off.` : `Robot ${round + 1} of ${keys.length}`;
  }
  render();
  return frame("Game: name a fair price", title, stage, seen, el("div", {class: "cb-controls"}, watch, price.node, buy, next), said, score);
}

// ------------------------------------------------------------------ 2. patience
export function patience(page) {
  const said = el("p", {"aria-live": "polite"}), stage = el("div");
  const gamma = slider("Discount γ", 0, 1, 0.01, 0.9, () => render());
  function render() {
    const g = gamma.value, {v, q} = solve(page, g), best = {};
    for (const r of ROOMS) best[r] = ACTIONS.reduce((a, b) => q[r][b] > q[r][a] + 1e-9 ? b : a);
    stage.replaceChildren(arrows(page, OFFER, best, v));
    said.textContent = `The 10 points of the charger, five moves away, count as ${num(10 * g ** 4)} in A, and the 3 of the socket, three moves away, as ${num(3 * g ** 2)}. ` +
      `The best action in A is ${best.A}.`;
  }
  render();
  return frame("Patience", el("div", {class: "cb-controls"}, gamma.node), stage, said);
}

// ------------------------------------------------------------------ 3. inside a value
export function inspector(page) {
  const names = {west: "Down from A", socket: "To the socket", random: "Die", tipsy: "One in five random"};
  let key = "west", room = "E";
  const said = el("p", {"aria-live": "polite"}), stage = el("div"), body = el("tbody");
  const gamma = slider("Discount γ", 0, 1, 0.05, 1, () => render());
  const tabs = Object.entries(names).map(([k, text]) => button(text, () => { key = k; render(); }));
  const rooms = ROOMS.map(r => button(r, () => { room = r; render(); }));
  function render() {
    const policy = page.policies[key], {v, q} = solve(page, gamma.value, policy);
    tabs.forEach((b, i) => b.setAttribute("aria-pressed", Object.keys(names)[i] === key)); rooms.forEach((b, i) => b.setAttribute("aria-pressed", ROOMS[i] === room));
    stage.replaceChildren(arrows(page, OFFER, shown(policy), v));
    body.replaceChildren(...ACTIONS.map(a => el("tr", {}, el("td", {}, a), el("td", {}, num(policy[room][a] ?? 0)), el("td", {}, num(q[room][a])), el("td", {}, num((policy[room][a] ?? 0) * q[room][a])))));
    const top = ACTIONS.reduce((a, b) => q[room][b] > q[room][a] + 1e-9 ? b : a);
    said.textContent = `The last column adds up to v(${room}) = ${num(v[room])}. The highest q in ${room} belongs to ${top}.`;
  }
  render();
  return frame("Inside a value", el("div", {class: "cb-controls"}, ...tabs, gamma.node), stage, el("div", {class: "cb-controls"}, ...rooms),
    el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["action", "π", "q", "π × q"].map(t => el("th", {}, t)))), body), said);
}
