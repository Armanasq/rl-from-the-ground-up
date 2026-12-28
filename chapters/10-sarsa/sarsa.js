// The interactive parts of chapter 10. data/cliff.json is written by scratch.py and checked by validate.py.
import {el, frame, signed, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const MOVE = {up: [-1, 0], down: [1, 0], left: [0, -1], right: [0, 1]}, NAMES = Object.keys(MOVE), ROW = {2: "the edge", 1: "the middle row", 0: "the top row"};
const go = ([r, c], a) => {
  r = Math.min(3, Math.max(0, r + MOVE[a][0])); c = Math.min(11, Math.max(0, c + MOVE[a][1]));
  return r === 3 && c > 0 && c < 11 ? [[3, 0], -100, false] : [[r, c], -1, r === 3 && c === 11];
};
export function drawCliff(name) {                                // 36 units per field
  const root = svg("svg", {viewBox: "0 0 436 148", role: "img", "aria-label": name, style: "max-width: 44rem"}), top = svg("g");
  for (let r = 0; r < 4; r++) for (let c = 0; c < 12; c++) root.append(svg("rect", {x: 2 + 36 * c, y: 2 + 36 * r, width: 36, height: 36, class: r === 3 && c > 0 && c < 11 ? "bad" : r === 3 && c === 11 ? "good" : "cell"}));
  root.append(label(20, 145, "start", {"text-anchor": "middle", "font-size": 10}), label(416, 134, "goal", {"text-anchor": "middle", "font-size": 12}), label(218, 134, "cliff, −100 and back to the start", {"text-anchor": "middle", "font-size": 13}), top);
  return {root, top, centre: ([r, c]) => [20 + 36 * c, 20 + 36 * r]};
}

// ------------------------------------------------------------------ 1. drive along the cliff
export function cliffGame(page) {
  let place, total, over, trail, finished = [];
  const map = drawCliff("Four rows of twelve fields with a cliff along the lower side; your position is given in the text"), dot = svg("circle", {r: 9, class: "robot"}), track = svg("polyline", {class: "path", style: "stroke-width: 3"});
  map.top.append(track, dot);
  const said = el("p", {class: "big", "aria-live": "polite"}), score = el("p"), test = el("p", {"aria-live": "polite"});
  const pads = NAMES.map(a => button({up: "↑", down: "↓", left: "←", right: "→"}[a], () => press(a)));
  pads.forEach((b, i) => b.setAttribute("aria-label", NAMES[i]));
  const again = button("New drive", start);
  const plans = [2, 1, 0].map(row => button(`1000 drives along ${ROW[row]}`, () => {
    let sum = 0;
    for (let k = 0; k < 1000; k++) { let x = [3, 0], done = false, r; while (!done) { const plan = x[1] === 11 ? "down" : x[0] > row ? "up" : x[0] < row ? "down" : "right"; [x, r, done] = go(x, Math.random() < .1 ? NAMES[Math.floor(4 * Math.random())] : plan); sum += r; } }
    test.textContent = `The robot drove 1000 times along ${ROW[row]}, with the same shaky steering. Average total ${num(sum / 1000, 1)}. The exact value is ${num(page["0.1"][row], 1)}.`;
  }));
  function start() { place = [3, 0]; total = 0; over = false; trail = [place]; render("Bring the robot to the goal. Each move costs 1."); }
  function press(wish) {
    const slip = Math.random() < 0.1, a = slip ? NAMES[Math.floor(4 * Math.random())] : wish, [next, r, done] = go(place, a);
    total += r; over = done; trail.push(next); place = next;
    if (r === -100) trail = [next];
    if (done) finished.push(total);
    render((slip && a !== wish ? `The steering slipped and went ${a}. ` : "") + (r === -100 ? "You fell. That costs 100, and you are back at the start." : done ? `You arrived with a total of ${signed(total)}.` : `One move ${a}.`));
  }
  function render(text) {
    said.textContent = text;
    const [x, y] = map.centre(place); dot.style.transform = `translate(${x}px, ${y}px)`;
    track.setAttribute("points", trail.map(p => map.centre(p).join(",")).join(" "));
    pads.forEach(b => b.disabled = over);
    score.textContent = `Total so far ${signed(total) || 0}. ` + (finished.length ? `Finished drives: ${finished.slice(-8).map(signed).join(", ")}, on average ${num(finished.reduce((a, b) => a + b) / finished.length, 1)}.` : "No finished drive yet.");
  }
  start();
  return frame("Game: along the cliff with shaky steering", said, map.root, el("div", {class: "cb-controls"}, ...pads, again), score, el("div", {class: "cb-controls"}, ...plans), test);
}

// ------------------------------------------------------------------ 2. which route, for which player
export function routes(page) {
  const said = el("p", {"aria-live": "polite"}), body = el("tbody"), map = drawCliff("The best route for this share of random moves");
  const share = slider("Share of random moves ε", 0, 0.3, 0.01, 0.1, () => render());
  function render() {
    const now = page[String(share.value)] ?? page[share.value.toFixed(1)], row = now.row;
    map.top.replaceChildren(svg("polyline", {class: "path", points: [[3, 0], [row, 0], [row, 11], [3, 11]].map(p => map.centre(p).join(",")).join(" ")}));
    body.replaceChildren(...[2, 1, 0].map(r => el("tr", {}, el("td", {}, ROW[r]), el("td", {}, num(now[r], 1)))));
    said.textContent = `Best for this player: along ${ROW[row]}. A player who does the best thing in every field, also after a slip, gets ${num(now.best, 1)}.`;
  }
  render();
  return frame("Which route for which player", el("div", {class: "cb-controls"}, share.node), map.root, el("table", {class: "table"}, el("thead", {}, el("tr", {}, el("th", {}, "route"), el("th", {}, "average total"))), body), said);
}
