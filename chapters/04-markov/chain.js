// The interactive parts of chapter 04. data/chain.json is written by scratch.py and checked by validate.py.
import {drawMap, el, frame, signed, svg} from "../00-the-problem/world.js"
import {button, count, label, slider} from "../02-descent/descent.js"

const NAME = {s: "the socket", x: "the stairs", c: "the charger"}, BLUE = "#2f7ab8";
const place = name => NAME[name] ?? `room ${name}`;
export const move = (P, where) => P[0].map((_, j) => where.reduce((sum, w, i) => sum + w * P[i][j], 0));
const after = (P, n) => { let w = P.map((_, i) => i === 0 ? 1 : 0); for (let k = 0; k < n; k++) w = move(P, w); return w; };
const percent = v => v === 0 ? "" : v < 0.001 ? "<0.1 %" : `${(100 * v).toFixed(v < 0.0995 ? 1 : 0)} %`;

function shade(map, places, where) {                             // one blue square per place, as dark as it is likely
  const layer = svg("g");
  [...places].forEach((name, i) => {
    const [x, y] = map.centre[name];
    layer.append(svg("rect", {x: x - 50, y: y - 50, width: 100, height: 100, fill: BLUE, "fill-opacity": 0.75 * where[i], "pointer-events": "none"}),
      label(x, y + 38, percent(where[i]), {"text-anchor": "middle", "font-size": 19, "pointer-events": "none", class: "share"}));
  });
  return layer;
}

// ------------------------------------------------------------------ 1. where is the robot?
export function whereGame(page, random = Math.random) {
  const P = page.routes.west.P, places = page.places;
  let moves, truth, open, rounds = 0, hits = 0, fair = 0;
  const said = el("p", {class: "big", "aria-live": "polite"}), score = el("p", {"aria-live": "polite"}), stage = el("div");
  const next = button("Next round", start), show = button("Show me the answer", () => reveal(null));
  function start() {
    moves = page.moves[Math.floor(random() * page.moves.length)]; open = false;
    let at = 0;
    for (let k = 0; k < moves; k++) { let u = random(); const row = P[at]; let j = 0; while (j < row.length - 1 && u >= row[j]) u -= row[j++]; at = j; }
    truth = places[at]; node.truth = truth;                      // read by the browser test
    draw(`The robot left room A ${moves} moves ago. Where is it now?`);
  }
  function reveal(guess) {
    if (open) return;
    const where = after(P, moves), top = Math.max(...where), best = places[where.indexOf(top)];
    open = true;
    if (guess) { rounds += 1; hits += guess === truth; fair += top; }
    draw(`${guess === truth ? "Found. It" : guess ? `Not in ${place(guess)}. It` : "The robot"} is ${NAME[truth] ? "at" : "in"} ${place(truth)}. After ${moves} moves the best guess is ${place(best)}, with ${percent(top)}.`);
    next.focus();
  }
  function draw(message) {
    said.textContent = message; show.disabled = open; next.disabled = !open;
    score.textContent = rounds ? `Found ${hits} of ${rounds}. Always taking the most likely place would find ${fair.toFixed(1)} of these on average.` : "No round played yet.";
    const map = drawMap(page, "The flat; choose the place where you expect the robot");
    if (open) map.top.append(shade(map, places, after(P, moves)));
    for (const name of places) {
      const [x, y] = map.centre[name];
      if (open) { if (name === truth) map.top.append(svg("circle", {cx: x - (NAME[name] ? 36 : 0), cy: y + (NAME[name] ? 32 : 0), r: 12, class: "robot"})); continue; }
      const cell = svg("rect", {x: x - 50, y: y - 50, width: 100, height: 100, fill: "transparent", class: "turn", role: "button", tabindex: 0, "aria-label": `Guess ${place(name)}`});
      cell.addEventListener("click", () => reveal(name));
      cell.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); reveal(name); } });
      map.top.append(cell);
    }
    stage.replaceChildren(map.root);
  }
  const node = frame("Game: where is the robot", said, stage, el("div", {class: "cb-controls"}, next, show), score);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. probability on the move
export function flow(page) {
  const names = Object.keys(page.routes), places = page.places;
  let name = "west";
  const said = el("p", {"aria-live": "polite"}), stage = el("div");
  const n = slider("Moves", 0, 30, 1, 0, () => render());
  const choose = names.map(k => button(`${k[0].toUpperCase()}${k.slice(1)} route`, () => { name = k; render(); }));
  const go = d => { n.set({value: Math.max(0, Math.min(30, n.value + d))}); render(); };
  function render() {
    const where = after(page.routes[name].P, n.value), done = where.slice(8).reduce((a, b) => a + b, 0), map = drawMap(page, "The probability of every place after the chosen number of moves; the shares of the ends are also in the text");
    choose.forEach((b, i) => b.setAttribute("aria-pressed", names[i] === name));
    map.top.append(shade(map, places, where));
    stage.replaceChildren(map.root);
    said.textContent = `After ${count(n.value, "move")}, ${(100 * done).toFixed(1)} % of the runs have ended: ${[...places].slice(8).map((k, i) => `${(100 * where[8 + i]).toFixed(1)} % at ${NAME[k]}`).join(", ")}.`;
  }
  render();
  return frame("Probability on the move", el("div", {class: "cb-controls"}, ...choose), stage, said,
    el("div", {class: "cb-controls"}, button("One move back", () => go(-1)), button("One move", () => go(1)), n.node));
}
