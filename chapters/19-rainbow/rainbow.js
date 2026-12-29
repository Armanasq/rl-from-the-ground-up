// The interactive parts of chapter 19. data/best.json holds the best plan of the game, computed in scratch.py and checked by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", SIZE = 10;
const percent = (v, digits = 0) => `${num(100 * v, digits)}\u202f%`;
const between = (v, low, high) => Math.max(low, Math.min(high, v));

// ------------------------------------------------------------------ the game of scratch.py, one at a time
export class Catch {
  constructor(random = Math.random) {
    this.random = random; this.paddle = this.any(SIZE);
    this.balls = [this.any(5), 0].map((row, i) => ({row: i ? 0 : row, x: this.any(SIZE), way: 2 * this.any(2) - 1}));
    this.balls[1].row = this.balls[0].row + 5;
  }
  any(n) { return Math.floor(this.random() * n); }
  picture() { const p = Array.from({length: SIZE}, () => Array(SIZE).fill(0)); p[SIZE - 1][this.paddle] = .5; for (const b of this.balls) p[b.row][b.x] += 1; return p; }
  step(action) {                                                   // 0 left, 1 stay, 2 right; answers with the ball that landed, if one did
    this.paddle = between(this.paddle + action - 1, 0, SIZE - 1);
    let landed = null;
    for (const b of this.balls) {
      b.row = (b.row + 1) % SIZE;
      if (b.row === 0) { b.x = this.any(SIZE); b.way = 2 * this.any(2) - 1; continue; }
      if (b.x + b.way < 0 || b.x + b.way >= SIZE) b.way = -b.way;
      b.x += b.way;
      if (b.row === SIZE - 1) landed = b.x === this.paddle;
    }
    return landed;
  }
  best(plan) {
    const [upper, lower] = [...this.balls].sort((a, b) => a.row - b.row), n = b => 2 * b.x + (b.way + 1) / 2;
    return +plan[upper.row][(this.paddle * 20 + n(upper)) * 20 + n(lower)];
  }
}
function draw(chart, picture, left, top, cell, before) {
  picture.forEach((row, r) => row.forEach((v, c) => {
    chart.append(svg("rect", {x: left + c * cell, y: top + r * cell, width: cell - 1, height: cell - 1, fill: "currentColor", "fill-opacity": .06}));
    if (before && before[r][c]) chart.append(svg("rect", {x: left + c * cell, y: top + r * cell, width: cell - 1, height: cell - 1, fill: ORANGE, "fill-opacity": .35 * Math.min(1, before[r][c])}));
    if (v) chart.append(svg("rect", {x: left + c * cell, y: top + r * cell, width: cell - 1, height: cell - 1, fill: v === .5 ? BLUE : ORANGE}));
  }));
}

// ------------------------------------------------------------------ 1. play it
export function catchGame(data, random = Math.random) {
  let game, before, caught, landed, moves, ghost = false;
  const said = el("p", {class: "big", "aria-live": "polite"}), score = el("p"), places = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 262", role: "img", "aria-label": "A field of ten by ten squares with two falling balls and the paddle in the lowest row; their places are given in the text"});
  const move = (action, n = 1) => {
    let ball = null;
    for (let i = 0; i < n; i++) { before = game.picture(); ball = game.step(action(game)); moves += 1; if (ball !== null) { landed += 1; caught += ball; } }
    render(n > 1 ? `${n} moves played.` : ball === null ? "No ball landed." : ball ? "Caught." : "Lost.");
  };
  const show = button("Show the picture before as well", () => { ghost = !ghost; render(said.textContent); });
  function render(message) {
    said.textContent = message; show.setAttribute("aria-pressed", ghost);
    chart.replaceChildren(); draw(chart, game.picture(), 95, 5, 25, ghost ? before : null);
    const [upper, lower] = [...game.balls].sort((a, b) => a.row - b.row);
    places.textContent = `Paddle in column ${game.paddle}, balls in row ${upper.row}, column ${upper.x} and row ${lower.row}, column ${lower.x}.`;
    score.textContent = `${count(moves, "move")}, ${landed ? `${caught} of ${count(landed, "ball")} caught, ${percent(caught / landed)}` : "no ball has landed yet"}. The best possible player catches ${percent(data.share, 1)} in the long run.`;
  }
  const start = () => { game = new Catch(random); before = game.picture(); caught = landed = moves = 0; render("Catch the balls in the lowest row."); };
  const node = frame("Catch the balls", said, el("div", {class: "cb-controls"}, button("Left", () => move(() => 0)), button("Stay", () => move(() => 1)), button("Right", () => move(() => 2)), show),
    chart, places, score, el("div", {class: "cb-controls"}, button("100 moves at random", () => move(g => g.any(3), 100)), button("100 moves of the best player", () => move(g => g.best(data.plan), 100)), button("Start again", start)));
  node.addEventListener("keydown", e => { const a = {ArrowLeft: 0, ArrowDown: 1, ArrowRight: 2}[e.key]; if (a !== undefined) { e.preventDefault(); move(() => a); } });
  start();
  return node;
}

// ------------------------------------------------------------------ 2. a filter slides over two pictures
const empty = () => [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
const FILTERS = [
  {name: "Any ball", before: empty(), now: [[0, 0, 0], [0, 1, 0], [0, 0, 0]], bias: 0},
  {name: "Ball that moves right", before: [[1, 0, 0], [0, 0, 0], [0, 0, 0]], now: [[0, 0, 0], [0, 1, 0], [0, 0, 0]], bias: -1},
  {name: "Ball that moves left", before: [[0, 0, 1], [0, 0, 0], [0, 0, 0]], now: [[0, 0, 0], [0, 1, 0], [0, 0, 0]], bias: -1},
];
export function convolve(f, before, now) {                        // 10 x 10 in, 8 x 8 out, negative answers become 0
  const out = Array.from({length: 8}, () => []);
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    let s = f.bias;
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) s += f.before[i][j] * before[r + i][c + j] + f.now[i][j] * now[r + i][c + j];
    out[r].push(Math.max(0, s));
  }
  return out;
}
export function filters(random = Math.random) {
  let game, before, now, f = FILTERS[1];
  const said = el("p", {class: "big", "aria-live": "polite"}), work = el("p"), found = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 360", role: "img", "aria-label": "The picture before, the picture now, the two parts of the filter and its answers; the numbers for the chosen place are given in the text"});
  const row = slider("Row", 0, 7, 1, 2, () => render()), column = slider("Column", 0, 7, 1, 2, () => render());
  const choose = FILTERS.map(g => button(g.name, () => { f = g; render(); }));
  const next = () => { before = game.picture(); game.step(1); now = game.picture(); render(); };
  const box = (left, top, cell, r, c) => svg("rect", {x: left + c * cell - 1, y: top + r * cell - 1, width: 3 * cell + 1, height: 3 * cell + 1, fill: "none", stroke: "currentColor", "stroke-width": 2.5});
  const weights = (w, left, top) => w.forEach((line_, i) => line_.forEach((v, j) => chart.append(svg("rect", {x: left + 24 * j, y: top + 24 * i, width: 23, height: 23, fill: "currentColor", "fill-opacity": v ? .3 : .06}), label(left + 24 * j + 11.5, top + 24 * i + 17, v, {"text-anchor": "middle", "font-size": 13}))));
  function render() {
    const r = row.value, c = column.value, out = convolve(f, before, now), s = p => (w => w.flat().reduce((a, v, k) => a + v * p[r + Math.floor(k / 3)][c + k % 3], 0));
    const a = s(before)(f.before), b = s(now)(f.now);
    choose.forEach((node, i) => node.setAttribute("aria-pressed", FILTERS[i] === f));
    chart.replaceChildren(label(10, 16, "the picture before"), label(230, 16, "the picture now"), label(10, 226, "the filter, one part for each picture", {"font-size": 13}), label(270, 226, "answers"));
    draw(chart, before, 10, 26, 18); draw(chart, now, 230, 26, 18);
    chart.append(box(10, 26, 18, r, c), box(230, 26, 18, r, c));
    weights(f.before, 10, 240); weights(f.now, 100, 240); chart.append(label(182, 280, `+ ${num(f.bias)}`.replace("+ −", "− ")));
    out.forEach((line_, i) => line_.forEach((v, j) => chart.append(svg("rect", {x: 270 + 15 * j, y: 236 + 15 * i, width: 14, height: 14, fill: v ? ORANGE : "currentColor", "fill-opacity": v ? Math.min(1, v) : .06}))));
    chart.append(svg("rect", {x: 269 + 15 * c, y: 235 + 15 * r, width: 16, height: 16, fill: "none", stroke: "currentColor", "stroke-width": 2}));
    said.textContent = `Answer at row ${r}, column ${c}: ${num(out[r][c])}.`;
    work.textContent = `Picture before ${num(a)}, picture now ${num(b)}, constant ${num(f.bias)}, sum ${num(a + b + f.bias)}.${a + b + f.bias < 0 ? " The ReLU makes 0 of it." : ""}`;
    const hits = out.flatMap((line_, i) => line_.flatMap((v, j) => v ? [`row ${i}, column ${j} (${num(v)})`] : []));
    found.textContent = hits.length ? `The filter answers at ${hits.join(" and at ")}.` : "The filter answers 0 everywhere.";
  }
  game = new Catch(random);                                       // a fixed start, so that the text can speak about it
  game.paddle = 4; game.balls = [{row: 2, x: 2, way: 1}, {row: 7, x: 6, way: -1}];
  next();
  return frame("Slide a filter over the pictures", el("div", {class: "cb-controls"}, ...choose), el("div", {class: "cb-controls"}, row.node, column.node), said, chart, work, found, el("div", {class: "cb-controls"}, button("Next picture", next)));
}

// ------------------------------------------------------------------ 3. targets that look n moves ahead
export function lookAhead(values, n, wrong, gamma = .95) {        // one round: learn all targets exactly, then copy. values[row], the ball lands after row 8
  return values.map((_, row) => {
    const good = row + n >= 9 ? gamma ** (8 - row) : gamma ** n * values[row + n];
    const lost = wrong && row < 5 && row + n > 5;                  // the recording holds the wrong move from row 5 after its first move
    return lost ? good / 2 : good;
  });
}
export function news() {
  let values, rounds, wrong = false;
  const truth = Array.from({length: 9}, (_, row) => .95 ** (8 - row));
  const said = el("p", {class: "big", "aria-live": "polite"}), list = el("p"), rest = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 170", role: "img", "aria-label": "One bar for every row of the ball, with the learned value and the right value; the numbers are given in the text"});
  const n = slider("Moves in the target", 1, 9, 1, 1, () => start());
  const flaw = button("Half of the recordings hold a wrong move", () => { wrong = !wrong; start(); });
  const step = () => { values = lookAhead(values, n.value, wrong); rounds += 1; render(); };
  function render() {
    flaw.setAttribute("aria-pressed", wrong);
    const known = values.filter(v => v > 0).length, low = values.filter((v, r) => v > 0 && v < truth[r] - 1e-9).length;
    chart.replaceChildren(line(20, 130, 425, 130));
    values.forEach((v, r) => chart.append(svg("rect", {x: 30 + 43 * r, y: 130 - 105 * v, width: 30, height: 105 * v, fill: BLUE}), line(28 + 43 * r, 130 - 105 * truth[r], 62 + 43 * r, 130 - 105 * truth[r], {"stroke-width": 2, "stroke-dasharray": "4 3"}), label(45 + 43 * r, 150, r, {"text-anchor": "middle"})));
    chart.append(label(30, 167, "row of the ball", {"font-size": 13}));
    said.textContent = `After ${rounds === 1 ? "1 copy" : `${rounds} copies`}, ${known} of 9 rows know about the reward.`;
    list.textContent = `Values from row 0 to row 8: ${values.map(v => num(v)).join(", ")}.`;
    rest.textContent = low ? `${count(low, "value")} too low, although the player would make the right move.` : known === 9 ? "All values are right." : "";
  }
  const start = () => { values = Array(9).fill(0); rounds = 0; render(); };
  start();
  return frame("How fast the news of a reward travels", el("div", {class: "cb-controls"}, n.node, flaw), el("div", {class: "cb-controls"}, button("Learn, then copy", step), button("Start again", start)), said, chart, list, rest);
}
