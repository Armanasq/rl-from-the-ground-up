// The interactive parts of chapter 32. The rules are the ones of scratch.py; tests/test_browser_32.py compares numbers done by hand.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", MOVE = {up: [-1, 0], down: [1, 0], left: [0, -1], right: [0, 1]}, ACTIONS = Object.keys(MOVE), ARROW = {up: "↑", down: "↓", left: "←", right: "→"};

// ------------------------------------------------------------------ the hall: # is a wall, S the start, G the goal
class Hall {
  constructor(rows) { this.build(rows); this.start = this.find("S"); this.goal = this.find("G"); }
  build(rows) { this.rows = rows.map(r => [...r]); this.h = rows.length; this.w = rows[0].length; }
  find(mark) { const r = this.rows.findIndex(row => row.includes(mark)); return r * this.w + this.rows[r].indexOf(mark); }
  mark(cell) { return this.rows[Math.floor(cell / this.w)][cell % this.w]; }
  look(cell, a) {
    const [dr, dc] = MOVE[ACTIONS[a]], r = Math.floor(cell / this.w) + dr, c = cell % this.w + dc;
    const to = r < 0 || c < 0 || r >= this.h || c >= this.w || this.rows[r][c] === "#" ? cell : r * this.w + c;
    return [to, +(to === this.goal), to === this.goal];
  }
  draw(text, {names = () => "", robot = null, arrows = null} = {}) {
    const root = svg("svg", {viewBox: `0 0 ${60 * this.w + 4} ${60 * this.h + 4}`, role: "img", "aria-label": text});
    for (let cell = 0; cell < this.w * this.h; cell++) {
      const x = 2 + 60 * (cell % this.w), y = 2 + 60 * Math.floor(cell / this.w), m = this.mark(cell);
      root.append(svg("rect", {x, y, width: 60, height: 60, class: m === "#" ? "wall" : m === "G" ? "good" : "cell"}));
      if (m === "G") root.append(label(x + 30, y + 37, "goal", {"text-anchor": "middle", "font-size": 18}));
      else if (m !== "#") {
        root.append(label(x + 5, y + 16, names(cell), {"font-size": 14}));
        if (cell === this.start) root.append(label(x + 55, y + 16, "start", {"text-anchor": "end", "font-size": 12}));
        const a = arrows?.(cell);
        if (a) root.append(label(x + 30, y + 40, a[0], {"text-anchor": "middle", "font-size": 26}), label(x + 30, y + 56, a[1] ?? "", {"text-anchor": "middle", "font-size": 13}));
      }
      if (cell === robot) root.append(svg("circle", {cx: x + 47, cy: y + 47, r: 8, class: "robot"}));
    }
    return root;
  }
}
const top = row => { const m = Math.max(...row), all = [0, 1, 2, 3].filter(a => row[a] === m); return [m, all]; };

// ------------------------------------------------------------------ 1. which memory first?
export function replayGame(page, random = Math.random) {
  const hall = new Hall(page.small), letters = {}; let next = 0;
  for (let cell = 0; cell < hall.w * hall.h; cell++) if (![..."#G"].includes(hall.mark(cell))) letters[cell] = "ABCDEFHIJKLMNOPQRSTU"[next++];
  const book = []; let cell = hall.start;
  for (const name of page.walk) { const a = ACTIONS.indexOf(name), [to, r, over] = hall.look(cell, a); book.push({cell, a, to, r, over}); cell = to; }
  book.sort((x, y) => x.cell - y.cell || x.a - y.a);
  let q, used, chance, said;
  const stage = el("div"), message = el("p", {"aria-live": "polite"}), score = el("p", {class: "big"}), list = el("div", {class: "cb-controls"});
  const name = c => c === hall.goal ? "the goal" : letters[c], knows = () => Math.max(...q[hall.start]) > 0;
  function replay(line, byChance) {
    const old = q[line.cell][line.a], best = line.over ? 0 : Math.max(...q[line.to]);
    q[line.cell][line.a] = line.r + 0.95 * best; used += 1; chance += byChance;
    const fresh = q[line.cell][line.a];
    said = `${letters[line.cell]}${ARROW[ACTIONS[line.a]]} led to ${name(line.to)} and paid ${line.r}. ` + (line.over ? "There the run ended, so the target is 1." : `${name(line.to)} is worth ${num(best, 3)}, so the target is 0.95 × ${num(best, 3)} = ${num(fresh, 3)}.`)
      + (fresh === old ? " Nothing new." : ` The value goes from ${num(old, 3)} to ${num(fresh, 3)}.`);
  }
  const press = line => { replay(line, 0); render(); };
  const draw = many => { do replay(book[Math.floor(random() * book.length)], 1); while (many && !knows()); render(); };
  const buttons = book.map(line => { const b = button(`${letters[line.cell]}${ARROW[ACTIONS[line.a]]}`, () => press(line)); b.setAttribute("aria-label", `Replay ${ACTIONS[line.a]} in ${letters[line.cell]}`); return b; });
  list.append(...buttons);
  const one = button("Draw one by chance", () => draw(false)), all = button("Draw until A knows the way", () => draw(true));
  const reset = () => { q = Array.from({length: hall.w * hall.h}, () => [0, 0, 0, 0]); const last = book.find(l => l.over); q[last.cell][last.a] = 1; used = chance = 0; said = `The last move paid 1, so ${letters[last.cell]}→ is worth 1. All other values are 0. Which memory do you replay first?`; render(); };
  function render() {
    stage.replaceChildren(hall.draw("The hall with the best known value and its direction in every field; changes are given in the text", {names: c => letters[c], robot: hall.start, arrows: c => { const [m, a] = top(q[c]); return m > 0 ? [ARROW[ACTIONS[a[0]]], num(m, 2)] : null; }}));
    message.textContent = said;
    const done = knows();
    score.textContent = `${count(used, "replay")}. ` + (done ? "A knows the way." : "A does not know the way yet.");
    [...buttons, one, all].forEach(b => b.disabled = done);
    end.textContent = done ? `You needed ${used}${chance ? `, ${chance} of them by chance` : ""}. The fewest is 10, from the goal backwards. By chance alone it takes 150 on average.` : "";
  }
  const end = el("p", {"aria-live": "polite"});
  reset();
  const node = frame("Game: which memory first?", el("div", {class: "cb-panels"}, stage, el("div", {}, score, message, end)), list, el("div", {class: "cb-controls"}, one, all, button("Start again", reset)));
  return node;
}

// ------------------------------------------------------------------ 2. what a real move costs
export function priceOfMoves(found) {
  const said = el("p", {"aria-live": "polite"}), body = el("tbody"), ns = Object.keys(found).map(Number).sort((a, b) => a - b);
  const median = v => { const s = [...v].sort((a, b) => a - b), k = s.length >> 1; return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2; };
  const price = slider("A real move takes as long as this many updates, 10 to the power", 0, 6, 1, 0, () => render());
  function render() {
    const R = 10 ** price.value, moves = ns.map(n => median(found[n].map(x => x[1]))), time = ns.map((n, i) => moves[i] * (R + n + 1)), best = Math.min(...time), worst = Math.max(...time);
    body.replaceChildren(...ns.map((n, i) => el("tr", {}, el("td", {}, `${n}`), el("td", {}, `${Math.round(moves[i])}`), el("td", {}, `${Math.round(moves[i] * (n + 1))}`),
      el("td", {}, `${num(time[i] / best, 2)}${time[i] === best ? ", best" : ""}`))));
    said.textContent = `With 1 real move = ${R.toLocaleString("en")} update${R === 1 ? "" : "s"}, the best choice is n = ${ns[time.indexOf(best)]}. The slowest, n = ${ns[time.indexOf(worst)]}, takes ${num(worst / best, 1)} times as long.`;
  }
  render();
  return frame("What a real move costs", el("div", {class: "cb-controls"}, price.node), said,
    el("table", {}, el("thead", {}, el("tr", {}, ...["n", "real moves", "updates", "time, best = 1"].map(t => el("th", {}, t)))), body));
}

// ------------------------------------------------------------------ 3. a world that changes
class Learner {
  constructor(hall, kappa) { Object.assign(this, {hall, kappa, q: Array.from({length: 54}, () => [0, 0, 0, 0]), book: new Map(), pairs: [], last: new Map(), cell: hall.start, t: 0, goals: 0, curve: [0]}); }
  write(key, line) { if (!this.book.has(key)) this.pairs.push(key); this.book.set(key, line); }
  learn(cell, a, r, to, over) { this.q[cell][a] = r + (over ? 0 : 0.95 * Math.max(...this.q[to])); }                     // the step size is 1
  move(n) {
    this.t += 1;
    if (this.kappa && !this.book.has(4 * this.cell)) for (let a = 0; a < 4; a++) { this.write(4 * this.cell + a, [0, this.cell, false]); this.last.set(4 * this.cell + a, 0); }
    const best = top(this.q[this.cell])[1], a = Math.random() < 0.1 ? Math.floor(4 * Math.random()) : best[Math.floor(best.length * Math.random())];
    const [to, r, over] = this.hall.look(this.cell, a), key = 4 * this.cell + a;
    this.learn(this.cell, a, r, to, over); this.write(key, [r, to, over]); this.last.set(key, this.t);
    for (let k = 0; k < n; k++) {
      const p = this.pairs[Math.floor(Math.random() * this.pairs.length)], [r, to, over] = this.book.get(p);
      this.learn(p >> 2, p % 4, r + this.kappa * Math.sqrt(this.t - this.last.get(p)), to, over);
    }
    this.goals += over; this.cell = over ? this.hall.start : to;
    if (this.t % 100 === 0) this.curve.push(this.goals);
  }
}

export function changingWorld(page) {
  const shapes = {right: "Gap on the right", left: "Gap on the left", both: "Both gaps"};
  let hall, learners, shape, log;
  const said = el("p", {"aria-live": "polite"}), history = el("p"), stage = el("div", {class: "cb-panels"}), chart = svg("svg", {viewBox: "0 0 440 200", role: "img", "aria-label": "Goals reached so far by both learners against real moves; the numbers are in the text"});
  const kappa = slider("Bonus κ in thousandths", 0, 10, 0.5, 1, () => reset());
  const worlds = Object.entries(shapes).map(([k, text]) => button(text, () => { shape = k; hall.build(page[k]); log.push([learners[0].t, k]); render(); }));
  const reset = () => { shape = "left"; hall = new Hall(page.left); learners = [new Learner(hall, 0), new Learner(hall, kappa.value / 1000)]; log = []; render(); };
  const run = n => { for (let k = 0; k < n; k++) for (const l of learners) l.move(20); render(); };
  function render() {
    worlds.forEach((b, i) => b.setAttribute("aria-pressed", Object.keys(shapes)[i] === shape));
    stage.replaceChildren(...learners.map((l, i) => el("div", {}, el("p", {}, i ? `With a bonus, ${count(l.goals, "goal")}` : `Without a bonus, ${count(l.goals, "goal")}`),
      hall.draw(`Best known direction in every field, ${i ? "with" : "without"} a bonus`, {robot: l.cell, arrows: c => { const [m, a] = top(l.q[c]); return m > 0 && a.length === 1 ? [ARROW[ACTIONS[a[0]]]] : null; }}))));
    const t = learners[0].t, high = Math.max(10, ...learners.map(l => l.goals)), X = v => 40 + 390 * v / Math.max(1000, t), Y = v => 175 - 150 * v / high;
    chart.replaceChildren(svg("path", {d: "M40 20 V175 H430", fill: "none", stroke: "currentColor", "stroke-opacity": .5}), label(34, 30, high, {"text-anchor": "end", "font-size": 13}), label(430, 194, `${Math.max(1000, t)} real moves`, {"text-anchor": "end", "font-size": 13}), label(46, 18, "goals", {"font-size": 13}),
      ...log.map(([at]) => svg("line", {x1: X(at), x2: X(at), y1: 20, y2: 175, stroke: "currentColor", "stroke-dasharray": "4 4"})),
      ...learners.map((l, i) => svg("polyline", {fill: "none", stroke: [ORANGE, BLUE][i], "stroke-width": 2.5, points: l.curve.map((g, k) => `${X(100 * k)},${Y(g)}`).join(" ")})),
      label(120, 18, "without a bonus", {"font-size": 13, style: `fill: ${ORANGE}`}), label(250, 18, "with a bonus", {"font-size": 13, style: `fill: ${BLUE}`}));
    said.textContent = t === 0 ? "Both learners know nothing. Let them learn the way round the left end of the wall first." : `${t} real moves. Goals: ${learners[0].goals} without a bonus, ${learners[1].goals} with one.`;
    history.textContent = log.length ? "Changes: " + log.map(([at, k]) => `${shapes[k].toLowerCase()} from move ${at}`).join(", ") + "." : "The gap is on the left. A dashed line will mark each change of the wall.";
    node.learners = learners;                                    // read by the browser test
  }
  const node = frame("A world that changes", el("div", {class: "cb-controls"}, kappa.node), said, stage, chart, history,
    el("div", {class: "cb-controls"}, button("100 moves", () => run(100)), button("1000 moves", () => run(1000)), button("Start again", reset)), el("div", {class: "cb-controls"}, ...worlds));
  reset();
  return node;
}
