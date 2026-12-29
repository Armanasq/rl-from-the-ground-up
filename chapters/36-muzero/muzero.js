// The interactive parts of chapter 36. The networks come from data/nets.json, written by validate.py. The search is the one of scratch.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", C = 1.5;
const PLACE = ["top left", "top middle", "top right", "middle left", "the centre", "middle right", "bottom left", "bottom middle", "bottom right"];
const LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]], START = ".........";

// ------------------------------------------------------------------ the game, solved
const over = s => LINES.some(([a, b, c]) => s[a] !== "." && s[a] === s[b] && s[a] === s[c]) ? -1 : s.includes(".") ? null : 0;
const moves = s => over(s) !== null ? [] : [...s].map((_, k) => k).filter(k => s[k] === ".");
const turn = s => [...s].filter(m => m !== ".").length % 2 ? "O" : "X";
const put = (s, k) => s.slice(0, k) + turn(s) + s.slice(k + 1);
const solved = new Map();
function exact(s) { if (!solved.has(s)) solved.set(s, over(s) ?? Math.max(...moves(s).map(k => -exact(put(s, k))))); return solved.get(s); }
const good = s => moves(s).filter(k => -exact(put(s, k)) === exact(s));

// ------------------------------------------------------------------ the networks
function matrix([shape, scale, text]) {
  const bytes = Uint8Array.from(atob(text), c => c.charCodeAt(0)), view = new DataView(bytes.buffer), width = shape[1] ?? shape[0];
  const flat = Float64Array.from({length: bytes.length / 2}, (_, i) => view.getInt16(2 * i, true) * scale);
  return shape.length === 1 ? flat : [...Array(shape[0]).keys()].map(i => flat.subarray(i * width, (i + 1) * width));
}
const open = packed => Object.fromEntries(Object.entries(packed).map(([name, x]) => [name, matrix(x)]));
const linear = (net, name, x) => Array.from(net[`${name}.bias`], (b, i) => { const row = net[`${name}.weight`][i]; let sum = b; for (let j = 0; j < x.length; j++) sum += row[j] * x[j]; return sum; });
const relu = x => x.map(v => Math.max(v, 0));
const encode = s => { const mine = turn(s), x = Array(18).fill(0); [...s].forEach((m, k) => { if (m !== ".") x[k + (m === mine ? 0 : 9)] = 1; }); return x; };
const soft = (row, allowed) => { const top = Math.max(...allowed.map(k => row[k])), w = allowed.map(k => Math.exp(row[k] - top)), sum = w.reduce((a, b) => a + b, 0); return new Map(allowed.map((k, i) => [k, w[i] / sum])); };
const judge = (net, x, at = "") => { x = relu(linear(net, at + "body.2", relu(linear(net, at + "body.0", x)))); return [linear(net, at + "policy", x), Math.tanh(linear(net, at + "value", x)[0])]; };
const squash = x => { const low = Math.min(...x), high = Math.max(...x); return x.map(v => (v - low) / (high - low + 1e-5)); };
const look = (net, s) => squash(linear(net, "h.2", relu(linear(net, "h.0", encode(s)))));
const imagine = (net, x, k) => squash(linear(net, "g.2", relu(linear(net, "g.0", [...x, ...START].map((v, i) => i < x.length ? v : i - x.length === k ? 1 : 0)))));

const ALL = [...START].map((_, k) => k);
// Both models answer the same two questions: what is this position, and what is it after a move? Each answer is [state, priors, value].
const withRules = net => {
  const begin = s => { if (over(s) !== null) return [s, new Map(), over(s)]; const [row, v] = judge(net, encode(s)); return [s, soft(row, moves(s)), v]; };
  return {begin, step: (s, k) => begin(put(s, k))};
};

// ------------------------------------------------------------------ the search
const node = prior => ({prior, n: 0, total: 0, state: null, children: new Map()});
const grow = (x, [state, priors, value]) => { x.state = state; x.children = new Map([...priors].map(([k, p]) => [k, node(p)])); return value; };
const best = (map, f) => { let top = -Infinity, out; for (const [k, x] of map) { const v = f(x); if (v > top) { top = v; out = k; } } return out; };
function search(model, s, simulations) {
  const root = node(1); grow(root, model.begin(s)); root.n = 1;
  for (let i = 0; i < simulations; i++) {
    const path = [root]; let k;
    while (path.at(-1).children.size) { const p = path.at(-1); k = best(p.children, x => (x.n ? x.total / x.n : 0) + C * x.prior * Math.sqrt(p.n) / (1 + x.n)); path.push(p.children.get(k)); }
    let v = grow(path.at(-1), model.step(path.at(-2).state, k));
    for (const x of path.reverse()) { v = -v; x.n++; x.total += v; }
  }
  return root;
}
const decide = root => best(root.children, x => x.n);

const cells = (part, draw) => el("div", {style: "display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 4px; max-width: 16rem"}, ...ALL.map(k => {
  const {mark = " ", small = [], colour = "inherit", name, off, press, edge} = draw(k);
  const b = el("button", {"aria-label": name, style: `width: 100%; aspect-ratio: 1; padding: 0; margin: 0; min-width: 0; line-height: 1.15; opacity: 1; ${edge ? `outline: 3px solid ${ORANGE}; outline-offset: -3px;` : ""}`, onclick: press},
    el("span", {style: `display: block; font-size: 1.5rem; font-weight: 600; color: ${colour}`}, mark), ...small.map(t => el("span", {style: "display: block; font-size: .72rem"}, t)));
  b.disabled = off; return b;
}));
const percent = p => p > 0 && p < 0.005 ? "<1 %" : `${Math.round(100 * p)} %`;

// ------------------------------------------------------------------ 1. play against a hunch
export function playNet(page) {
  const nets = Object.fromEntries(Object.entries(page.az).map(([k, packed]) => [k, withRules(open(packed))])), stages = Object.keys(nets).map(Number).sort((a, b) => a - b);
  let mine = "X", state, log, thought, tally = [0, 0, 0];
  const stage = el("select", {"aria-label": "Games it has learned from"}, ...stages.map(k => el("option", {value: k}, k))), size = el("select", {"aria-label": "Simulations for each move"}, ...[1, 3, 10, 25, 100, 1000].map(n => el("option", {value: n}, n)));
  stage.value = 0; size.value = 1;
  const said = el("p", {class: "big", "aria-live": "polite"}), idea = el("p"), verdict = el("p", {"aria-live": "polite"}), sums = el("p"), board = el("div");
  const sides = [["You begin", "X"], ["The network begins", "O"]].map(([text, who]) => button(text, () => { mine = who; reset(); }));
  function reply() { const root = search(nets[stage.value], state, +size.value), k = decide(root); thought = {root, k, value: nets[stage.value].begin(state)[2], n: +size.value}; log.push([state, k, "it"]); state = put(state, k); }
  function press(k) { log.push([state, k, "you"]); state = put(state, k); thought = null; if (over(state) === null) reply(); if (over(state) !== null) tally[over(state) === 0 ? 1 : log.at(-1)[2] === "you" ? 0 : 2]++; render(); }
  const reset = () => { state = START; log = []; thought = null; if (mine === "O") reply(); render(); };
  function judged() {
    const word = v => v > 0 ? "won" : v < 0 ? "lost" : "a draw", slips = log.filter(([s, k]) => !good(s).includes(k)).map(([s, k, who]) => `${who === "you" ? "Your" : "Its"} move to ${PLACE[k].replace(/^(?!the )/, "the ")} was a mistake. The position was ${word(exact(s))} for ${who === "you" ? "you" : "it"} before and ${word(-exact(put(s, k)))} after.`);
    return "The exact answer. " + (slips.length ? slips.join(" ") : "Nobody made a mistake.");
  }
  function render() {
    const end = over(state), from = thought?.root.children;
    board.replaceChildren(cells(null, k => { const x = from?.get(k); return {mark: state[k] === "." ? " " : state[k], colour: state[k] === mine ? BLUE : ORANGE, edge: k === log.at(-1)?.[1], off: end !== null || state[k] !== ".", press: () => press(k),
      name: state[k] === "." ? `Put your mark: ${PLACE[k]}` : `${state[k]} at ${PLACE[k]}`, small: x ? [percent(x.prior), `${x.n}`] : [" ", " "]}; }));
    sides.forEach((b, i) => b.setAttribute("aria-pressed", "XO"[i] === mine));
    said.textContent = end === null ? `Your turn. You are ${mine}.` : end === 0 ? "A draw." : log.at(-1)[2] === "you" ? "You have won." : "The network has won.";
    idea.textContent = thought ? `The small numbers show the board before its move: how much it liked each cell at first sight, and how many of the ${count(thought.n, "simulation")} went there. It expected a result of ${num(thought.value)} for itself, between −1 and 1.` : end === null ? "The network has not moved yet." : "";
    verdict.textContent = end === null ? "" : judged();
    sums.textContent = `You have won ${tally[0]}, drawn ${tally[1]} and lost ${tally[2]}.`;
  }
  const changed = () => { tally = [0, 0, 0]; reset(); };
  stage.addEventListener("change", changed); size.addEventListener("change", changed);
  const part = frame("Game: against a network", el("div", {class: "cb-controls"}, el("label", {}, "Games it has learned from ", stage), el("label", {}, "Simulations per move ", size)), el("div", {class: "cb-controls"}, ...sides, button("New game", reset)),
    el("div", {class: "cb-panels"}, board, el("div", {}, said, idea, verdict, sums)));
  reset();
  return part;
}

// ------------------------------------------------------------------ 2. what a wrong hunch costs
export function wrongHunch() {
  const PRIORS = [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7], SIZES = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000], GOOD = 0.5, BAD = 0.3;
  const said = el("p", {"aria-live": "polite"}), picture = svg("svg", {viewBox: "0 0 460 150", role: "img", "aria-label": "Bars for the prior and for the share of the visits of two moves; the numbers are in the text"});
  const pick = (name, list, value, show) => { const s = el("select", {"aria-label": name}, ...list.map(v => el("option", {value: v}, show(v)))); s.value = value; s.addEventListener("change", render); return s; };
  const prior = pick("Prior of the better move", PRIORS, 0.05, v => `${num(100 * v, 1)} %`), size = pick("Simulations", SIZES, 10, v => v);
  function hand(p, n) {
    const x = [{q: BAD, p: 1 - p, n: 0}, {q: GOOD, p, n: 0}]; let first = null;
    for (let k = 1; k <= n; k++) { const s = x.map(m => (m.n ? m.q : 0) + C * m.p * Math.sqrt(k) / (1 + m.n)), i = s[1] > s[0] ? 1 : 0; x[i].n++; if (i && first === null) first = k; }
    return [x[1].n / n, first];
  }
  function render() {
    const p = +prior.value, n = +size.value, [share, first] = hand(p, n), rows = [["A pays 0.3", 1 - p, 1 - share, 20], ["B pays 0.5", p, share, 84]];
    picture.replaceChildren(...rows.flatMap(([name, a, b, y]) => [label(4, y + 27, name, {"font-size": 14}), svg("rect", {x: 90, y, width: 280 * a, height: 18, fill: "#8a8a8a"}), label(96 + 280 * a, y + 14, `prior ${num(100 * a, 1)} %`, {"font-size": 13}),
      svg("rect", {x: 90, y: y + 22, width: 280 * b, height: 18, fill: BLUE}), label(96 + 280 * b, y + 36, `visits ${num(100 * b, 1)} %`, {"font-size": 13})]));
    said.textContent = first === null ? `${count(n, "simulation")}, and B was never looked at. The search is sure of A and has no idea what it missed.` : `B was first looked at in simulation ${first}. After ${count(n, "simulation")} it has ${num(100 * share, 1)} % of the visits, ${share > 0.5 ? "and it is chosen" : "and A is still chosen"}.`;
  }
  render();
  return frame("What a wrong hunch costs", el("div", {class: "cb-controls"}, el("label", {}, "Prior of B ", prior), el("label", {}, "Simulations ", size)), picture, said);
}

// ------------------------------------------------------------------ 3. inside an imagined game
export function insideImagination(page) {
  const net = open(page.mz), read = matrix(page.read);
  let real, state, path, lost;
  const left = el("div"), right = el("div"), said = el("p", {"aria-live": "polite"}), table = el("tbody");
  const contents = x => ALL.map(c => { const y = [0, 1, 2].map(j => read.reduce((sum, row, i) => sum + row[3 * c + j] * (x[i] ?? 1), 0)); return y.indexOf(Math.max(...y)); });
  function press(k) {
    const free = real[k] === "." && over(real) === null;
    state = imagine(net, state, k); path.push(k);
    if (free && !lost) real = put(real, k); else lost = true;
    render(free && !lost ? "" : over(real) !== null ? "The game was over. " : "The cell was taken. ");
  }
  const reset = () => { real = START; state = look(net, real); path = []; lost = false; render(""); };
  function render(note) {
    const [row, value] = judge(net, state, "f."), p = soft(row, ALL), marks = contents(state), who = path.length % 2 ? "O" : "X", other = who === "X" ? "O" : "X", guess = marks.map(m => m === 0 ? who : m === 1 ? other : "."), end = over(real);
    left.replaceChildren(cells(null, k => ({mark: real[k] === "." ? " " : real[k], colour: real[k] === "X" ? BLUE : ORANGE, edge: k === path.at(-1), name: `Move to ${PLACE[k]}`, press: () => press(k), off: path.length >= 12})));
    right.replaceChildren(cells(null, k => ({mark: guess[k] === "." ? " " : guess[k], colour: guess[k] === "X" ? BLUE : ORANGE, small: [percent(p.get(k))], name: `Read from the numbers: ${guess[k] === "." ? "empty" : guess[k]} at ${PLACE[k]}`, off: true})));
    const wrong = guess.filter((m, k) => m !== real[k]).length, taken = ALL.filter(k => real[k] !== ".").reduce((sum, k) => sum + p.get(k), 0);
    const fresh = end === null ? judge(net, look(net, real), "f.")[1] : null;
    said.textContent = !path.length ? "The network has looked at the empty board. From now on it sees nothing. Press a cell on the left board to make a move." :
      lost ? `${note}The rules don't allow this move. Nobody has told the network. It imagines a next position all the same and expects ${num(value)} for the player to move.` :
        `${count(path.length, "move")} imagined. ${wrong ? `${count(wrong, "cell")} of the board can't be read correctly any more.` : "The board can still be read from its numbers."}${end === null ? "" : end ? ` The game is over, ${other} has won.` : " The game is over, a draw."}`;
    table.replaceChildren(...[["imagined", num(value)], ["after a look at the real board", lost ? "no such board" : fresh === null ? "no need, the game is over" : num(fresh)], ["exact", lost ? "no such board" : num(exact(real))], ["wish for taken cells", percent(taken)]].map(([a, b]) => el("tr", {}, el("td", {}, a), el("td", {}, b))));
  }
  const part = frame("Inside an imagined game", el("div", {class: "cb-panels"}, el("div", {}, el("p", {}, "The real board"), left), el("div", {}, el("p", {}, "Read from the 64 numbers"), right), el("div", {}, el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "for the player to move"), el("th", {}, "value"))), table))), said, el("div", {class: "cb-controls"}, button("Start again", reset)));
  reset();
  return part;
}
