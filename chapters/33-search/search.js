// The interactive parts of chapter 33. The rules and the search are the ones of scratch.py; tests/test_browser_33.py compares numbers done by hand.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";

// ------------------------------------------------------------------ the games
class Rows {
  constructor(rows = 3, cols = 3, long = 3, drop = false) {
    Object.assign(this, {rows, cols, drop, start: ".".repeat(rows * cols), lines: [], results: new Map(), known: new Map()});
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) for (const [dr, dc] of [[0, 1], [1, 0], [1, 1], [1, -1]])
      if (r + (long - 1) * dr < rows && c + (long - 1) * dc >= 0 && c + (long - 1) * dc < cols) this.lines.push([...Array(long).keys()].map(k => (r + k * dr) * cols + c + k * dc));
  }
  score(s) {
    let v = this.results.get(s);
    if (v === undefined) { v = this.lines.some(l => s[l[0]] !== "." && l.every(k => s[k] === s[l[0]])) ? -1 : s.includes(".") ? null : 0; this.results.set(s, v); }
    return v;
  }
  moves(s) { return this.score(s) !== null ? [] : [...s].map((m, k) => k).filter(k => s[k] === "." && (!this.drop || k + this.cols >= s.length || s[k + this.cols] !== ".")); }
  turn(s) { return [...s].filter(m => m === "X").length === [...s].filter(m => m === "O").length ? "X" : "O"; }
  play(s, k) { return s.slice(0, k) + this.turn(s) + s.slice(k + 1); }
  solve(s) {
    let v = this.known.get(s);
    if (v === undefined) { v = this.score(s) ?? Math.max(...this.moves(s).map(m => -this.solve(this.play(s, m)))); this.known.set(s, v); }
    return v;
  }
  good(s) { const v = this.solve(s); return this.moves(s).filter(m => -this.solve(this.play(s, m)) === v); }
}
const pick = list => list[Math.floor(Math.random() * list.length)];

// ------------------------------------------------------------------ the search
const node = (game, s) => ({s, untried: game.moves(s), children: new Map(), n: 0, total: 0});
const bonus = (parent, child, c) => c * Math.sqrt(Math.log(parent.n) / child.n);
const score = (parent, child, c) => child.total / child.n + bonus(parent, child, c);
const best = (map, f) => { let top = -Infinity, out; for (const [k, v] of map) if (f(v) > top) { top = f(v); out = k; } return out; };
const TELL = {
  right: (path, v) => { for (const x of [...path].reverse()) { v = -v; x.n++; x.total += v; } },
  view: (path, v) => { if (path.length % 2 === 0) v = -v; for (const x of path) { x.n++; x.total += v; } },
  late: (path, v) => { for (const x of [...path].reverse()) { x.n++; x.total += v; v = -v; } },
  never: (path, v) => { for (const x of path) { x.n++; x.total += v; } }};
function walk(root, c) { const path = [root]; while (!path.at(-1).untried.length && path.at(-1).children.size) { const p = path.at(-1); path.push(p.children.get(best(p.children, x => score(p, x, c)))); } return path; }
function add(game, path, k = Math.floor(Math.random() * path.at(-1).untried.length)) {
  const leaf = path.at(-1); if (!leaf.untried.length) return null;
  const [m] = leaf.untried.splice(k, 1), fresh = node(game, game.play(leaf.s, m)); leaf.children.set(m, fresh); path.push(fresh); return m;
}
function rollout(game, s) { const moves = []; let sign = 1, v = game.score(s); while (v === null) { const m = pick(game.moves(s)); moves.push(m); s = game.play(s, m); sign = -sign; v = game.score(s); } return [sign * v, moves, s]; }
function search(game, s, simulations, c = 1.4, tell = TELL.right) {
  const root = node(game, s);
  for (let k = 0; k < simulations; k++) { const path = walk(root, c); add(game, path); tell(path, game.score(path.at(-1).s) ?? rollout(game, path.at(-1).s)[0]); }
  return root;
}
const decide = root => best(root.children, x => x.n);

const places = game => game.drop ? k => `column ${k % 4 + 1}` : k => ["top left", "top middle", "top right", "middle left", "the centre", "middle right", "bottom left", "bottom middle", "bottom right"][k];

// ------------------------------------------------------------------ 1. play against the tree
export function playTree() {
  const games = {"Tic-tac-toe": new Rows(), "Four in a row on 4 × 4": new Rows(4, 4, 4, true)}, SIZES = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000];
  let game = games["Tic-tac-toe"], mine = "X", state, log, thought, tally = [0, 0, 0];
  const said = el("p", {class: "big", "aria-live": "polite"}), idea = el("p"), verdict = el("p", {"aria-live": "polite"}), stage = el("div"), sums = el("p");
  const size = el("select", {"aria-label": "Simulations for each move of the tree"}, ...SIZES.map(n => el("option", {value: n}, n))); size.value = 30;
  const kinds = Object.keys(games).map(name => button(name, () => { game = games[name]; tally = [0, 0, 0]; reset(); }));
  const sides = [["You begin", "X"], ["The tree begins", "O"]].map(([text, who]) => button(text, () => { mine = who; reset(); }));
  const reset = () => { state = game.start; log = []; thought = null; if (mine === "O") reply(); render(); };
  function reply() {
    const root = search(game, state, +size.value), m = decide(root);
    thought = {root, m, n: +size.value}; log.push([state, m, "tree"]); state = game.play(state, m);
  }
  function put(k) {
    log.push([state, k, "you"]); state = game.play(state, k); thought = null;
    if (game.score(state) === null) reply();
    if (game.score(state) !== null) tally[game.score(state) === 0 ? 1 : log.at(-1)[2] === "you" ? 0 : 2]++;
    render();
  }
  function judge() {
    const word = v => v > 0 ? "won" : v < 0 ? "lost" : "a draw", name = places(game);
    const slips = log.filter(([s, m]) => !game.good(s).includes(m)).map(([s, m, who]) => {
      const nth = log.filter(x => x[2] === who).findIndex(x => x[0] === s) + 1, right = game.good(s);
      return `${who === "you" ? "Your" : "The tree's"} move ${nth}, ${name(m)}, was a mistake. Before it the position was ${word(game.solve(s))} for ${who === "you" ? "you" : "the tree"}, after it ${word(-game.solve(game.play(s, m)))}. Right was ${right.map(name).join(" or ")}.`; });
    return "The exact answer from the end of the game backwards. " + (slips.length ? slips.join(" ") : "Nobody made a mistake.");
  }
  function render() {
    const over = game.score(state), open = game.moves(state), last = log.at(-1)?.[1], from = thought?.root.children;
    const cells = [...state].map((m, k) => {
      const free = open.includes(k), seen = from?.get(k);
      const b = el("button", {"aria-label": m === "." ? `Put your mark: ${game.drop ? places(game)(k) + ", row " + (Math.floor(k / 4) + 1) : places(game)(k)}` : `${m} at ${places(game)(k)}`, style: `width: 100%; aspect-ratio: 1; padding: 0; margin: 0; min-width: 0; line-height: 1.15; opacity: 1; ${k === last ? `outline: 3px solid ${ORANGE}; outline-offset: -3px;` : ""}`, onclick: () => put(k)},
        el("span", {style: `display: block; font-size: 1.5rem; font-weight: 600; color: ${m === mine ? BLUE : m === "." ? "inherit" : ORANGE}`}, m === "." ? " " : m),
        el("span", {style: "display: block; font-size: .72rem"}, seen ? `${seen.n}` : " "), el("span", {style: "display: block; font-size: .72rem"}, seen ? num(seen.total / seen.n, 2) : " "));
      b.disabled = !free; return b;
    });
    stage.replaceChildren(el("div", {style: `display: grid; grid-template-columns: repeat(${game.cols}, minmax(0, 1fr)); gap: 4px; max-width: ${game.cols * 5.2}rem`}, ...cells));
    kinds.forEach(b => b.setAttribute("aria-pressed", games[b.textContent] === game)); sides.forEach((b, i) => b.setAttribute("aria-pressed", "XO"[i] === mine));
    said.textContent = over === null ? `Your turn. You are ${mine}.` : over === 0 ? "A draw." : log.at(-1)[2] === "you" ? "You have won." : "The tree has won.";
    idea.textContent = thought ? `The tree has played ${count(thought.n, "game")} in its head and visited its move ${count(thought.root.children.get(thought.m).n, "time")}. The small numbers show the board as it was before this move: how often each cell was visited, and the average result for the tree, between −1 and 1.` : over === null ? "The tree has not moved yet." : "";
    verdict.textContent = over === null ? "" : judge();
    sums.textContent = `You have won ${tally[0]}, drawn ${tally[1]} and lost ${tally[2]}.`;
  }
  const part = frame("Game: against the tree", el("div", {class: "cb-controls"}, ...kinds), el("div", {class: "cb-controls"}, el("label", {}, "Simulations per move ", size), ...sides),
    el("div", {class: "cb-panels"}, stage, el("div", {}, said, idea, verdict, sums)), el("div", {class: "cb-controls", style: "margin-top: 1rem"}, button("New game", reset)));
  reset();
  return part;
}

// ------------------------------------------------------------------ 2. one simulation at a time
export function stepTree() {
  const game = new Rows(), start = "XOXO.X...", name = places(game), SCRIPT = [[0, -1], [0, 1], [0, 1], [0, 0], [2, null], [0, 0]];      // the first six simulations of the text
  let root, path, stage, value, done, script;
  const said = el("p", {"aria-live": "polite"}), sums = el("p"), forget = el("input", {type: "checkbox"});
  forget.addEventListener("change", () => reset());
  const picture = svg("svg", {viewBox: "0 0 720 300", style: "max-width: 45rem; min-width: 34rem", role: "img", "aria-label": "The tree down to the answers of X; the numbers of the first level are repeated in the table"}), table = el("tbody");
  const STEPS = [
    () => { path = walk(root, 1.4); return path.length === 1 ? "1. Walk down. O still has moves that were never tried, so the walk ends at the top." : `1. Walk down to the child with the highest score, as long as every move has been tried. ${way()}.`; },
    () => { const m = add(game, path, script ? script[0] : undefined); return m === null ? "2. Add a position. The game is over here, so nothing is added." : `2. Add a position. ${game.turn(path.at(-2).s)} plays ${name(m)}, which was not tried here before.`; },
    () => { const leaf = path.at(-1), who = game.turn(leaf.s), fixed = game.score(leaf.s); let end = "";
      if (fixed !== null) value = fixed; else if (script) value = script[1]; else { const [v, moves] = rollout(game, leaf.s); value = v; end = ` with ${moves.map(name).join(", ")}`; }
      const other = who === "X" ? "O" : "X", result = value === 0 ? "a draw" : `${value > 0 ? who : other} wins`;
      return fixed !== null ? `3. The game is over, ${result}. No random moves are needed.` : `3. Play to the end by chance${end}: ${result}. For ${who}, who is to move in the new position, that is ${num(value)}.`; },
    () => { (forget.checked ? TELL.view : TELL.right)(path, value); done += 1; const text = path.slice(1).map((x, k) => `${k % 2 ? "X" : "O"} for ${name(moveTo(path[k], x))} gets ${num(forget.checked ? (path.length % 2 === 0 ? -value : value) : ((path.length - 1 - k - 1) % 2 ? value : -value))}`);
      return `4. Tell everybody on the way. ${text.join(". ")}.${forget.checked ? " With the error, X is told O's result." : ""}`; }];
  const moveTo = (p, x) => [...p.children].find(([, y]) => y === x)[0], way = () => path.slice(1).map((x, k) => `${k % 2 ? "X" : "O"} ${name(moveTo(path[k], x))}`).join(", then ");
  const step = () => { if (stage === 0) script = done < SCRIPT.length ? SCRIPT[done] : null; const text = STEPS[stage](); stage = (stage + 1) % 4; if (stage === 0) script = null; return text; };
  const whole = n => { let text; for (let k = 0; k < n; k++) do text = step(); while (stage); return text; };
  const reset = () => { root = node(game, start); path = [root]; stage = 0; done = 0; script = null; render("O is to move and has to stop the right column. Press the first button four times for one simulation."); };
  function board(x, y, s, last, k = 11) {
    const g = svg("g");
    for (let i = 0; i < 9; i++) { const cx = x + k * (i % 3), cy = y + k * Math.floor(i / 3);
      g.append(svg("rect", {x: cx, y: cy, width: k, height: k, class: "cell", "stroke-opacity": .4}));
      if (s[i] !== ".") g.append(label(cx + k / 2, cy + k * .82, s[i], {"text-anchor": "middle", "font-size": k * .95, style: `fill: ${i === last ? ORANGE : "currentColor"}`})); }
    return g;
  }
  function render(text) {
    const parts = [board(342, 8, root.s, -1, 14), label(392, 26, "O to move", {"font-size": 13}), label(392, 44, `${root.n} visits`, {"font-size": 13})], on = x => path.includes(x);
    const lead = root.n && !root.untried.length ? best(root.children, x => score(root, x, 1.4)) : null;
    game.moves(start).forEach((m, i) => {
      const x = root.children.get(m), cx = 90 + 180 * i;
      parts.push(line(363, 52, cx, 92, {"stroke-width": x && on(x) ? 4 : 1, stroke: x && on(x) ? BLUE : "currentColor", "stroke-opacity": x ? 1 : .25}));
      if (!x) { parts.push(label(cx, 112, `${name(m)}: not tried`, {"text-anchor": "middle", "font-size": 12, opacity: .7})); return; }
      parts.push(board(cx - 60, 94, x.s, m, 14), label(cx - 10, 106, `O gets ${x.n ? num(x.total / x.n) : "?"}`, {"font-size": 13, style: `fill: ${BLUE}; font-weight: 600`}), label(cx - 10, 124, count(x.n, "visit"), {"font-size": 13}));
      game.moves(x.s).forEach((r, j) => {
        const y = x.children.get(r), rx = cx - 58 + 58 * j;
        if (!y) return;
        parts.push(line(cx - 39, 138, rx, 188, {"stroke-width": on(y) ? 4 : 1, stroke: on(y) ? BLUE : "currentColor"}), board(rx - 16.5, 190, y.s, r), label(rx, 242, `X ${y.n ? num(y.total / y.n, 1) : "?"}`, {"text-anchor": "middle", "font-size": 12, style: `fill: ${ORANGE}`}), label(rx, 258, `${y.n}`, {"text-anchor": "middle", "font-size": 12}));
      });
    });
    parts.push(label(6, 292, "Lower row: what X gets for each answer, and the visits. Deeper positions are not drawn.", {"font-size": 12.5}));
    picture.replaceChildren(...parts);
    table.replaceChildren(...game.moves(start).map(m => { const x = root.children.get(m), ready = x && x.n && !root.untried.length;
      return el("tr", {}, ...[name(m), x?.n ?? 0, x?.n ? num(x.total / x.n) : "", ready ? num(bonus(root, x, 1.4)) : "", ready ? num(score(root, x, 1.4)) + (m === lead ? ", next" : "") : ""].map(v => el("td", {}, `${v}`))); }));
    said.textContent = text;
    sums.textContent = `${count(done, "simulation")}.` + (done >= 4 ? ` Most visits: ${name(decide(root))}.` : "") + (done >= 100 ? decide(root) === 8 ? " That is the right move." : " That loses, X completes the right column." : "");
  }
  const part = frame("One simulation at a time", el("div", {class: "cb-controls"}, button("Next step", () => render(step())), button("One simulation", () => render(whole(1))), button("100 simulations", () => render(whole(100))), button("Start again", reset), el("label", {}, forget, " tell everybody O's result")),
    said, el("div", {style: "overflow-x: auto", tabindex: 0, role: "group", "aria-label": "The drawn tree"}, picture), el("table", {}, el("thead", {}, el("tr", {}, ...["move of O", "visits", "average", "bonus", "score"].map(t => el("th", {}, t)))), table), sums);
  reset();
  return part;
}

// ------------------------------------------------------------------ 3. does a match find the error?
export function matches() {
  const game = new Rows(), kinds = {right: "the right sign", view: "everybody is told the result of the top", late: "sign changed one step late", never: "sign never changed"}, names = {chance: "a random player", perfect: "a perfect player"};
  const tell = el("select", {"aria-label": "How results are told"}, ...Object.entries(kinds).map(([v, t]) => el("option", {value: v}, t))), body = el("tbody"), said = el("p", {"aria-live": "polite"}, "Choose an error, let the program play, and guess before you press. Every move has 300 simulations.");
  function run(rival) {
    const out = [0, 0, 0];
    for (let k = 0; k < 50; k++) {
      let s = game.start, turn = k % 2;
      while (game.score(s) === null) { s = game.play(s, turn ? pick(rival === "chance" ? game.moves(s) : game.good(s)) : decide(search(game, s, 300, 1.4, TELL[tell.value]))); turn = 1 - turn; }
      out[1 - game.score(s) * (turn ? -1 : 1)] += 1;
    }
    body.prepend(el("tr", {}, ...[kinds[tell.value], names[rival], ...out].map(t => el("td", {}, `${t}`))));
    said.textContent = `Against ${names[rival]} the program with "${kinds[tell.value]}" has won ${out[0]}, drawn ${out[1]} and lost ${out[2]} of 50 games.`;
  }
  return frame("Does a match find the error?", el("div", {class: "cb-controls"}, el("label", {}, "Telling ", tell), button("50 games against chance", () => run("chance")), button("50 games against perfect play", () => run("perfect")), button("Clear", () => { body.replaceChildren(); said.textContent = "Choose an error and let the program play."; })),
    said, el("table", {}, el("thead", {}, el("tr", {}, ...["telling", "against", "won", "drawn", "lost"].map(t => el("th", {}, t)))), body));
}
