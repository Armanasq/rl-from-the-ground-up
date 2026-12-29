// The interactive parts of chapter 39. data/bridge.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", TILES = [-2, -1, 0, 1, 2], SIGN = {"-1": "←", 0: "↑", 1: "→"}, WORD = {"-1": "left", 0: "straight on", 1: "right"};
const where = t => t === 0 ? "in the middle" : `${count(Math.abs(t), "tile")} to the ${t < 0 ? "left" : "right"} of the middle`;

// ------------------------------------------------------------------ 1. teach the copy to cross the bridge
export function bridgeGame(page, random = Math.random) {
  const GOAL = 0.95, SLIP = 0.1, STEPS = 50;
  let pairs, tile, trail, asking, tried, best = null;
  const said = el("p", {class: "big", "aria-live": "polite"}), knows = el("p"), result = el("p", {"aria-live": "polite"}), record = el("p"), answer = el("div");
  const chart = svg("svg", {viewBox: "0 0 440 268", role: "img", "aria-label": "The bridge from above with the last steps of the robot, and what the copy knows on each tile; both are given in the text"});
  const copy = () => {                                            // the most frequent move per tile, the first one shown if there is a tie
    const votes = {};
    for (const [t, m] of pairs) { votes[t] = votes[t] || new Map(); votes[t].set(m, (votes[t].get(m) || 0) + 1); }
    return Object.fromEntries(Object.entries(votes).map(([t, v]) => [t, [...v].reduce((a, b) => b[1] > a[1] ? b : a)[0]]));
  };
  const chances = (c, t) => [-1, 0, 1].map(m => t in c ? (m === c[t] ? 1 - SLIP : SLIP / 2) : 1 / 3);
  const draw = p => { let u = random(); for (let i = 0; i < 3; i++) if ((u -= p[i]) < 0) return i - 1; return 1; };
  function dry(c) {
    let p = TILES.map(t => +(t === 0));
    for (let k = 0; k < STEPS; k++) {
      const next = [0, 0, 0, 0, 0];
      TILES.forEach((t, i) => chances(c, t).forEach((q, j) => { if (i + j - 1 in next) next[i + j - 1] += p[i] * q; }));
      p = next;
    }
    return p.reduce((a, b) => a + b);
  }
  function press(move) {
    const step = asking ? draw(chances(copy(), tile)) : move, from = tile;
    pairs.push([tile, move]); tile += step; tried = null;
    trail.push(tile);
    const fell = Math.abs(tile) > 2;
    if (fell) { tile = 0; trail.push(0); }
    render((asking ? `The copy was ${where(from)} and went ${WORD[step]}. It has noted that you say ${WORD[move]} there.` : `You went ${WORD[move]}. The copy has noted it.`) + (fell ? " Splash. Back to the middle." : ""));
  }
  function test() {
    const c = copy(); let t = 0, k = 0;
    trail = [0];
    while (k < STEPS && Math.abs(t) <= 2) { t += draw(chances(c, t)); trail.push(t); k++; }
    tried = dry(c); tile = 0;
    if (tried >= GOAL && (best === null || pairs.length < best)) best = pairs.length;
    render(Math.abs(t) > 2 ? `In this walk the copy fell into the water at step ${k}.` : `In this walk the copy stayed dry for all ${STEPS} steps.`);
    trail = [0];
  }
  const moves = [-1, 0, 1].map(m => el("button", {class: "big", "aria-label": WORD[m], onclick: () => press(m)}, SIGN[m]));
  const modes = [["You walk", false], ["The copy walks, you answer", true]].map(([text, on]) => button(text, () => { asking = on; tile = 0; trail = [0]; render(on ? "Now your buttons no longer move the robot. Say what you would do where the copy stands." : "You walk, the copy watches."); }));
  const go = button("Let the copy walk 50 steps", test), show = button("Show typical numbers", () => { show.disabled = true; reveal(); });
  function reveal() {
    const row = (...cells) => el("tr", {}, ...cells.map(t => el("td", {}, t))), percent = v => `${num(100 * v, 0)} %`;
    answer.replaceChildren(el("table", {class: "table"}, el("thead", {}, el("tr", {}, el("th", {}, "right moves known for"), el("th", {}, "dry for 50 steps"))), el("tbody", {},
      row("no tile", percent(page.chance.none)), row("the middle", percent(page.chance.middle)), row("the middle and both neighbours", percent(page.chance.three)), row("all five tiles", percent(page.chance.all)))),
      el("p", {}, `Whoever walks straight on 12 times and then gives 12 right answers reaches ${percent(page.answers[12])} on average, with 24 answers ${percent(page.answers[24])}.`));
  }
  const start = () => { pairs = []; asking = false; tile = 0; trail = [0]; tried = null; render("You are in the middle of the bridge. Walk, the copy watches."); };
  function render(message) {
    const c = copy(), X = t => 220 + 56 * t, last = trail.slice(-9), Y = i => 176 - 19 * (last.length - 1 - i);
    chart.replaceChildren(...[-3, 3].map(t => svg("rect", {x: X(t) - 28, y: 4, width: 56, height: 190, fill: BLUE, "fill-opacity": .25})), ...[-3, 3].map(t => label(X(t), 16, "water", {"text-anchor": "middle", "font-size": 12})),
      ...TILES.map(t => svg("rect", {x: X(t) - 28, y: 4, width: 56, height: 190, class: "cell"})),
      svg("polyline", {fill: "none", stroke: ORANGE, "stroke-width": 2.5, points: last.map((t, i) => `${X(t)},${Y(i)}`).join(" ")}),
      svg("circle", {cx: X(last.at(-1)), cy: Y(last.length - 1), r: 11, class: "robot"}),
      ...TILES.map(t => label(X(t), 226, t in c ? SIGN[c[t]] : "?", {"text-anchor": "middle", "font-size": 24, class: "knows"})), label(220, 256, "what the copy has learned", {"text-anchor": "middle"}));
    said.textContent = message;
    knows.textContent = `${count(pairs.length, "move")} shown. The copy knows a move for ${count(Object.keys(c).length, "tile")} of 5.`;
    result.textContent = tried === null ? "" : `This copy stays dry for ${STEPS} steps in ${num(100 * tried, 1)} % of its walks.` + (tried >= GOAL ? " That is enough." : ` The goal is ${100 * GOAL} %.`);
    record.textContent = best ? `Your record: ${count(best, "move")}.` : "";
    modes.forEach((b, i) => b.setAttribute("aria-pressed", asking === (i === 1)));
    go.disabled = !pairs.length;
  }
  start();
  return frame("Game: teach a copy to cross a bridge", el("div", {class: "cb-controls"}, ...modes), said, chart, el("div", {class: "cb-controls"}, ...moves), knows, el("div", {class: "cb-controls"}, go, button("Start again", start), show), result, record, answer);
}

// ------------------------------------------------------------------ 2. how mistakes add up
export function addUp() {
  const steps = slider("Steps", 10, 500, 10, 100, () => render()), mistake = slider("Mistakes per 100 steps", 0.5, 10, 0.5, 1, () => render()), back = slider("Chance to find back in a step", 0, 1, 0.05, 0, () => render());
  const said = el("p", {"aria-live": "polite"}), chart = svg("svg", {viewBox: "0 0 440 220", role: "img", "aria-label": "Expected number of lost steps against the number of steps; the last value is given in the text"});
  const run = n => { let lost = 0, sum = 0; const path = [0]; for (let k = 0; k < n; k++) { lost = lost * (1 - back.value) + (1 - lost) * mistake.value / 100; sum += lost; path.push(sum); } return path; };
  function render() {
    const T = steps.value, path = run(T), twice = run(2 * T).at(-1), alone = T * mistake.value / 100, top = Math.max(path.at(-1), alone), X = k => 46 + 380 * k / T, Y = v => 186 - 160 * v / top;
    chart.replaceChildren(line(46, 186, 430, 186), line(46, 20, 46, 186), label(42, 30, num(top, 1), {"text-anchor": "end", "font-size": 12}), label(42, 190, "0", {"text-anchor": "end", "font-size": 12}), label(430, 206, `${T} steps`, {"text-anchor": "end"}),
      label(60, 16, "steps lost", {style: `fill: ${ORANGE}`}), label(150, 16, "mistakes counted once", {style: `fill: ${BLUE}`}),
      line(X(0), Y(0), X(T), Y(alone), {stroke: BLUE, "stroke-width": 2, "stroke-dasharray": "6 4"}), svg("polyline", {fill: "none", stroke: ORANGE, "stroke-width": 2.5, points: path.filter((_, k) => k % Math.ceil(T / 100) === 0 || k === T).map((v, i, all) => `${X(Math.min(T, i === all.length - 1 ? T : i * Math.ceil(T / 100)))},${Y(v)}`).join(" ")}));
    said.textContent = `In ${T} steps the copy spends ${num(path.at(-1), 1)} steps lost. In ${2 * T} steps it would be ${num(twice, 1)}, which is ${num(twice / path.at(-1), 1)} times as many.`;
  }
  render();
  return frame("How mistakes add up", el("div", {class: "cb-controls"}, steps.node, mistake.node, back.node), chart, said);
}
