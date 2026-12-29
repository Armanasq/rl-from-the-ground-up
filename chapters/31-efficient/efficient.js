// The interactive parts of chapter 31. The first one reads data/budget.json, written by validate.py. The second one computes everything here.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const controls = (...nodes) => el("div", {class: "cb-controls"}, ...nodes);

// ------------------------------------------------------------------ 1. twenty seconds for moves and updates
export function budgetGame(page) {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 190", role: "img", "aria-label": "Reward of the learned robot for every number of updates that was tried. The numbers are in the text"});
  const cost = el("select", {"aria-label": "A move takes"}, ...[[1, "1 ms"], [10, "10 ms"], [100, "100 ms"]].map(([v, t]) => el("option", {value: v}, t)));
  cost.value = 10;
  let tried = {};
  const moves = G => Math.floor(page.time / (+cost.value + G));
  const reward = G => page.reward[G][Math.floor(moves(G) / page.every) - 1];                       // measured every 20 moves
  const learn = G => { tried[G] = reward(G); render(G); };
  const choices = page.updates.map(G => button(String(G), () => learn(G)));
  function render(last) {
    const all = Object.entries(tried), best = page.updates.reduce((a, G) => reward(G) > reward(a) ? G : a);
    said.textContent = last ? `${count(moves(last), "move")} with ${count(last, "update")} each. The learned robot brings ${num(tried[last])} per run.` : `The learning may take ${page.time / 1000} seconds. An update takes 1 ms, a move ${cost.value} ms. How many updates after every move?`;
    more.textContent = all.length === page.updates.length ? `The best choice here is ${best}, with ${num(reward(best))}. The best robot possible brings ${num(page.best)}.` : all.length ? "Try another number, or show all." : "Choose a number.";
    const X = i => 60 + 62 * i, Y = v => 80 - 11 * Math.max(-8, v);
    chart.replaceChildren(line(30, Y(0), 420, Y(0)), line(30, Y(page.best), 420, Y(page.best), {"stroke-dasharray": "5 4", style: `stroke: ${ORANGE}`}), label(30, Y(page.best) - 8, "best possible", {"font-size": 14, style: `fill:${ORANGE}`}),
      ...page.updates.flatMap((G, i) => [label(X(i), 185, String(G), {"text-anchor": "middle", "font-size": 14}), ...(G in tried ? [svg("rect", {x: X(i) - 18, y: Math.min(Y(0), Y(tried[G])), width: 36, height: Math.abs(Y(tried[G]) - Y(0)), fill: BLUE}), label(X(i), tried[G] < 0 ? Y(0) - 6 : Y(tried[G]) - 6, num(tried[G], 1), {"text-anchor": "middle", "font-size": 13})] : [])]));
  }
  const reset = () => { tried = {}; render(); };
  cost.addEventListener("change", reset);
  const node = frame("Game: twenty seconds for moves and updates", said, more, chart, controls(el("label", {}, "A move takes ", cost)), controls("Updates after every move ", ...choices), controls(button("Show all", () => { for (const G of page.updates) tried[G] = reward(G); render(); }), button("Start again", reset)));
  render();
  return node;
}

// ------------------------------------------------------------------ 2. how many critics to ask
const bell = x => Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI);
const grid = Array.from({length: 1201}, (_, i) => -6 + i / 100);
const below = (() => { let s = 0; return grid.map((x, i) => i ? s += (bell(x) + bell(grid[i - 1])) / 200 : 0); })();     // the share of a bell curve below x
export function promise(asked, actions) {
  // the lowest of `asked` errors is above x with probability (1 - F)^asked, and the best action takes the largest of `actions` such numbers
  const F = below.map(p => (1 - (1 - p) ** asked) ** actions), density = F.map((p, i) => i ? (p - F[i - 1]) * 100 : 0);
  return {density, mean: density.reduce((a, d, i) => a + d * (grid[i] - 0.005) / 100, 0)};
}
export function askedLab() {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 170", role: "img", "aria-label": "How the promises for the chosen action are spread around the truth. The numbers are in the text"});
  const all = slider("Critics", 1, 10, 1, 2, render), asked = slider("Asked", 1, 10, 1, 2, render), actions = slider("Actions", 1, 30, 1, 5, render);
  function render() {
    if (asked.value > all.value) asked.set({value: all.value});
    const {density, mean} = promise(asked.value, actions.value), X = x => 220 + 48 * x;
    said.textContent = `The promise is ${num(Math.abs(mean))} too ${mean >= 0 ? "high" : "low"} on average.`;
    more.textContent = `The truth is 0 for each of the ${count(actions.value, "action")}. Every critic is wrong by about 1. The average of ${count(all.value, "critic")} is wrong by about ${num(1 / Math.sqrt(all.value))}.`;
    chart.replaceChildren(line(20, 140, 420, 140), line(220, 15, 220, 140, {"stroke-opacity": 0.5}), label(226, 24, "truth", {"font-size": 14}),
      svg("polyline", {fill: "none", stroke: BLUE, "stroke-width": 2.5, points: grid.map((x, i) => [x, density[i]]).filter(([x]) => Math.abs(x) <= 4).map(([x, d]) => `${X(x).toFixed(1)},${(140 - 95 * d).toFixed(1)}`).join(" ")}),
      line(X(mean), 30, X(mean), 140, {style: `stroke: ${ORANGE}; stroke-width: 3`}), ...[-4, -2, 0, 2, 4].map(x => label(X(x), 160, num(x), {"text-anchor": "middle", "font-size": 13})));
  }
  const node = frame("How many critics to ask", said, more, chart, controls(all.node, asked.node), controls(actions.node, button("Start again", () => { all.set({value: 2}); asked.set({value: 2}); actions.set({value: 5}); render(); })));
  render();
  return node;
}
