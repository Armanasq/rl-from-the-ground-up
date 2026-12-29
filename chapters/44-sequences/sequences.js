// The interactive parts of chapter 44. data/sequences.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", MOVES = ["up", "straight on", "down"];
const X = c => 104 + 74 * c, Y = l => 38 + 72 * l;                    // the middle of a tile; column -1 is the start
const to = (lane, move) => Math.min(2, Math.max(0, lane + move - 1));

// the street with its points. known(column, lane) says whether a number is shown
function drawStreet(street, known, words) {
  const root = svg("svg", {viewBox: "0 0 662 222", role: "img", "aria-label": words, style: "max-width: 44rem"});
  const under = svg("g"), over = svg("g");
  root.append(under);
  street.forEach((row, l) => [...row].forEach((tile, c) => {
    root.append(svg("rect", {x: X(c) - 33, y: Y(l) - 32, width: 66, height: 64, rx: 6, fill: "none", stroke: "currentColor", "stroke-opacity": 0.35}));
    root.append(svg("text", {x: X(c) + 27, y: Y(l) - 13, "text-anchor": "end", "font-size": 21, opacity: known(c, l) ? 1 : 0.35}, known(c, l) ? tile : "·"));
  }));
  root.append(svg("text", {x: X(-1), y: Y(1) + 34, "text-anchor": "middle", "font-size": 15}, "start"), over);
  return {root, under, over};
}
const path = (lanes, more) => svg("polyline", {points: [[X(-1), Y(1)], ...lanes.map((l, c) => [X(c), Y(l)])].map(p => p.join(",")).join(" "), fill: "none", "stroke-linejoin": "round", "stroke-linecap": "round", ...more});

// ------------------------------------------------------------------ 1. diaries of other people
export function bestShown(street, known) {
  let ways = new Map([[1, 0]]);                                        // lane -> the most points on tiles that are shown
  for (let c = 0; c < street[0].length; c++) {
    const next = new Map();
    for (const [lane, sum] of ways) for (const m of [0, 1, 2]) { const l = to(lane, m); if (known(c, l)) next.set(l, Math.max(next.get(l) ?? -1, sum + +street[l][c])); }
    ways = next;
  }
  return Math.max(...ways.values());
}

export function diaries(page) {
  const {street, diaries: sets} = page, T = street[0].length;
  let which = 0, lanes = [], shown = -1, best = 0, games = 0;
  const points = way => way.reduce((sum, l, c) => sum + +street[l][c], 0);
  const known = (c, l) => sets[which].some(way => way[c] === l) || lanes[c] === l;
  const said = el("p", {class: "big", "aria-live": "polite"}), stage = el("div"), more = el("p"), list = el("div", {class: "cb-controls", role: "group", "aria-label": "Diaries"});
  const go = MOVES.map((name, m) => button(["↗ up", "→ straight on", "↘ down"][m], () => { lanes.push(to(lanes.at(-1) ?? 1, m)); if (lanes.length === T) { games++; best = Math.max(best, points(lanes)); } render(); }));
  const again = button("Walk again", () => { lanes = []; render(); });
  const other = button("Other diaries", () => { which = (which + 1) % sets.length; lanes = []; shown = -1; best = games = 0; render(); });
  function render() {
    const map = drawStreet(street, known, "The street. Tiles that somebody has visited show their points; the text below gives your position"), over = lanes.length === T, all = sets[which];
    all.forEach((way, i) => map.under.append(path(way, {stroke: i === shown ? ORANGE : "currentColor", "stroke-width": i === shown ? 7 : 2, "stroke-opacity": i === shown ? 0.8 : 0.22})));
    map.over.append(path(lanes, {stroke: BLUE, "stroke-width": 5, "stroke-opacity": 0.6}), svg("circle", {cx: X(lanes.length - 1), cy: Y(lanes.at(-1) ?? 1), r: 12, class: "robot"}));
    stage.replaceChildren(map.root);
    list.replaceChildren(...all.map((way, i) => { const b = button(`${points(way)} points`, () => { shown = shown === i ? -1 : i; render(); }); b.setAttribute("aria-pressed", i === shown); return b; }));
    const top = Math.max(...all.map(points)), reach = bestShown(street, (c, l) => all.some(way => way[c] === l));
    said.textContent = over ? `You got ${count(points(lanes), "point")}. The best diary has ${top}.` : lanes.length ? `${count(points(lanes), "point")} after ${count(lanes.length, "step")}, now in the ${["top", "middle", "bottom"][lanes.at(-1)]} lane.` : "Where do you go?";
    more.textContent = over ? `On tiles that the diaries show one can get ${reach}. ${best >= reach ? "You have found such a way." : `Your best so far is ${best}.`}` : `${all.length} people have written down their way through the street. Press a diary to see its way.`;
    go.forEach((b, m) => { b.disabled = over || (lanes.at(-1) ?? 1) + m - 1 !== to(lanes.at(-1) ?? 1, m); });
    again.disabled = !lanes.length;
  }
  render();
  return frame("Game: diaries of a street", said, stage, el("div", {class: "cb-controls"}, ...go, again, other), more, list);
}

// ------------------------------------------------------------------ 2. ask for a total
export function askFor(page) {
  const LOGS = {good: "good and bad drivers", halves: "nobody is good all the way", gambles: "gambles"}, T = page.street[0].length;
  let name = "good", plan = false;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p"), stage = el("div"), chart = el("div");
  const wish = slider("Points asked for", 2, 32, 2, 8, render);
  const buttons = Object.entries(LOGS).map(([k, text]) => button(`Log: ${text}`, () => { name = k; plan = false; render(); }));
  const show = button("What planning gets from this log", () => { plan = true; render(); });
  function render() {
    const street = name === "gambles" ? page.gamble : page.street, flow = page.flows[`${name} ${wish.value}`], curve = page.curves[`${name}, 8`], got = curve[wish.value][0];
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", Object.keys(LOGS)[i] === name));
    const map = drawStreet(street, () => true, "The street. The width of a line shows how many robots go there");
    flow.forEach((lanes, c) => lanes.forEach((moves, l) => moves.forEach((share, m) => { if (share >= 0.005) map.under.append(line(X(c - 1), Y(l), X(c), Y(to(l, m)), {stroke: BLUE, "stroke-width": 1 + 26 * share, "stroke-opacity": 0.55, "stroke-linecap": "round"})); })));
    stage.replaceChildren(map.root);
    said.textContent = `Asked for ${wish.value}. The robots get ${num(got, 1)} points on average.`;
    more.textContent = plan ? `Planning on the same log gets ${num(page.planned[name], 1)}. The best run of a log has ${num(page.tops[name], 1)} points on average.` : name === "gambles" ? "A tile with ? pays 8 points one time in eight, and otherwise nothing." : "Every tile pays the number that is written on it.";
    const x = v => 46 + 12 * v, y = v => 190 - 8 * v, drawn = svg("svg", {viewBox: "0 0 440 226", role: "img", "aria-label": "Points received against points asked for; the text gives the chosen pair"});
    drawn.append(line(x(0), y(0), x(32), y(0)), line(x(0), y(0), x(0), y(21)), line(x(0), y(0), x(20), y(20), {"stroke-dasharray": "4 5", "stroke-opacity": 0.6}), label(x(20) + 6, y(20) + 4, "as asked", {"font-size": 13}),
      ...[0, 10, 20, 30].map(v => label(x(v), y(0) + 17, String(v), {"text-anchor": "middle", "font-size": 13})), ...[10, 20].map(v => label(x(0) - 7, y(v) + 4, String(v), {"text-anchor": "end", "font-size": 13})), label(x(16), y(0) + 33, "asked for", {"text-anchor": "middle", "font-size": 13}), label(x(0) + 6, y(21) + 8, "received", {"font-size": 13}),
      svg("polyline", {points: Object.entries(curve).map(([w, v]) => `${x(+w)},${y(v[0])}`).join(" "), fill: "none", stroke: BLUE, "stroke-width": 2.5}), svg("circle", {cx: x(wish.value), cy: y(got), r: 6, fill: ORANGE}));
    if (plan) drawn.append(line(x(0), y(page.planned[name]), x(32), y(page.planned[name]), {stroke: ORANGE, "stroke-width": 2}), label(x(32), y(page.planned[name]) - 6, "planning", {"text-anchor": "end", "font-size": 13}));
    chart.replaceChildren(drawn);
    show.disabled = plan;
  }
  render();
  return frame("Ask for a total", el("div", {class: "cb-controls"}, ...buttons), el("div", {class: "cb-controls"}, wish.node), said, stage, more, chart, el("div", {class: "cb-controls"}, show));
}
