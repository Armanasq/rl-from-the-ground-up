// The interactive parts of chapter 69. data/flats.json is written by validate.py.
import {drawMap, el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", TURN = [0, 180, 270, 90];
const arrow = ([x, y], move, size) => svg("path", {d: "M0 0 V-26 M-7 -18 L0 -26 L7 -18", fill: "none", stroke: BLUE, "stroke-width": size, "stroke-linecap": "round", transform: `translate(${x + 6} ${y + 8}) rotate(${TURN[move]})`});
const pick = (name, options) => el("select", {"aria-label": name}, ...options.map(([v, t]) => el("option", {value: v}, t)));

// A flat with the chance of every move as the width of an arrow. chances has 4 numbers for each lettered room.
function draw(flat, chances, words) {
  const map = drawMap(flat, words);
  map.top.append(...[..."ABCDEFGH"].flatMap((room, i) => [0, 1, 2, 3].filter(m => chances[4 * i + m] >= 0.05).map(m => arrow(map.centre[room], m, 1 + 6 * chances[4 * i + m]))));
  return map.root;
}

// ------------------------------------------------------------------ 1. does it know this flat?
export function oldOrNew(page) {
  let k = 0, right = 0, open = true;
  const from = pick("Network", Object.keys(page.game).map(n => [n, `trained on ${n} flats`])), said = el("p", {class: "big", "aria-live": "polite"}), score = el("p"), hint = el("p", {"aria-live": "polite"}), holder = el("div");
  const guess = known => {
    const now = page.game[from.value][k];
    open = false; right += known === now.known;
    render(`${known === now.known ? "Right" : "Wrong"}. ${now.known ? "The network was trained in this flat" : "This flat is new to it"}. It earns ${num(now.total)} on average, and ${num(now.best)} is possible.`);
  };
  const known = button("It knows this flat", () => guess(true)), fresh = button("This flat is new to it", () => guess(false));
  const next = button("Next flat", () => { k += 1; open = true; render(); });
  const tell = button("Show me how to tell", () => { hint.textContent = "Follow the arrows from every room. In a flat that it knows, almost all ways end at the charger. In a new one, look for arrows that push against a wall, that send two rooms back and forth, or that lead to the stairs."; });
  function render(message) {
    const all = page.game[from.value], now = all[k], done = k + (open ? 0 : 1);
    holder.replaceChildren(draw(now, now.chances, "A flat with the moves of the network as arrows; what they earn is given in the text after your guess"));
    said.textContent = message ?? `Flat ${k + 1} of ${all.length}. Was the network trained in this flat?`;
    score.textContent = done ? `${right} of ${count(done, "guess").replace("guesss", "guesses")} right.` : "";
    known.disabled = fresh.disabled = !open; next.disabled = open || k === all.length - 1; tell.disabled = done < 3;
  }
  from.addEventListener("change", () => { k = right = 0; open = true; hint.textContent = ""; render(); });
  const node = frame("Game: old flat or new flat?", el("div", {class: "cb-controls"}, el("label", {}, "Network: ", from)), said, holder, el("div", {class: "cb-controls"}, known, fresh, next, tell), score, hint);
  render();
  return node;
}

// ------------------------------------------------------------------ 2. the same new flat for networks that have seen more and more
export function moreFlats(page) {
  let k = 0, timer = null;
  const from = pick("Flat", page.growth.map((g, i) => [i, `new flat ${i + 1}`])), said = el("p", {class: "big", "aria-live": "off"}), more = el("p"), holder = el("div");
  function render() {
    const flat = page.growth[from.value], now = flat.rows[k];
    holder.replaceChildren(draw(flat, now.chances, "The flat with the moves of the network as arrows; the average total is given in the text"));
    said.textContent = `Trained on ${count(now.n, "other flat")}: average total ${num(now.total)} here.`;
    more.textContent = `The best plan earns ${num(flat.best)} in this flat.`;
    next.disabled = k === flat.rows.length - 1;
  }
  const last = () => page.growth[0].rows.length - 1;
  const pause = () => { clearInterval(timer); timer = null; play.textContent = "Play"; };
  const next = button("More flats", () => { pause(); k = Math.min(last(), k + 1); render(); });
  const play = button("Play", () => {
    if (timer) return pause();
    if (k >= last()) k = 0;
    play.textContent = "Pause"; render();
    timer = setInterval(() => { if (!node.isConnected || k >= last()) return pause(); k += 1; render(); }, 1100);
  });
  from.addEventListener("change", () => { pause(); k = 0; render(); });
  const node = frame("One new flat, eight networks", el("div", {class: "cb-controls"}, el("label", {}, "Flat: ", from)), said, holder, el("div", {class: "cb-controls"}, next, play, button("Back to one", () => { pause(); k = 0; render(); })), more);
  render();
  return node;
}

// ------------------------------------------------------------------ 3. which simulators?
export function floors(page) {
  const {best, plans, choice} = page.slip, percent = i => num(5 * i, 0);
  let seen = false;
  const said = el("p", {"aria-live": "polite"}), result = el("p", {class: "big", "aria-live": "polite"}), holder = el("div");
  const low = slider("Smallest slip in training, in %", 0, 60, 5, 0, () => { if (low.value > high.value) high.set({value: low.value}); seen = false; render(); });
  const high = slider("Largest slip in training, in %", 0, 60, 5, 0, () => { if (high.value < low.value) low.set({value: high.value}); seen = false; render(); });
  const real = slider("Slip of the real floor, in %", 0, 60, 5, 35, () => render());
  const root = svg("svg", {viewBox: "0 0 440 262", role: "img", "aria-label": "The average total from room B against the slip, for the trained plan and for the best plan of every slip; the numbers for the chosen floor are given in the text"});
  const X = i => 44 + 31 * i, Y = v => 120 - 19 * v, points = (v, from = 0, to = 12) => v.map((y, i) => [i, y]).filter(([i]) => i >= from && i <= to).map(([i, y]) => `${X(i)},${Y(y).toFixed(1)}`).join(" ");
  function render() {
    const a = low.value / 5, b = high.value / 5, r = real.value / 5, plan = plans[choice[`${a} ${b}`]], inside = plan.v.slice(a, b + 1), promised = inside.reduce((s, x) => s + x, 0) / inside.length;
    holder.replaceChildren(draw(page.slip, plan.m.flatMap(m => [0, 1, 2, 3].map(k => +(k === m))), "The usual flat with the moves of the trained plan as arrows"));
    said.textContent = `Trained with a slip of ${a === b ? `${percent(a)} %` : `${percent(a)} to ${percent(b)} %`}. In the simulators this plan has an average total of ${num(promised)}.`;
    root.replaceChildren(line(44, Y(0), 424, Y(0)), ...[0, 2, 4, 6, 8, 10, 12].map(i => label(X(i), 240, percent(i), {"text-anchor": "middle", "font-size": 13})), label(424, 258, "slip in %", {"text-anchor": "end", "font-size": 13}), ...[-4, -2, 0, 2, 4].map(v => label(36, Y(v) + 4, num(v), {"text-anchor": "end", "font-size": 13})),
      svg("rect", {x: X(a) - 5, y: 8, width: X(b) - X(a) + 10, height: 218, fill: ORANGE, "fill-opacity": 0.18}),
      ...seen ? [svg("polyline", {points: points(best), fill: "none", stroke: "currentColor", "stroke-width": 1.5, "stroke-dasharray": "5 4"}), svg("polyline", {points: points(plan.v), fill: "none", stroke: BLUE, "stroke-width": 2.5}), svg("circle", {cx: X(r), cy: Y(plan.v[r]), r: 6, fill: BLUE})] : [svg("polyline", {points: points(plan.v, a, b), fill: "none", stroke: BLUE, "stroke-width": 2.5}), ...a === b ? [svg("circle", {cx: X(a), cy: Y(plan.v[a]), r: 5, fill: BLUE})] : []]);
    result.textContent = seen ? `On a real floor with a slip of ${percent(r)} % it earns ${num(plan.v[r])}. The best plan for this floor earns ${num(best[r])}.` : "Choose the simulators, then try the real floor.";
  }
  const node = frame("Which simulators prepare for the real floor?", el("div", {class: "cb-controls"}, low.node, high.node), said, el("div", {class: "cb-panels"}, holder, root), el("div", {class: "cb-controls"}, real.node, button("Try the real floor", () => { seen = true; render(); })), result);
  render();
  return node;
}
