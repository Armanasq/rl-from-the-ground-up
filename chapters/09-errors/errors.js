// The interactive parts of chapter 09. The rules are the ones of scratch.py; tests/test_browser.py compares both on one walk.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";

// ------------------------------------------------------------------ 1. what is A worth?
export function eightRuns() {
  const RUNS = ["A pays 0, then B pays 0", ...Array(6).fill("B pays 1"), "B pays 0"];
  let locked = false;
  const said = el("p", {"aria-live": "polite"}), worlds = el("p", {"aria-live": "polite"});
  const b = slider("B is worth", 0, 1, 0.05, 0.5), a = slider("A is worth", 0, 1, 0.05, 0.5);
  const lock = button("These are my numbers", () => { locked = true; render(); });
  const more = [["Continue in the first world", true], ["Continue in the second world", false]].map(([text, forgets]) => button(text, () => {
    let sum = 0; for (let k = 0; k < 1000; k++) sum += forgets ? Math.random() < 0.75 : 0;
    const mean = sum / 1000;
    worlds.textContent = (forgets ? "In the first world B does not know where the run came from. " : "In the second world B remembers, and never pays after A. ")
      + `1000 more runs from A bring ${num(mean)} on average. Your number for A was ${num(a.value)}, and it is ${num(Math.abs(a.value - mean))} off.`;
  }));
  const again = button("Start again", () => { locked = false; worlds.textContent = ""; a.set({value: 0.5}); b.set({value: 0.5}); render(); });
  function render() {
    for (const s of [a, b]) s.node.querySelector("input").disabled = locked;
    lock.disabled = locked; more.forEach(m => m.disabled = !locked);
    said.textContent = !locked ? "Set both numbers. They should predict the total that a new run brings from there on."
      : `B paid in 6 of its 8 runs, so most people say 0.75 for B. You said ${num(b.value)}. For A there are two good answers, 0 and 0.75. You said ${num(a.value)}. Who is right depends on a thing that the runs don't show. Try both worlds.`;
  }
  render();
  return frame("Game: what is A worth?", el("ol", {}, ...RUNS.map(r => el("li", {}, r))), el("div", {class: "cb-controls"}, b.node, a.node, lock), said, el("div", {class: "cb-controls"}, ...more, again), worlds);
}

// ------------------------------------------------------------------ 2. two learners on the same walk
export function twoLearners(random = Math.random) {
  let td, mc, room, path, walks, note;
  const said = el("p", {"aria-live": "polite"}), score = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 250", role: "img", "aria-label": "Estimates of both learners for the five rooms and the exact values; the changes are given in the text"});
  const alpha = slider("Step size α", 0.05, 0.5, 0.05, 0.1);
  const error = v => Math.sqrt([1, 2, 3, 4, 5].reduce((sum, i) => sum + (v[i] - i / 6) ** 2, 0) / 5);
  function step() {
    if (path.length === 0) path = [room = 3];
    const next = room + (random() < 0.5 ? -1 : 1), over = next === 0 || next === 6, old = td[room];
    td[room] += alpha.value * ((over ? +(next === 6) : td[next]) - old);
    note = `From ${room} to ${next === 0 ? "the left exit" : next === 6 ? "the right exit" : next}. TD changes V(${room}) by ${num(alpha.value)} × (${over ? +(next === 6) : num(td[next], 3)} − ${num(old, 3)}) = ${num(td[room] - old, 3)}.`;
    path.push(next); room = next;
    if (!over) { note += " Monte Carlo waits."; return false; }
    for (const r of path.slice(0, -1)) mc[r] += alpha.value * (+(next === 6) - mc[r]);
    note += ` The walk is over, and Monte Carlo moves all ${count(path.length - 1, "visited place")} towards ${+(next === 6)}.`;
    walks += 1; path = []; room = 3;
    return true;
  }
  const reset = () => { td = [0, .5, .5, .5, .5, .5, 0]; mc = [...td]; room = 3; path = []; walks = 0; note = "Both learners start with 0.5 everywhere."; render(); };
  const many = n => { for (let k = 0; k < n; k++) while (!step()); render(); };
  function render() {
    const X = i => 60 + (i - 1) * 80, Y = v => 200 - 180 * v;
    chart.replaceChildren(...[0, .5, 1].flatMap(v => [line(40, Y(v), 420, Y(v), {"stroke-opacity": .25}), label(32, Y(v) + 5, v, {"text-anchor": "end"})]), ...[1, 2, 3, 4, 5].map(i => label(X(i), 222, i, {"text-anchor": "middle", "font-weight": i === room ? 700 : 400})),
      label(420, 244, "room", {"text-anchor": "end", "font-size": 14}),
      ...[[td, BLUE], [mc, ORANGE]].map(([v, stroke]) => svg("polyline", {fill: "none", stroke, "stroke-width": 2.5, points: [1, 2, 3, 4, 5].map(i => `${X(i)},${Y(v[i])}`).join(" ")})),
      svg("polyline", {fill: "none", stroke: "currentColor", "stroke-dasharray": "5 4", points: [1, 2, 3, 4, 5].map(i => `${X(i)},${Y(i / 6)}`).join(" ")}),
      svg("circle", {cx: X(room), cy: 200, r: 7, fill: "currentColor"}), label(48, 16, "TD", {fill: BLUE, style: `fill: ${BLUE}`}), label(80, 16, "Monte Carlo", {style: `fill: ${ORANGE}`}), label(178, 16, "exact, dashed"));
    said.textContent = note;
    score.textContent = `${count(walks, "walk")} finished. Typical error: TD ${num(error(td), 3)}, Monte Carlo ${num(error(mc), 3)}.`;
    node.values = {td, mc};                                       // read by the browser test
  }
  const node = frame("Two learners on the same walks", el("div", {class: "cb-controls"}, alpha.node), chart, said, score,
    el("div", {class: "cb-controls"}, button("One step", () => { step(); render(); }), button("Finish the walk", () => many(1)), button("50 walks", () => many(50)), button("Start again", reset)));
  reset();
  return node;
}
