// The interactive parts of chapter 12. data/grid.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";

// ------------------------------------------------------------------ 1. ten walks, two dials
export function tuning(page) {
  const NS = [1, 2, 4, 8, 16, 32, 64], all = NS.flatMap(n => page.grid[`n ${n}`].map((e, i) => ({n, a: page.alphas[i], e}))).filter(x => x.e !== null), best = all.reduce((x, y) => y.e < x.e ? y : x);
  let tests = [], open = false;
  const said = el("p", {class: "big", "aria-live": "polite"}), list = el("tbody"), answer = el("p", {"aria-live": "polite"});
  const n = el("select", {"aria-label": "Steps n"}, ...NS.map(x => el("option", {value: x}, x))), a = slider("Step size α", 0.05, 1, 0.05, 0.5);
  const test = button("Test with 200 learners", () => {
    const e = page.grid[`n ${n.value}`][page.alphas.findIndex(x => Math.abs(x - a.value) < 1e-9)];
    tests.push({n: +n.value, a: a.value, e}); render();
  });
  const show = button("Show me the best pair", () => { open = true; render(); }), again = button("Start again", () => { tests = []; open = false; render(); });
  function render() {
    const good = tests.filter(t => t.e !== null), top = good.length ? good.reduce((x, y) => y.e < x.e ? y : x) : null, left = 6 - tests.length;
    test.disabled = left === 0 || open; show.disabled = open || !tests.length;
    said.textContent = !tests.length ? "You have 6 tests. Find the pair with the smallest error." : top ? `Your best error is ${num(top.e, 3)}, with n = ${top.n} and α = ${num(top.a)}. ${left ? `${count(left, "test")} left.` : "No test left."}` : `Far too large. ${count(left, "test")} left.`;
    list.replaceChildren(...tests.map(t => el("tr", {}, el("td", {}, t.n), el("td", {}, num(t.a)), el("td", {}, t.e === null ? "above 10" : num(t.e, 3)))));
    answer.textContent = open || (left === 0 && top) ? `The best of all 140 pairs is n = ${best.n} with α = ${num(best.a)}, with an error of ${num(best.e, 3)}.` + (top ? ` Yours is ${num(100 * (top.e / best.e - 1), 0)} % above it.` : "") : "";
  }
  render();
  return frame("Game: ten walks, two dials", said, el("div", {class: "cb-controls"}, el("label", {}, "Steps n ", n), a.node, test), el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["n", "α", "typical error"].map(t => el("th", {}, t)))), list), el("div", {class: "cb-controls"}, show, again), answer);
}

// ------------------------------------------------------------------ 2. the traces of a walk
export function traceViewer(random = Math.random) {
  const N = 9;
  let v, z, room, over, note;
  const said = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 230", role: "img", "aria-label": "Nine rooms with the trace above and the value below; the last step is given in the text"});
  const lam = slider("λ", 0, 1, 0.05, 0.8), alpha = slider("α", 0.1, 1, 0.1, 0.5);
  function step() {
    if (over) return;
    const next = room + (random() < 0.5 ? -1 : 1), out = next === 0 || next === N + 1, pay = next === N + 1 ? 1 : 0;
    z[room] += 1;
    const error = pay + (out ? 0 : v[next]) - v[room];
    let moved = 0;
    for (let i = 1; i <= N; i++) { const d = alpha.value * error * z[i]; if (Math.abs(d) > 0.0005) moved += 1; v[i] += d; }
    note = `${room} → ${next === 0 ? "left exit" : next === N + 1 ? "right exit, which pays 1" : next}. TD error ${num(error)}. ` + (moved ? `It changed ${count(moved, "value")}.` : "Nothing to learn from this step.");
    node.last = {z: [...z], error};                               // read by the browser test
    if (out) { over = true; note += " The walk is over. The next one starts with empty traces."; } else { for (let i = 1; i <= N; i++) z[i] *= lam.value; room = next; }
    render();
  }
  const fresh = () => { z = Array(N + 2).fill(0); room = 5; over = false; note = "A new walk starts in the middle. All traces are 0."; render(); };
  const reset = () => { v = Array(N + 2).fill(0); fresh(); };
  function render() {
    const X = i => 22 + (i - 1) * 44;
    chart.replaceChildren(label(4, 14, "trace", {style: `fill: ${ORANGE}`}), label(4, 218, "value", {style: `fill: ${BLUE}`}), line(4, 110, 436, 110), ...[...Array(N)].flatMap((_, k) => { const i = k + 1, t = Math.min(z[i], 2.2) * 38, h = Math.max(-1, Math.min(1.3, v[i])) * 62;
      return [svg("rect", {x: X(i) + 4, y: 96 - t, width: 32, height: t, fill: ORANGE}), svg("rect", {x: X(i) + 4, y: h > 0 ? 132 : 132 + h, width: 32, height: Math.abs(h), fill: BLUE}), label(X(i) + 20, 127, i, {"text-anchor": "middle", "font-weight": i === room && !over ? 700 : 400}),
        z[i] > 0.005 ? label(X(i) + 20, 90 - t, num(z[i]), {"text-anchor": "middle", "font-size": 12}) : svg("g"), v[i] > 0.005 ? label(X(i) + 20, 146 + h, num(v[i]), {"text-anchor": "middle", "font-size": 12}) : svg("g")]; }),
      ...(over ? [] : [svg("circle", {cx: X(room) + 20, cy: 104, r: 6, class: "robot"})]));
    said.textContent = note;
    one.disabled = rest.disabled = over;
  }
  const one = button("One step", step), rest = button("Finish the walk", () => { while (!over) step(); });
  const node = frame("The traces of a walk", el("div", {class: "cb-controls"}, lam.node, alpha.node), chart, said, el("div", {class: "cb-controls"}, one, rest, button("Next walk", fresh), button("Forget everything", reset)));
  reset();
  return node;
}
