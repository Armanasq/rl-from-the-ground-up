// The interactive parts of chapter 02. data/descent.json is written by scratch.py and checked by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
export const num = (v, digits = 2) => { const s = Number(v.toFixed(digits)); return (s < 0 ? "−" : "") + Math.abs(s); };
export const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
export const line = (x1, y1, x2, y2, more = {}) => svg("line", {x1, y1, x2, y2, stroke: "currentColor", ...more});
export const label = (x, y, text, more = {}) => svg("text", {x, y, "font-size": 15, ...more}, text);
export const button = (text, onclick) => el("button", {onclick}, text);
export function slider(name, min, max, step, value, oninput) {
  const input = el("input", {type: "range", min, max, step, value, "aria-label": name}), shown = el("output");
  const show = () => shown.textContent = ` ${input.value}`;
  input.addEventListener("input", () => { show(); oninput?.(+input.value); });
  show();
  const node = el("label", {}, `${name} `, input, shown);
  return {node, get value() { return +input.value; }, set(more) { for (const [k, v] of Object.entries(more)) input[k] = v; show(); }};
}

// ------------------------------------------------------------------ 1. the dial
export function dialGame(random = Math.random) {
  let best, curve, tests, open, withDirection = false, found = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), list = el("p"), history = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 230", role: "img", "aria-label": "Battery used against the setting of the dial, one dot per test; the readings are also listed in the text"});
  const dial = slider("Dial", 0, 100, 1, 20);
  const modes = [["Reading only", false], ["Reading and direction", true]].map(([text, on]) => button(text, () => { withDirection = on; start(); }));
  const test = button("Test this setting", () => {
    const x = dial.value, reading = curve(x);
    tests.push(x);
    if (Math.abs(x - best) <= 1) {
      open = true; found.push(`${tests.length} ${withDirection ? "with" : "without"} direction`);
      return render(`Found with ${count(tests.length, "test")}. The best setting is ${best}.`);
    }
    render(`At ${x} the job used ${num(reading, 1)}.` + (withDirection ? ` A little ${x < best ? "higher" : "lower"} would use less.` : ""));
  });
  const show = button("Show me the answer", () => { open = true; render(`The best setting is ${best}. It uses ${num(curve(best), 1)}.`); });

  function start() {
    best = 8 + Math.floor(random() * 85); tests = []; open = false;
    const lowest = 20 + 10 * random(), left = 0.006 + 0.014 * random(), right = 0.006 + 0.014 * random();
    curve = x => lowest + (x < best ? left : right) * (x - best) ** 2;
    node.best = best;                                            // read by the browser test
    render("Set the dial and test it.");
  }
  function render(message) {
    said.textContent = message;
    list.textContent = tests.length ? `${count(tests.length, "test")}: ` + tests.map(x => `${x} used ${num(curve(x), 1)}`).join(", ") : "No test yet.";
    history.textContent = found.length ? `Your finished rounds: ${found.join(", ")}. Halving the range with the direction never needs more than 6.` : "";
    modes.forEach((b, i) => b.setAttribute("aria-pressed", withDirection === (i === 1)));
    test.disabled = show.disabled = open;
    const top = Math.max(curve(0), curve(100)), X = x => 20 + 4 * x, Y = v => 190 - 170 * v / top;
    chart.replaceChildren(line(20, 190, 420, 190), ...[0, 25, 50, 75, 100].map(x => label(X(x), 210, x, {"text-anchor": "middle"})), label(20, 226, "dial", {"font-size": 14}));
    if (open) chart.append(svg("polyline", {class: "curve", fill: "none", stroke: ORANGE, "stroke-width": 2.5, points: [...Array(101).keys()].map(x => `${X(x)},${Y(curve(x))}`).join(" ")}),
      line(X(best), 190, X(best), Y(curve(best)), {"stroke-dasharray": "5 4"}));
    for (const x of tests) {
      if (withDirection) {
        const s = (curve(x + 0.5) - curve(x - 0.5)) * 170 / top / 4, w = 16 / Math.hypot(1, s);
        chart.append(line(X(x) - w, Y(curve(x)) + w * s, X(x) + w, Y(curve(x)) - w * s, {"stroke-width": 2}));
      }
      chart.append(svg("circle", {cx: X(x), cy: Y(curve(x)), r: 5, fill: BLUE}));
    }
  }
  const node = frame("Game: find the best setting of the dial", el("div", {class: "cb-controls"}, ...modes), said, chart,
    el("div", {class: "cb-controls"}, dial.node, test), list, el("div", {class: "cb-controls"}, show, button("New round", start)), history);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. the size of a step
export function stepSize(page) {
  const goal = page.expected.A;
  let path;
  const said = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 260", role: "img", "aria-label": "The loss against the prediction, and the places gradient descent has visited; the last place is given in the text"});
  const size = slider("Step size", 0.1, 2.2, 0.1, 0.3, () => start());
  const X = w => 220 + (w - goal) * 25, Y = w => 220 - 1.55 * (w - goal) ** 2 * 2;
  const go = n => { for (let k = 0; k < n; k++) path.push(path.at(-1) - size.value * (path.at(-1) - goal)); render(); };
  const start = () => { path = [0]; render(); };
  function render() {
    const w = path.at(-1), factor = 1 - size.value, inside = path.filter(v => Math.abs(v - goal) < 8);
    chart.replaceChildren(line(10, 220, 430, 220, {"stroke-opacity": .5}), ...[-4, 0, 4, 8, 12].map(v => label(X(v), 240, num(v), {"text-anchor": "middle"})), label(430, 256, "prediction w", {"text-anchor": "end", "font-size": 14}),
      svg("polyline", {fill: "none", stroke: "currentColor", "stroke-width": 1.5, points: [...Array(81)].map((_, i) => goal - 8 + i / 5).map(v => `${X(v)},${Y(v)}`).join(" ")}),
      svg("polyline", {class: "path", style: "stroke-width: 2", points: inside.map(v => `${X(v)},${Y(v)}`).join(" ")}),
      ...inside.map((v, i) => svg("circle", {cx: X(v), cy: Y(v), r: i === inside.length - 1 ? 6 : 3.5, fill: BLUE})));
    said.textContent = `${count(path.length - 1, "step")}, w = ${Math.abs(w) < 1e4 ? num(w, 3) : w.toExponential(1).replace("-", "−")}. Every step multiplies the distance to ${num(goal)} by 1 − ${num(size.value, 1)} = ${num(factor, 1)}.`
      + (Math.abs(w - goal) >= 8 ? " The prediction has left the picture." : "");
  }
  start();
  return frame("The size of a step", el("div", {class: "cb-controls"}, size.node), chart, said,
    el("div", {class: "cb-controls"}, button("One step", () => go(1)), button("Ten steps", () => go(10)), button("Start again", start)));
}

// ------------------------------------------------------------------ 3. two weights, seen from above
export function twoWeights(page) {
  const d = Object.values(page.distance), y = Object.keys(page.distance).map(k => page.expected[k]), mean = f => d.reduce((s, v, i) => s + f(v, y[i]), 0) / d.length;
  const kinds = [{name: "Feature: distance", centre: 0, max: 0.18, size: 0.1}, {name: "Feature: distance − 3", centre: 3, max: 1.1, size: 0.1}];
  let kind = kinds[0], path;
  const said = el("p", {"aria-live": "polite"});
  const above = svg("svg", {viewBox: "0 0 440 280", role: "img", "aria-label": "Contour lines of the loss over the two weights, and the path of gradient descent"});
  const fit = svg("svg", {viewBox: "0 0 440 280", role: "img", "aria-label": "Expected total against the distance, and the line of the present weights"});
  const size = slider("Step size", 0.01, kind.max, 0.01, kind.size, () => start());
  const choose = kinds.map(k => button(k.name, () => { kind = k; size.set({max: k.max, value: k.size}); start(); }));
  const gradient = ([a, b]) => { const c = kind.centre; return [mean((v, t) => a + b * (v - c) - t), mean((v, t) => (a + b * (v - c) - t) * (v - c))]; };
  const loss = ([a, b]) => mean((v, t) => (a + b * (v - kind.centre) - t) ** 2) / 2;
  const lowest = () => { const c = kind.centre, m = mean(v => v - c), s = mean(v => (v - c) ** 2), p = mean((v, t) => t), q = mean((v, t) => t * (v - c)), b = (q - m * p) / (s - m * m); return [p - m * b, b]; };
  const go = n => { for (let k = 0; k < n; k++) { const w = path.at(-1), g = gradient(w); path.push(w.map((v, i) => v - size.value * g[i])); } render(); };
  const start = () => { path = [[0, 0]]; render(); };
  const X = a => 60 + 24 * a, Y = b => 130 - 24 * b;                                  // equal scales, so right angles look right
  function render() {
    choose.forEach((b, i) => b.setAttribute("aria-pressed", kinds[i] === kind));
    const best = lowest(), [m, s] = [mean(v => v - kind.centre), mean(v => (v - kind.centre) ** 2)];
    const root = Math.sqrt((1 - s) ** 2 / 4 + m * m), big = (1 + s) / 2 + root, small = (1 + s) / 2 - root, angle = m ? Math.atan2(big - 1, m) * 180 / Math.PI : 90;
    above.replaceChildren(...[0.25, 1, 4, 12, 30].map(L => svg("ellipse", {rx: 24 * Math.sqrt(2 * L / big), ry: 24 * Math.sqrt(2 * L / small), fill: "none", stroke: "currentColor", "stroke-opacity": .4,
        transform: `translate(${X(best[0])} ${Y(best[1])}) rotate(${-angle})`})),
      line(X(-2.4), 262, X(15.6), 262, {"stroke-opacity": .5}), ...[0, 5, 10, 15].map(v => label(X(v), 279, v, {"text-anchor": "middle"})), label(400, 250, "w₀"),
      line(12, 8, 12, 262, {"stroke-opacity": .5}), ...[-4, 0, 4].map(v => label(16, Y(v) + 5, num(v))), label(18, 18, "w₁"),
      svg("path", {d: `M${X(best[0]) - 6} ${Y(best[1])} h12 m-6 -6 v12`, stroke: ORANGE, "stroke-width": 3}),
      svg("polyline", {class: "path", style: "stroke-width: 2; stroke-opacity: 1", points: path.filter(w => w.every(v => Math.abs(v) < 60)).map(([a, b]) => `${X(a)},${Y(b)}`).join(" ")}),
      svg("circle", {cx: X(path.at(-1)[0]), cy: Y(path.at(-1)[1]), r: 5, fill: BLUE}));
    const w = path.at(-1), U = v => 20 + 72 * v, V = t => 205 - 13 * t, at = v => Math.max(-1e4, Math.min(1e4, w[0] + w[1] * (v - kind.centre)));
    fit.replaceChildren(line(40, V(0), 430, V(0), {"stroke-opacity": .5}), ...[0, 5, 10].map(t => label(32, V(t) + 5, t, {"text-anchor": "end"})), ...d.map((v, i) => label(U(v), 240, `${Object.keys(page.distance)[i]}, ${v}`, {"text-anchor": "middle"})),
      label(430, 262, "room, distance to the charger", {"text-anchor": "end", "font-size": 14}), label(40, 16, "total", {"font-size": 14}),
      ...d.map((v, i) => svg("circle", {cx: U(v), cy: V(y[i]), r: 6, fill: ORANGE})), line(U(.6), V(at(.6)), U(5.4), V(at(5.4)), {stroke: BLUE, "stroke-width": 3}));
    const over = loss(w) - loss(best);
    said.textContent = `${count(path.length - 1, "step")}, w₀ = ${Math.abs(w[0]) < 1e4 ? num(w[0]) : w[0].toExponential(1)}, w₁ = ${Math.abs(w[1]) < 1e4 ? num(w[1]) : w[1].toExponential(1)}. The loss is ${over < 1e4 ? num(over, 4) : over.toExponential(1)} above its lowest value.`;
  }
  start();
  const node = frame("Two weights", el("div", {class: "cb-controls"}, ...choose, size.node), el("div", {class: "cb-panels"}, above, fit), said,
    el("div", {class: "cb-controls"}, button("One step", () => go(1)), button("20 steps", () => go(20)), button("Start again", start)));
  return node;
}
