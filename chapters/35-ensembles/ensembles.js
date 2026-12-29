// The interactive parts of chapter 35. All rules are those of scratch.py; nothing is loaded.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a";
const gaussian = random => () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());

// ------------------------------------------------------------------ 1. stopping before the stairs
export function slideGame(random = Math.random) {
  const FLOOR = 2, FALL = 100, gauss = gaussian(random);           // how much floors differ, and what a fall costs
  let drift, tests, slides, robots;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), history = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 170", role: "img", "aria-label": "Where the robot expects to stop, with the edge of the stairs; the numbers are in the text"});
  const kind = el("select", {"aria-label": "Floor", onchange: () => start()}, el("option", {value: "known"}, "a floor it knows"), el("option", {value: "new"}, "a new floor"));
  const margin = slider("Distance to the edge that you aim at", 0, 10, 0.1, 1, () => { robots = null; render(); });
  const unknown = () => kind.value === "new";
  const belief = (list = tests) => { if (!unknown()) return [0, 1]; const n = list.length, left = FLOOR ** 2 / (1 + n * FLOOR ** 2); return [left * list.reduce((a, b) => a + b, 0), Math.sqrt(1 + left)]; };   // best guess of the drift, spread of the next stop
  const stop = (list, floor) => margin.value - belief(list)[0] + floor + gauss();
  const cost = x => x < 0 ? FALL : x;
  const tested = button("Make a test slide far from the stairs", () => { tests.push(drift + gauss()); robots = null; render(); });
  const slide = button("Slide to the stairs", () => { const x = stop(tests, drift); slides.push(x); said.textContent = ""; render(x); if (unknown()) { drift = FLOOR * gauss(); tests = []; tested.disabled = false; more.textContent = `The next floor is another new one, which nobody has tried. The next stop scatters with ${num(belief()[1])}.`; } });
  const many = button("Let 1000 robots do the same", () => {
    let sum = 0, falls = 0;
    for (let i = 0; i < 1000; i++) { const floor = unknown() ? FLOOR * gauss() : 0, list = tests.map(() => floor + gauss()), x = stop(list, floor); sum += cost(x); falls += x < 0; }
    robots = [sum / 1000, falls]; render();
  });
  function start() { drift = unknown() ? FLOOR * gauss() : 0; tests = []; slides = []; robots = null; render(); }
  function render(x) {
    const [guess, spread] = belief(), X = d => 330 - 25 * d, bell = d => Math.exp(-(((d - margin.value) / spread) ** 2) / 2) / spread, path = [...Array(121)].map((_, i) => -4.4 + 0.15 * i);
    const curve = list => list.map(d => `${X(d).toFixed(1)},${(130 - 95 * bell(d)).toFixed(1)}`).join(" "), over = path.filter(d => d <= 0.001);
    chart.replaceChildren(svg("path", {d: `M10 130 H${X(0)} V145 H${X(0) + 25} V160 H440`, fill: "none", stroke: "currentColor", "stroke-width": 2}), svg("polygon", {fill: ORANGE, "fill-opacity": 0.45, points: `${X(over[0])},130 ${curve(over)} ${X(over[over.length - 1])},130`}),
      svg("polyline", {fill: "none", stroke: ORANGE, "stroke-width": 2, points: curve(path)}), ...[0, 2, 4, 6, 8, 10, 12].map(d => label(X(d), 162, d, {"text-anchor": "middle", "font-size": 13})), label(X(0) + 34, 155, "stairs", {"font-size": 13}), label(12, 16, "where it may stop", {style: `fill: ${ORANGE}`, "font-size": 13}),
      ...(x === undefined ? [] : [svg("circle", {cx: Math.max(8, X(x)), cy: x < 0 ? 138 : 122, r: 7, fill: BLUE})]));
    said.textContent = x === undefined ? (robots ? `On average they paid ${num(robots[0])}. ${robots[1]} of 1000 fell.` : "How far from the edge should the robot aim?") : x < 0 ? `It slid ${num(-x)} too far and fell down the stairs. Cost 100.` : `It stopped ${num(x)} before the edge. Cost ${num(x)}.`;
    more.textContent = !unknown() ? "On this floor it has slid a thousand times. The stops scatter around the aim with a standard deviation of 1." : tests.length ? `After ${count(tests.length, "test slide")}, which went ${tests.map(t => `${num(Math.abs(t), 1)} too ${t > 0 ? "short" : "far"}`).join(", ")}, the robot corrects its aim by ${num(Math.abs(guess))}. The next stop scatters with ${num(spread)}.` : `Floors pull the robot forwards or hold it back, by 2 as a rule. Nobody has tried this one. The next stop scatters with ${num(spread)}.`;
    history.textContent = slides.length ? `${count(slides.length, "slide")} so far, average cost ${num(slides.reduce((s, v) => s + cost(v), 0) / slides.length)}` : "";
    tested.disabled = !unknown() || tests.length >= 20;
  }
  start();
  return frame("Game: stop before the stairs", said, el("div", {class: "cb-controls"}, el("label", {}, "Floor ", kind), margin.node), chart, more, el("div", {class: "cb-controls"}, tested, slide, many), history);
}

// ------------------------------------------------------------------ 2. five models of one curve
export function fiveModels(random = Math.random) {
  const gauss = gaussian(random), MEMBERS = 5, WIDTH = 30, RIDGE = 0.02, COLOURS = ["#2f7ab8", "#5a96c8", "#1c4f80", "#7fb0d8", "#3f6f9f"];
  const world = x => x + 0.5 * Math.sin(5 * x), noise = x => 0.25 * Math.exp(-((x / 0.25) ** 2)) + 0.03;
  let nets, points, open;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 277", role: "img", "aria-label": "Measurements and the curves of five models; their values at the chosen place are in the text"});
  const place = slider("Place", -1.2, 1.2, 0.05, 0.6, () => render());
  const feature = (net, x) => net.map(([a, b]) => Math.tanh(a * x + b) / Math.sqrt(WIDTH / 6));
  function solve(A, b) {                                           // elimination, for the small ridge problem
    const n = b.length; A = A.map((row, i) => [...row, b[i]]);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { const f = A[j][i] / A[i][i]; for (let k = i; k <= n; k++) A[j][k] -= f * A[i][k]; }
    const x = Array(n).fill(0); for (let i = n - 1; i >= 0; i--) x[i] = (A[i][n] - A[i].slice(i + 1, n).reduce((s, v, k) => s + v * x[i + 1 + k], 0)) / A[i][i];
    return x;
  }
  function learn() {                                               // every member moves its random start as little as its own resample allows
    for (const net of nets) {
      const rows = points.map(() => points[Math.floor(random() * points.length)]), F = rows.map(([x]) => feature(net.hidden, x)), left = rows.map(([, y], i) => y - F[i].reduce((s, f, k) => s + f * net.start[k], 0));
      const A = net.start.map((_, i) => net.start.map((_, j) => F.reduce((s, f) => s + f[i] * f[j], i === j ? RIDGE : 0))), b = net.start.map((_, i) => F.reduce((s, f, r) => s + f[i] * left[r], 0));
      net.w = solve(A, b).map((d, k) => d + net.start[k]);
    }
  }
  const says = (net, x) => feature(net.hidden, x).reduce((s, f, k) => s + f * net.w[k], 0);
  const spread = list => { const m = list.reduce((a, b) => a + b, 0) / list.length; return Math.sqrt(list.reduce((s, v) => s + (v - m) ** 2, 0) / list.length); };
  const measure = x => points.push([x, world(x) + noise(x) * gauss()]);
  const once = button("Measure here", () => { measure(place.value); learn(); render(); }), ten = button("Measure 10 times here", () => { for (let i = 0; i < 10; i++) measure(place.value); learn(); render(); });
  const show = button("Show the world", () => { open = true; render(); });
  function start() {
    nets = [...Array(MEMBERS)].map(() => ({hidden: [...Array(WIDTH)].map(() => { const a = 4 * gauss(); return [a, -a * (2.6 * random() - 1.3)]; }), start: [...Array(WIDTH)].map(() => 0.6 * gauss())}));
    points = []; open = false;
    for (let i = 0; i < 40; i++) measure(random() < 0.75 ? -0.95 + 1.3 * random() : 0.85 + 0.15 * random());
    learn(); render();
  }
  function render() {
    const x = place.value, X = v => 220 + 165 * v, Y = v => 130 - 48 * Math.max(-2.6, Math.min(2.6, v)), xs = [...Array(97)].map((_, i) => -1.2 + i / 40), said5 = nets.map(net => says(net, x)), near = points.filter(p => Math.abs(p[0] - x) < 0.026).map(p => p[1]);
    chart.replaceChildren(line(X(-1.2), 256, X(1.2), 256), ...[-1, -0.5, 0, 0.5, 1].map(v => label(X(v), 270, num(v, 1), {"text-anchor": "middle", "font-size": 13})), line(X(x), 5, X(x), 256, {"stroke-dasharray": "3 4", "stroke-opacity": 0.6}),
      ...nets.map((net, i) => svg("polyline", {fill: "none", stroke: COLOURS[i], "stroke-width": 1.8, points: xs.map(v => `${X(v).toFixed(1)},${Y(says(net, v)).toFixed(1)}`).join(" ")})), ...points.map(([a, b]) => svg("circle", {cx: X(a), cy: Y(b), r: 2.6, fill: GREY})),
      ...(open ? [svg("polyline", {fill: "none", stroke: ORANGE, "stroke-width": 2.5, "stroke-dasharray": "7 4", points: xs.map(v => `${X(v).toFixed(1)},${Y(world(v)).toFixed(1)}`).join(" ")})] : []));
    said.textContent = `At ${num(x)} the five models say ${said5.map(v => num(v)).join(", ")}. They differ by ${num(spread(said5))}.`;
    more.textContent = `${count(points.length, "measurement")} in all. ` + (near.length > 1 ? `${near.length} of them at this place, and they scatter by ${num(spread(near))}.` : near.length ? "One of them at this place." : "None of them at this place.") + (open ? ` The world has ${num(world(x))} here, and measurements scatter by ${num(noise(x))}.` : "");
    show.disabled = open;
  }
  start();
  return frame("Lab: five models of one curve", said, el("div", {class: "cb-controls"}, place.node), chart, el("div", {class: "cb-controls"}, once, ten, show, button("Start again", start)), more);
}

// ------------------------------------------------------------------ 3. how long to imagine
export function howLong() {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 236", role: "img", "aria-label": "Size of the possible error against the number of imagined steps; the best number is in the text"});
  const policy = slider("Change of the policy", 0.01, 0.3, 0.01, 0.1, () => render()), model = slider("Error of the model per step", 0, 0.3, 0.005, 0.05, () => render()), gamma = slider("Discount", 0.8, 0.98, 0.01, 0.95, () => render());
  function render() {
    const p = policy.value, m = model.value, g = gamma.value, K = 60;
    const old = k => p * (g ** (k + 1) / (1 - g) ** 2 + g ** k / (1 - g)), wrong = k => k * m / (1 - g), both = [...Array(K + 1)].map((_, k) => old(k) + wrong(k));
    const best = both.indexOf(Math.min(...both)), top = 1.6 * both[0], X = k => 45 + 6.2 * k, Y = v => 195 - 165 * Math.min(1, v / top), draw = (f, colour, more = {}) => svg("polyline", {fill: "none", stroke: colour, "stroke-width": 2, points: both.map((_, k) => `${X(k).toFixed(1)},${Y(f(k)).toFixed(1)}`).join(" "), ...more});
    chart.replaceChildren(line(45, 195, 420, 195), line(45, 195, 45, 25), ...[0, 10, 20, 30, 40, 50, 60].map(k => label(X(k), 212, k, {"text-anchor": "middle", "font-size": 13})), label(420, 228, "imagined steps", {"text-anchor": "end", "font-size": 13}), label(8, 16, "possible error", {"font-size": 13}),
      draw(old, GREY, {"stroke-dasharray": "5 4"}), draw(wrong, ORANGE, {"stroke-dasharray": "5 4"}), draw(k => both[k], BLUE, {"stroke-width": 3}), svg("circle", {cx: X(best), cy: Y(both[best]), r: 6, fill: BLUE}), label(415, 16, "sum", {"text-anchor": "end", style: `fill: ${BLUE}`, "font-size": 13}), label(375, 16, "model", {"text-anchor": "end", style: `fill: ${ORANGE}`, "font-size": 13}), label(325, 16, "old policy", {"text-anchor": "end", style: `fill: ${GREY}`, "font-size": 13}));
    said.textContent = best === K ? "The sum still falls after 60 steps." : `The sum is smallest for ${count(best, "imagined step")}.`;
    more.textContent = best === K ? "" : `One more step would remove ${num(g ** best * p, 4)} and add ${num(m, 4)}.`;
  }
  render();
  return frame("How long should the model imagine?", said, el("div", {class: "cb-controls"}, policy.node, model.node, gamma.node), chart, more);
}
