// The interactive parts of chapter 18. data/routes.json holds the exact distributions, written and checked by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a";
const percent = (v, digits = 0) => `${num(100 * v, digits)}\u202f%`;
const sum = list => list.reduce((a, b) => a + b, 0);

// ------------------------------------------------------------------ 1. two routes with the same average
export function twoRoutes(data, random = Math.random) {
  const names = ["to the socket", "to the charger"], colours = [BLUE, ORANGE], LOW = -16, HIGH = 8;
  const exact = [data.socket, data.charger].map(z => Object.entries(z).map(([t, p]) => [+t, p]).sort((a, b) => a[0] - b[0]));
  let runs, shown = false;
  const said = el("p", {class: "big", "aria-live": "polite"}), averages = el("p"), shares = el("p"), answer = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 250", role: "img", "aria-label": "Two bar charts, one per route, of how often each total occurred; averages and shares are given in the text"});
  const draw = z => { let u = random(); for (const [t, p] of z) if ((u -= p) < 0) return t; return z.at(-1)[0]; };
  const send = (k, n) => { let t; for (let i = 0; i < n; i++) runs[k].push(t = draw(exact[k])); said.textContent = n === 1 ? `This robot went ${names[k]} and came back with a total of ${num(t)}.` : `${n} robots went ${names[k]}.`; render(); };
  const goal = slider("The robot needs at least", -5, 8, 1, 0, () => render());
  const reach = (list, b) => list.filter(t => t >= b).length / list.length;
  const show = button("Show the exact numbers", () => { shown = true; render(); });
  function render() {
    chart.replaceChildren();
    const X = t => 24 + 16 * (Math.max(LOW, t) - LOW);
    [0, 1].forEach(k => {
      const base = 100 + 118 * k, n = Math.max(1, runs[k].length);
      chart.append(line(20, base, 425, base), label(24, base - 78, names[k], {"font-size": 14}));
      for (let t = LOW; t <= HIGH; t++) {
        const share = runs[k].filter(v => Math.max(LOW, v) === t).length / n, p = sum(exact[k].filter(([v]) => Math.max(LOW, v) === t).map(v => v[1]));
        if (share) chart.append(svg("rect", {x: X(t), y: base - 88 * share, width: 13, height: 88 * share, fill: colours[k], "fill-opacity": t >= goal.value ? 1 : .4}));
        if (shown && p > .002) chart.append(line(X(t) - 1, base - 88 * p, X(t) + 14, base - 88 * p, {"stroke-width": 2}));
      }
      chart.append(line(X(goal.value) - 1.5, base + 4, X(goal.value) - 1.5, base - 92, {"stroke-dasharray": "4 4"}));
    });
    for (const t of [-15, -10, -5, 0, 5]) chart.append(label(X(t) + 6, 240, num(t), {"text-anchor": "middle", "font-size": 13}));
    averages.textContent = [0, 1].map(k => runs[k].length ? `${count(runs[k].length, "run")} ${names[k]}, average ${num(sum(runs[k]) / runs[k].length)}` : `no run ${names[k]} yet`).join("; ") + ".";
    shares.textContent = runs[0].length && runs[1].length ? `At least ${num(goal.value)}: ${percent(reach(runs[0], goal.value))} of the runs ${names[0]}, ${percent(reach(runs[1], goal.value))} of those ${names[1]}.` : "Send robots both ways to compare.";
    const p = k => sum(exact[k].filter(([t]) => t >= goal.value).map(v => v[1])), mean = k => sum(exact[k].map(([t, q]) => t * q));
    answer.textContent = shown ? `Exact averages: ${num(mean(0))} and ${num(mean(1))}. Exact chance of at least ${num(goal.value)}: ${percent(p(0), 1)} ${names[0]}, ${percent(p(1), 1)} ${names[1]}.` : "";
    show.disabled = shown;
  }
  const start = () => { runs = [[], []]; shown = false; said.textContent = "Both routes start in room C. Send a robot."; render(); };
  const node = frame("Two routes from room C", said, el("div", {class: "cb-controls"}, "Socket:", button("One robot right", () => send(0, 1)), button("200 robots right", () => send(0, 200))),
    el("div", {class: "cb-controls"}, "Charger:", button("One robot down", () => send(1, 1)), button("200 robots down", () => send(1, 200))),
    chart, averages, el("div", {class: "cb-controls"}, goal.node), shares, el("div", {class: "cb-controls"}, show, button("Start again", start)), answer);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. back onto the grid
export function split(places, p, atoms, printed = false) {
  const width = atoms[1] - atoms[0], m = atoms.map(() => 0);
  places.forEach((x, j) => {
    const b = (Math.max(atoms[0], Math.min(atoms.at(-1), x)) - atoms[0]) / width, near = Math.abs(b - Math.round(b)) < 1e-9 ? Math.round(b) : b;
    const l = Math.floor(near), u = Math.ceil(near);
    if (l === u) { if (!printed) m[l] += p[j]; } else { m[l] += p[j] * (u - near); m[u] += p[j] * (near - l); }
  });
  return m;
}
export function projection() {
  const atoms = [0, 1, 2], p = [.2, .5, .3];
  let ended = false, printed = false;
  const said = el("p", {class: "big", "aria-live": "polite"}), moved = el("p"), sums = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 270", role: "img", "aria-label": "Above, the moved totals with their probabilities. Below, the probabilities on the three fixed totals; the numbers are given in the text"});
  const reward = slider("Reward", -1, 2, .25, .5, () => render()), gamma = slider("Discount γ", .5, 1, .1, .9, () => render());
  const end = button("The step ended the run", () => { ended = !ended; render(); }), faulty = button("Compute as printed in the paper", () => { printed = !printed; render(); });
  const X = v => 130 + 90 * v;
  function render() {
    const places = atoms.map(z => reward.value + (ended ? 0 : gamma.value * z)), m = split(places, p, atoms, printed), kept = places.map(x => Math.max(0, Math.min(2, x)));
    end.setAttribute("aria-pressed", ended); faulty.setAttribute("aria-pressed", printed);
    chart.replaceChildren(line(20, 100, 425, 100), line(20, 240, 425, 240), label(20, 20, "after the step"), label(20, 150, "on the grid"));
    const at = {};
    places.forEach((x, j) => { const px = X(x), low = at[px.toFixed(1)] ?? 0; at[px.toFixed(1)] = low + p[j]; chart.append(svg("rect", {x: px - 5, y: 100 - 75 * (low + p[j]), width: 10, height: 75 * p[j], fill: [BLUE, ORANGE, GREY][j]})); });
    places.forEach((x, j) => atoms.forEach((z, i) => { const w = Math.max(0, 1 - Math.abs(kept[j] - z)); if (w > 1e-9) chart.append(line(X(x), 102, X(z), 238 - 75 * m[i], {style: `stroke: ${[BLUE, ORANGE, GREY][j]}`, "stroke-width": 1 + 3 * w * p[j], "stroke-opacity": .6})); }));
    atoms.forEach((z, i) => chart.append(svg("rect", {x: X(z) - 12, y: 240 - 75 * m[i], width: 24, height: 75 * m[i], fill: "currentColor", "fill-opacity": .55}), label(X(z), 260, num(z), {"text-anchor": "middle"})));
    said.textContent = `On the grid: ${m.map(v => num(v, 3)).join(", ")}.`;
    moved.textContent = `The totals 0, 1 and 2 have moved to ${places.map(v => num(v, 3)).join(", ")}.${places.some((x, j) => Math.abs(x - kept[j]) > 1e-9) ? ` What lies outside is moved to the edge first: ${kept.map(v => num(v, 3)).join(", ")}.` : ""}`;
    const mass = sum(m);
    sums.textContent = `Sum of the probabilities ${num(mass, 3)}, average ${num(sum(m.map((v, i) => v * atoms[i])), 3)}. Average of the moved totals ${num(sum(places.map((v, j) => v * p[j])), 3)}.` + (mass < .999 ? ` ${num(1 - mass, 3)} of the probability is lost.` : "");
  }
  render();
  return frame("Put the moved totals back onto the grid", el("div", {class: "cb-controls"}, reward.node, gamma.node), el("div", {class: "cb-controls"}, end, faulty), said, moved, chart, sums);
}

// ------------------------------------------------------------------ 3. a mark pulled by the runs
export function levelPull() {
  const runs = [-12, 3, 4, 5, 6, 6.5, 7, 7.4, 7.7, 8], X = v => 40 + 17 * (v + 13);
  let mark, steps;
  const said = el("p", {class: "big", "aria-live": "polite"}), pulls = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 110", role: "img", "aria-label": "Ten totals on a line and a movable mark; its place is given in the text"});
  const level = slider("Level", .05, .95, .1, .25, () => start());
  const force = () => { const below = runs.filter(t => t < mark - 1e-9).length, on = runs.filter(t => Math.abs(t - mark) <= 1e-9).length; return {below, above: 10 - below - on, up: level.value * (10 - below - on), down: (1 - level.value) * below}; };
  const step = n => { for (let i = 0; i < n; i++) { const {up, down} = force(); steps += 1; mark += (up - down) * Math.max(.002, .5 / (1 + steps / 20)); } render(); };
  const start = () => { mark = 0; steps = 0; render(); };
  function render() {
    const {below, above, up, down} = force(), net = up - down;
    chart.replaceChildren(line(30, 70, 425, 70), ...[-10, -5, 0, 5].map(v => label(X(v), 92, num(v), {"text-anchor": "middle"})), ...runs.map(t => svg("circle", {cx: X(t), cy: 62, r: 5.5, fill: t < mark ? BLUE : GREY})),
      line(X(mark), 25, X(mark), 78, {style: `stroke: ${ORANGE}`, "stroke-width": 3}), ...(Math.abs(net) > .01 ? [line(X(mark), 32, X(mark) + 14 * net, 32, {style: `stroke: ${ORANGE}`, "stroke-width": 4})] : []));
    said.textContent = `Level ${num(level.value)}, the mark is at ${num(mark, 1)}` + (steps ? ` after ${count(steps, "step")}.` : ".");
    pulls.textContent = `${count(above, "run")} above ${above === 1 ? "pulls" : "pull"} up, each with ${num(level.value)}. ${count(below, "run")} below ${below === 1 ? "pulls" : "pull"} down, each with ${num(1 - level.value)}. Together ${num(net)}.`;
  }
  start();
  return frame("A mark pulled by ten runs", el("div", {class: "cb-controls"}, level.node), said, chart, pulls, el("div", {class: "cb-controls"}, button("One step", () => step(1)), button("200 steps", () => step(200)), button("Start again", start)));
}
