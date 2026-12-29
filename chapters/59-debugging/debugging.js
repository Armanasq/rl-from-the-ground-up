// The interactive parts of chapter 59. data/cases.json is written by validate.py: the program, the planted errors and what every test said.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const LISTING = "margin: .6rem 0; padding: 0; list-style: none; font-family: var(--bs-font-monospace, monospace); font-size: .8rem; line-height: 1.5";
const LINE = "display: block; width: 100%; min-height: 0; margin: 0; padding: .1rem .5rem; border: 0; border-radius: 0; background: none; color: inherit; font: inherit; text-align: left; white-space: pre-wrap; overflow-wrap: anywhere; cursor: pointer";
const seconds = s => s < 1 ? "under a second" : count(Math.round(s), "second");

// ------------------------------------------------------------------ 1. one line is wrong, find it
export function errorHunt(page, random = Math.random) {
  const names = Object.keys(page.cases), done = [];
  let left = [], now, run, used, time, over;
  const said = el("p", {class: "big", "aria-live": "polite"}), log = el("ul"), record = el("p", {"aria-live": "polite"}), code = el("ol", {style: LISTING});
  const chart = svg("svg", {viewBox: "0 0 440 190", role: "img", "aria-label": "How long the poles stay up during training, next to the range of the right program; the last values are given in the list of tests"});
  const tests = page.tests.map(t => ({...t, node: button(`${t.label} (${seconds(t.seconds)})`, () => ask(t))}));
  const train = button(`Train it on the pole (${seconds(page.training)})`, () => {
    const scores = page.cases[now].runs[run];
    time += page.training; used += 1; train.disabled = true;
    log.append(el("li", {}, `Training: after 12 000 moves the poles stay up for ${num(scores[scores.length - 1], 0)} moves. The right program ended between ${num(page.low[page.low.length - 1], 0)} and ${num(page.high[page.high.length - 1], 0)}`));
    draw(scores); render();
  });
  const none = button("There is no error", () => guess(-1)), next = button("Next program", start), show = button("Show me the line", () => finish("The answer."));
  function ask(t) {
    time += t.seconds; used += 1; t.node?.setAttribute("disabled", "");
    tests.find(x => x.id === t.id).node.disabled = true;
    const found = page.cases[now].said[t.id];
    log.append(el("li", {}, `${t.label}: ${found || "nothing wrong"}`));
    render();
  }
  function draw(scores) {
    const X = i => 46 + 380 * i / (scores.length - 1), Y = v => 160 - 140 * v / 500, points = v => v.map((y, i) => `${X(i).toFixed(1)},${Y(y).toFixed(1)}`);
    chart.style.display = "";
    chart.replaceChildren(...[0, 250, 500].flatMap(v => [line(46, Y(v), 426, Y(v), {"stroke-opacity": .25}), label(40, Y(v) + 5, v, {"text-anchor": "end", "font-size": 13})]),
      svg("polygon", {points: [...points(page.high), ...points(page.low).reverse()].join(" "), fill: "currentColor", "fill-opacity": .14}),
      svg("polyline", {points: points(scores).join(" "), fill: "none", stroke: BLUE, "stroke-width": 2.5}), label(46, 184, "moves of training, up to 12 000", {"font-size": 13}), label(426, 184, `grey: ${page.right} right runs`, {"text-anchor": "end", "font-size": 13}));
  }
  function guess(i) {
    if (over) return;
    if (page.cases[now].lines.includes(i)) { done.push(time); return finish(`Right, after ${count(used, "test")} and ${seconds(time)}.`); }
    time += page.training;
    said.textContent = i < 0 ? "There is an error." : `Line ${i + 1} is as it should be.`;
    said.textContent += ` A wrong repair costs one training run, ${seconds(page.training)}.`;
  }
  function finish(text) {
    const c = page.cases[now];
    over = true; render();
    said.textContent = `${text} ${c.answer}`;
    c.lines.forEach(i => { if (i >= 0) code.children[i].firstChild.style.background = "color-mix(in srgb, #cc7a29 30%, transparent)"; });
  }
  function start() {
    if (!left.length) left = names.map(n => [random(), n]).sort((a, b) => a[0] - b[0]).map(x => x[1]);
    now = left.pop(); run = Math.floor(random() * page.cases[now].runs.length); used = 0; time = 0; over = false;
    log.replaceChildren(); chart.style.display = "none"; train.disabled = false; tests.forEach(t => t.node.disabled = false);
    const c = page.cases[now];
    code.replaceChildren(...c.code.map((text, i) => { const b = el("button", {style: LINE, "aria-label": `Line ${i + 1}: ${text.trim()}`}, text || " "); b.addEventListener("click", () => guess(i)); return el("li", {}, b); }));
    node.now = now;                                               // read by the browser test
    render();
    said.textContent = "One line of this program may be wrong or missing. Run tests, read, and press the line that you would repair. If a line is missing, press the one after the gap.";
  }
  function render() {
    none.disabled = show.disabled = over; if (over) { train.disabled = true; tests.forEach(t => t.node.disabled = true); }
    record.textContent = `${count(used, "test")}, ${time ? seconds(time) : "0 seconds"} spent.` + (done.length ? ` Found so far: ${done.length}, on average after ${seconds(done.reduce((a, b) => a + b, 0) / done.length)}.` : "");
  }
  const node = frame("Game: find the wrong line", said, el("div", {class: "cb-controls"}, train, ...tests.map(t => t.node)), log, chart, code, el("div", {class: "cb-controls"}, none, show, next), record);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. how large may the error of a right program be?
export function tolerance(random = Math.random) {
  const N = 200, right = [0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 0];
  let good, bad;
  const moves = el("select", {"aria-label": "Moves of each learner"}, ...[100, 300, 1000, 3000].map(v => el("option", {value: v}, v)));
  const limit = slider("Tolerance", 0.01, 0.3, 0.01, 0.15, () => render());
  const said = el("p", {class: "big", "aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 210", role: "img", "aria-label": "Largest error of 200 right and 200 wrong learners, and the tolerance; the numbers beyond it are given in the text"});
  function learner(n, wrong) {
    const v = [...right]; let room = 3, clock = 0;
    for (let k = 0; k < n; k++) {
      const next = room + (random() < 0.5 ? -1 : 1), end = next === 0 || next === 6, cut = ++clock === 10;
      v[room] += 0.05 * ((next === 6) + (end || (cut && wrong) ? 0 : v[next]) - v[room]);
      if (end || cut) { room = 3; clock = 0; } else room = next;
    }
    return Math.max(...v.map((x, i) => Math.abs(x - right[i])));
  }
  const start = () => { [good, bad] = [false, true].map(w => Array.from({length: N}, () => learner(+moves.value, w))); render(); };
  function render() {
    const X = e => 20 + 400 * Math.min(e, 0.35) / 0.35, t = limit.value;
    const pile = (list, base, fill) => { const high = {}; return list.map(e => { const k = Math.round(X(e) / 5); high[k] = (high[k] || 0) + 1; return svg("circle", {cx: 5 * k, cy: base - 2.4 * high[k], r: 2, fill}); }); };
    chart.replaceChildren(line(20, 90, 420, 90), line(20, 180, 420, 180), ...pile(good, 90, BLUE), ...pile(bad, 180, ORANGE), line(X(t), 4, X(t), 184, {"stroke-dasharray": "5 4", "stroke-width": 2}),
      label(420, 20, "right", {"text-anchor": "end", style: `fill: ${BLUE}`}), label(420, 112, "wrong", {"text-anchor": "end", style: `fill: ${ORANGE}`}), ...[0, 0.1, 0.2, 0.3].map(e => label(X(e), 200, e, {"text-anchor": "middle", "font-size": 13})));
    const alarms = good.filter(e => e > t).length, found = bad.filter(e => e > t).length;
    said.textContent = `The test complains about ${alarms} of ${N} right learners and finds ${found} of ${N} wrong ones.`;
    node.values = {good, bad};                                    // read by the browser test
  }
  moves.addEventListener("change", start);
  const node = frame("A tolerance for a noisy test", el("div", {class: "cb-controls"}, el("label", {}, "Moves of each learner ", moves), limit.node), chart, said, el("div", {class: "cb-controls"}, button("New learners", start)));
  start();
  return node;
}
