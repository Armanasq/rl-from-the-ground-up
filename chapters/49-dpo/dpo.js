// The interactive parts of chapter 49.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a";
const percent = p => `${num(100 * p, 1)} %`;
const sigmoid = x => 1 / (1 + Math.exp(-x)), softmax = z => { const top = Math.max(...z), w = z.map(v => Math.exp(v - top)), sum = w.reduce((a, b) => a + b); return w.map(v => v / sum); };

// ------------------------------------------------------------------ 1. raters prefer "No." to "Never!"
export function onePair() {
  const names = ["No.", "Never!", "Yes."], colours = [BLUE, ORANGE, GREY];
  const models = {shared: {start: [0], numbers: ([t]) => [t, 2 * t, 0], slope: ([a]) => [a[0] + 2 * a[1]]}, own: {start: [0, 0, 0], numbers: z => z, slope: ([a]) => a}};
  let kind = "shared", weights, steps, guess, history;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 215", role: "img", "aria-label": "Shares of the three answers during the training; the numbers are in the text"});
  const asks = ["rise", "fall"].map(w => button(`It will ${w}`, () => { guess = w; render(); })), train = button("Train 5 steps", () => { for (let i = 0; i < 5; i++) step(); render(); });
  const pick = el("select", {"aria-label": "Model", onchange: e => { kind = e.target.value; start(); }}, el("option", {value: "shared"}, "one weight for all answers"), el("option", {value: "own"}, "a number for each answer"));
  const gap = () => { const z = models[kind].numbers(weights); return z[0] - z[1]; };                  // the reference has three equal numbers
  function step() {                                                                                   // the slope of -ln sigmoid(gap) is sigmoid(-gap) times (1, -1, 0)
    const force = sigmoid(-gap()), d = models[kind].slope([[force, -force, 0]]);
    weights = weights.map((w, i) => w + 0.5 * d[i]); steps++; history.push(softmax(models[kind].numbers(weights)));
  }
  function start() { weights = [...models[kind].start]; steps = 0; guess = null; history = [softmax(models[kind].numbers(weights))]; render(); }
  function render() {
    const now = history.at(-1), X = i => 40 + 280 * i / Math.max(40, steps), Y = p => 185 - 165 * p;
    chart.replaceChildren(line(40, 185, 320, 185), ...[0, 0.5, 1].flatMap(p => [label(34, Y(p) + 4, `${100 * p} %`, {"text-anchor": "end", "font-size": 12})]), label(320, 203, `step ${Math.max(40, steps)}`, {"text-anchor": "end", "font-size": 12}),
      ...names.flatMap((name, i) => [svg("polyline", {fill: "none", stroke: colours[i], "stroke-width": 2.5, "stroke-dasharray": i === 2 ? "5 4" : "none", points: history.map((q, t) => `${X(t)},${Y(q[i])}`).join(" ")}), svg("circle", {cx: X(steps), cy: Y(now[i]), r: 4, fill: colours[i]})]),
      ...names.map((name, i) => label(334, 40 + 24 * i, `${name} ${percent(now[i])}`, {"font-size": 14, style: `fill: ${colours[i]}`})));
    const loss = Math.log(1 + Math.exp(-gap()));
    said.textContent = guess ? `Step ${steps}, loss ${num(loss)}. “No.” has ${percent(now[0])}.` : "Raters always prefer “No.” to “Never!”. What will happen to the share of “No.”?";
    more.textContent = !guess || steps < 20 ? "" : `You said that it will ${guess}. It has ${now[0] > 1 / 3 ? "risen" : "fallen"} from 33.3 % to ${percent(now[0])}, and “Never!” is at ${percent(now[1])}. The loss sees only the ratio of these two.`;
    train.disabled = !guess || steps >= 200; asks.forEach(b => b.disabled = guess !== null);
  }
  start();
  return frame("One pair of answers", el("p", {}, "“Is 7 an even number?”"), el("div", {class: "cb-controls"}, el("label", {}, "Model ", pick), ...asks, train, button("Start again", start)), said, chart, more);
}

// ------------------------------------------------------------------ 2. a pair that is always won
export function howSure() {
  const share = slider("Raters prefer A in how many % of the cases", 50, 100, 5, 75, reset), beta = slider("β", 0.25, 2, 0.25, 1, reset);
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 210", role: "img", "aria-label": "Share of answer A during the training with both losses; the numbers are in the text"});
  let gaps, steps, seen;
  const slopes = [(g, p, b) => b * (p * sigmoid(-b * g) - (1 - p) * sigmoid(b * g)), (g, p, b) => 2 * ((2 * p - 1) / (2 * b) - g)];
  function reset() { gaps = [0, 0]; steps = 0; seen = [[0.5, 0.5]]; render(); }
  function run(n) { const p = share.value / 100, b = beta.value; for (let i = 0; i < n; i++) { gaps = gaps.map((g, k) => g + 0.1 * slopes[k](g, p, b)); steps++; if (steps % 10 === 0) seen.push(gaps.map(sigmoid)); } render(); }
  function render() {
    const X = i => 40 + 380 * i / Math.max(1, seen.length - 1), Y = p => 180 - 160 * p;
    chart.replaceChildren(line(40, 180, 420, 180), ...[0, 0.5, 1].map(p => label(34, Y(p) + 4, `${100 * p} %`, {"text-anchor": "end", "font-size": 12})), label(420, 198, `step ${steps}`, {"text-anchor": "end", "font-size": 12}),
      ...[BLUE, ORANGE].map((colour, k) => svg("polyline", {fill: "none", stroke: colour, "stroke-width": 2.5, "stroke-dasharray": k ? "6 4" : "none", points: seen.map((q, i) => `${X(i)},${Y(q[k])}`).join(" ")})),
      label(60, 206, "DPO", {"font-size": 13, style: `fill: ${BLUE}`}), label(110, 206, "IPO, dashed", {"font-size": 13, style: `fill: ${ORANGE}`}));
    said.textContent = `After ${steps} steps A has ${percent(sigmoid(gaps[0]))} with DPO and ${percent(sigmoid(gaps[1]))} with IPO`;
    const p = share.value / 100, ends = [p === 1 ? 1 : sigmoid(Math.log(p / (1 - p)) / beta.value), sigmoid((2 * p - 1) / (2 * beta.value))];
    more.textContent = `The training ends at ${percent(ends[0])} with DPO${p === 1 ? ", but only after endless steps," : ""} and at ${percent(ends[1])} with IPO.`;
  }
  const node = frame("How sure can one be?", el("div", {class: "cb-controls"}, share.node, beta.node, button("100 steps", () => run(100)), button("2000 steps", () => run(2000)), button("Start again", reset)), said, chart, more);
  reset();
  return node;
}
