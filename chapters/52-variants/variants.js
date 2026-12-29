// The interactive parts of chapter 52. data/ratios.json holds the ratios that figures.py measured with writer 1.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a";
const say = () => el("p", {class: "big", "aria-live": "polite"}), small = () => el("p", {"aria-live": "polite"}), row = (...x) => el("div", {class: "cb-controls"}, ...x);
const mark = (x, y, t, more = {}) => svg("text", {x, y, "font-size": 14, fill: "currentColor", ...more}, t);

// ------------------------------------------------------------------ 1. five programs, the same answers
const G = 8, WIDTH = 40, METHODS = ["GRPO", "RLOO", "Dr. GRPO", "DAPO", "GSPO"];

/** The push on ln p of one whole answer in the first step. Each answer is {right, tokens, times, k}, k the number of right ones in its group of eight. */
export function pushes(method, answers) {
  const used = answers.filter(a => a.k > 0 && a.k < G), many = answers.reduce((s, a) => s + a.times, 0), tokens = used.reduce((s, a) => s + a.times * a.tokens, 0);
  return answers.map(a => {
    const mean = a.k / G, away = (a.right ? 1 : 0) - mean, scatter = Math.sqrt(mean * (1 - mean)), units = scatter ? away / scatter : 0;
    return {"GRPO": units / a.tokens, "GSPO": units / a.tokens, "DAPO": scatter ? units * many / tokens : 0, "Dr. GRPO": away / WIDTH, "RLOO": away * G / (G - 1) / WIDTH}[method];
  });
}

export function five() {
  let method = "GRPO", guess = 0;
  const seen = new Set(["GRPO"]), said = say(), more = small(), end = small();
  const chart = svg("svg", {viewBox: "0 0 440 262", role: "img", "aria-label": "One bar for each kind of answer, upwards to the right and downwards to the left; the values are in the text below"});
  const buttons = METHODS.map(m => button(m, () => { method = m; seen.add(m); render(); }));
  const hard = slider("Right answers to the hard sum", 0, G, 1, 1, () => render());
  const guesses = [1, 2, 3, 4, 5].map(n => el("button", {"aria-label": `${n} different pictures`, onclick: () => { guess = n; render(); }}, n));
  const list = () => [["634.", 1, 4], ["500,620,634.", 1, 12], ["524.", 0, 4], ["634,524.", 0, 8]].map(([a, right, tokens]) => ({a, right, tokens, times: 2, k: 4}))
    .concat([["7634.", 1, hard.value], ["7624.", 0, G - hard.value]].map(([a, right, times]) => ({a, right, tokens: 5, times, k: hard.value})));
  function render() {
    const all = list(), push = pushes(method, all), top = Math.max(...push.map(Math.abs)), part = push.map(v => 100 * v / top);
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", METHODS[i] === method)); guesses.forEach((b, i) => b.setAttribute("aria-pressed", guess === i + 1));
    const X = v => 290 + 1.2 * v, parts = [mark(4, 16, "348+286"), mark(4, 172, "4348+3286")];
    all.forEach((a, i) => {
      const y = 24 + 30 * i + (i > 3 ? 36 : 0), pale = a.times === 0 ? 0.35 : 1;
      parts.push(mark(10, y + 16, a.a, {opacity: pale}), mark(146, y + 16, a.times ? `${a.times}×` : "none", {opacity: 0.7, "text-anchor": "end"}));
      if (a.times) parts.push(svg("rect", {x: Math.min(X(0), X(part[i])), y: y + 2, width: Math.max(1, Math.abs(X(part[i]) - X(0))), height: 20, fill: a.right ? BLUE : ORANGE}));
    });
    parts.push(svg("line", {x1: X(0), x2: X(0), y1: 20, y2: 250, stroke: GREY}));
    chart.replaceChildren(...parts);
    const words = i => `${all[i].a.replace(/\.$/, "")} ${num(part[i], 0)}`;
    said.textContent = `${method}: the two wrong answers to 348+286 get ${num(part[2], 0)} and ${num(part[3], 0)}.`;
    more.textContent = `Push on one answer, the strongest is 100. ${[0, 1, 2, 3].map(words).join(", ")}. ` + (hard.value % G ? `Hard sum: ${words(4)}, ${words(5)}.` : "The answers to the hard sum are all alike, and nobody pushes them.");
    const left = METHODS.length - seen.size;
    end.textContent = guess === 0 ? `Seen ${seen.size} of 5 programs. How many different pictures are there?` : left ? `Your guess is ${guess}. ${count(left, "program")} still to look at.`
      : `There are three${guess === 3 ? ", as you said" : `, you said ${guess}`}. GRPO and GSPO are the same in the first step, and so are RLOO and Dr. GRPO. DAPO stands between them. It pays no attention to the length, like Dr. GRPO, but divides by the scatter, like GRPO.`;
    node.part = part;
  }
  const reset = button("Start again", () => { method = "GRPO"; guess = 0; seen.clear(); seen.add("GRPO"); hard.set({min: 0, max: G, step: 1, value: 1}); render(); });
  const node = frame("Five programs and the same sixteen answers", row(...buttons), row(hard.node), said, chart, more, row(el("span", {}, "Different pictures:"), ...guesses, reset), end);
  render();
  return node;
}

// ------------------------------------------------------------------ 2. a right answer, a short wrong one and a long wrong one
/** Exact slopes for one preference for each answer, as climb() in scratch.py. */
export function climb(start, tokens, steps, rate, byLength) {
  const mean = start.reduce((s, p, i) => s + p * tokens[i], 0), path = [start], preference = start.map(Math.log);
  for (let n = 0; n < steps; n++) {
    const p = path[n], weight = p.map((_, i) => ((i === 0 ? 1 : 0) - p[0]) / (byLength ? tokens[i] : mean)), average = p.reduce((s, x, i) => s + x * weight[i], 0);
    p.forEach((x, i) => { preference[i] += rate * x * (weight[i] - average); });
    const top = Math.max(...preference), e = preference.map(v => Math.exp(v - top)), sum = e.reduce((a, b) => a + b);
    path.push(e.map(v => v / sum));
  }
  return path;
}

export function three() {
  const STEPS = 2000, said = say(), more = small();
  let byLength = null, shown = 0, path = null, run = 0;
  const chart = svg("svg", {viewBox: "0 0 440 236", role: "img", "aria-label": "Probabilities of the three answers during the steps; the most important values are in the text"});
  const right = slider("Right answer, tokens", 2, 50, 1, 20, () => clear()), short = slider("First wrong answer, tokens", 2, 50, 1, 2, () => clear()), long = slider("Second wrong answer, tokens", 2, 50, 1, 50, () => clear());
  const share = slider("Right at the start in %", 1, 60, 1, 20, () => clear());
  const ways = [["Each by its own length", true], ["All by the same number", false]].map(([name, how]) => [how, button(name, async () => {
    byLength = how; const mine = ++run, p = share.value / 100;
    path = climb([p, (1 - p) / 2, (1 - p) / 2], [right.value, short.value, long.value], STEPS, 1, how);
    for (shown = 0; shown < STEPS && mine === run; shown = Math.min(STEPS, shown + 50)) { render(); await new Promise(r => setTimeout(r, 20)); }
    if (mine === run) render();
  })]);
  const reset = button("Start again", () => { for (const [s, v, a, b] of [[right, 20, 2, 50], [short, 2, 2, 50], [long, 50, 2, 50], [share, 20, 1, 60]]) s.set({min: a, max: b, step: 1, value: v}); clear(); });
  function clear() { run += 1; path = null; byLength = null; shown = 0; render(); }
  const X = n => 40 + 380 * n / STEPS, Y = p => 196 - 180 * p;
  function render() {
    ways.forEach(([how, b]) => b.setAttribute("aria-pressed", how === byLength));
    const p = share.value / 100, now = path ? path[shown] : [p, (1 - p) / 2, (1 - p) / 2];
    const lines = path ? [BLUE, GREY, ORANGE].map((c, i) => svg("polyline", {fill: "none", stroke: c, "stroke-width": 2.4, "stroke-dasharray": i === 1 ? "6 4" : "none", points: Array.from({length: Math.floor(shown / 10) + 1}, (_, n) => `${X(10 * n).toFixed(1)},${Y(path[10 * n][i]).toFixed(1)}`).join(" ")})) : now.map((v, i) => svg("circle", {cx: X(0) + 6 * (i - 1), cy: Y(v), r: 4.5, fill: [BLUE, GREY, ORANGE][i]}));
    chart.replaceChildren(...[0, 0.5, 1].flatMap(v => [svg("line", {x1: 40, x2: 420, y1: Y(v), y2: Y(v), stroke: GREY, "stroke-opacity": 0.35}), mark(34, Y(v) + 5, `${100 * v}`, {"text-anchor": "end"})]), ...[0, 1000, 2000].map(n => mark(X(n), 214, n, {"text-anchor": n === 2000 ? "end" : "middle"})), ...lines,
      mark(60, 232, "right", {fill: BLUE, style: `fill:${BLUE}`}), mark(130, 232, "first wrong", {style: `fill:${GREY}`}), mark(240, 232, "second wrong", {style: `fill:${ORANGE}`}));
    said.textContent = `Step ${shown}. Right ${num(100 * now[0], 1)} %, first wrong ${num(100 * now[1], 1)} %, second wrong ${num(100 * now[2], 1)} %.`;
    if (!path) more.textContent = "Both wrong answers start with the same probability. What will happen to each of them?";
    else if (shown === STEPS) {
      const tops = [1, 2].map(i => Math.max(...path.map(q => q[i]))), rises = tops.map(t => t > path[0][1] + 5e-4), at = path.findIndex(q => q[0] >= 0.9);
      more.textContent = (rises[0] || rises[1] ? `The ${rises[1] ? "second" : "first"} wrong answer first rose, from ${num(100 * path[0][1], 1)} to ${num(100 * Math.max(...tops), 1)} %, although it is never right. ` : "No wrong answer ever rose. ") + (at < 0 ? "The right answer has not reached 90 %." : `The right answer reached 90 % after ${at} steps.`);
    } else more.textContent = "";
    node.path = path; node.shown = shown;
  }
  const node = frame("A right answer and two wrong ones", row(right.node, short.node, long.node, share.node), row(...ways.map(w => w[1]), reset), said, chart, more);
  clear();
  return node;
}

// ------------------------------------------------------------------ 3. the ratio of a token, of an answer by its mean, and of a whole answer
export function ratios(page) {
  const steps = Object.keys(page), names = ["single tokens", "answers, geometric mean", "answers, product"], keys = ["token", "mean", "product"];
  let at = steps[2];
  const said = say(), more = small(), clip = slider("Clip range in %", 1, 50, 1, 20, () => render());
  const buttons = steps.map(k => [k, el("button", {"aria-label": `after ${k} steps`, onclick: () => { at = k; render(); }}, k)]);
  const chart = svg("svg", {viewBox: "0 0 440 306", role: "img", "aria-label": "Three histograms of ratios between one half and two; the shares outside of the clip range are in the text"});
  const outside = (list, e) => 100 * list.filter(x => x > 1 + e || x < 1 - e).length / list.length;
  const scatter = list => { const m = list.reduce((a, b) => a + b) / list.length; return Math.sqrt(list.reduce((s, x) => s + (x - m) ** 2, 0) / list.length); };
  function render() {
    const e = clip.value / 100, data = page[at], X = r => 24 + 392 * (Math.log2(Math.min(2, Math.max(0.5, r))) + 1) / 2, parts = [], out = keys.map(k => outside(data[k], e));
    keys.forEach((k, i) => {
      const base = 88 + 94 * i, bins = Array(41).fill(0);
      for (const r of data[k]) bins[Math.min(40, Math.max(0, Math.round((Math.log2(r) + 1) * 20)))] += 1;
      parts.push(mark(24, base - 62, names[i]), svg("line", {x1: 20, x2: 420, y1: base, y2: base, stroke: GREY}));
      bins.forEach((n, b) => { const r = 2 ** (b / 20 - 1); if (n) parts.push(svg("rect", {x: X(r) - 4.4, width: 8.8, y: base - 56 * Math.sqrt(n / data[k].length), height: 56 * Math.sqrt(n / data[k].length), fill: r > 1 + e || r < 1 - e ? ORANGE : BLUE})); });
    });
    for (const r of [1 - e, 1 + e]) keys.forEach((_, i) => parts.push(svg("line", {x1: X(r), x2: X(r), y1: 34 + 94 * i, y2: 88 + 94 * i, stroke: "currentColor", "stroke-dasharray": "4 4"})));
    parts.push(...[[0.5, "½"], [1, "1"], [2, "2"]].map(([r, t]) => mark(X(r), 298, t, {"text-anchor": "middle"})));
    chart.replaceChildren(...parts);
    buttons.forEach(([k, b]) => b.setAttribute("aria-pressed", k === at));
    said.textContent = `Outside of the range: ${num(out[0], 1)} % of the tokens, ${num(out[1], 1)} % of the geometric means, ${num(out[2], 1)} % of the products.`;
    more.textContent = `Scatter after ${count(+at, "step")}: ${num(scatter(data.token), 2)} for tokens, ${num(scatter(data.mean), 2)} for geometric means, ${num(scatter(data.product), 2)} for products.` + (e === 0.2 && at === "4" ? " Which clip range would cut as many geometric means as 20 % cuts tokens?" : "");
    node.out = out;
  }
  const reset = button("Start again", () => { at = steps[2]; clip.set({min: 1, max: 50, step: 1, value: 20}); render(); });
  const node = frame("Three kinds of ratio", row(el("span", {}, "Steps with the same answers:"), ...buttons.map(b => b[1])), row(clip.node, reset), said, chart, more);
  render();
  return node;
}
