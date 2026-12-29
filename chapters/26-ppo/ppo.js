// The interactive parts of chapter 26. data/ppo.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a";
const choice = (name, options, onchange) => el("select", {"aria-label": name, onchange}, ...Object.entries(options).map(([value, text]) => el("option", {value}, text)));
const soft = h => { const e = h.map(Math.exp), sum = e.reduce((a, b) => a + b); return e.map(x => x / sum); };

// ------------------------------------------------------------------ 1. twelve tries, again and again
export const TRIES = [                                            // [button, payment], from a policy that chose each button with 1/3
  [[0, 0], [0, 2], [0, 1], [0, 1], [1, 1], [1, 3], [1, 2], [1, 0], [1, 3], [1, 1], [2, 3], [2, 4]],
  [[0, 1], [0, 0], [0, 2], [1, 3], [1, 2], [1, 4], [1, 1], [1, 2], [2, 0], [2, 1], [2, -1], [2, 1]],
  [[0, 3], [0, 2], [0, 3], [0, 1], [1, 0], [1, 1], [1, 2], [2, 1], [2, 0], [2, 1], [2, 2], [2, -1]]];
const TRUE = [1, 2, 0.5], NAMES = ["A", "B", "C"];

export function sameTries() {
  let batch = 0, h, passes;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), list = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 215", role: "img", "aria-label": "Probabilities of the three buttons before and now. The numbers are in the text"});
  const rule = choice("Objective", {ratio: "the forecast", clipped: "the clipped forecast"}, () => start());
  const gains = () => { const t = TRIES[batch], mean = t.reduce((s, [, r]) => s + r, 0) / t.length; return t.map(([b, r]) => [b, r - mean]); };
  const parts = p => gains().map(([b, g]) => {                    // value and slope for the ratio, for every try
    const r = 3 * p[b], cut = Math.min(Math.max(r, 0.8), 1.2);
    return rule.value === "ratio" || r * g <= cut * g ? [r * g, g, b, r] : [cut * g, 0, b, r];
  });
  function pass(n) {
    for (let k = 0; k < n; k++) {
      const p = soft(h), slope = [0, 0, 0];
      for (const [, g, b, r] of parts(p)) for (let j = 0; j < 3; j++) slope[j] += g * r * ((b === j) - p[j]) / 12;
      h = h.map((x, j) => x + 0.5 * slope[j]);
    }
    passes += n;
    render();
  }
  const start = () => { h = [0, 0, 0]; passes = 0; render(); };
  function render() {
    const p = soft(h), all = parts(p), hope = all.reduce((s, [v]) => s + v, 0) / 12, pay = p.reduce((s, x, j) => s + x * TRUE[j], 0), before = 3.5 / 3;
    const cut = all.filter(([, g]) => g === 0).length;
    said.textContent = `${passes} ${passes === 1 ? "pass" : "passes"} over the same 12 tries. The robot now earns ${num(pay)} per press, before it was ${num(before)}.`;
    more.textContent = `The objective promises a gain of ${num(hope)}. The true gain is ${num(pay - before)}.` + (rule.value === "clipped" ? ` ${cut} of the 12 tries have no slope any more.` : "");
    list.textContent = "The tries: " + NAMES.map((name, j) => `${name} paid ${TRIES[batch].filter(([b]) => b === j).map(([, r]) => num(r)).join(", ")}`).join(". ") + ". In truth A pays 1 on average, B 2 and C 0.5.";
    const Y = v => 180 - 155 * v;
    chart.replaceChildren(line(40, 180, 430, 180), line(40, 20, 40, 180), ...[0, 0.5, 1].map(v => label(34, Y(v) + 5, v, {"text-anchor": "end", "font-size": 13})), label(48, 24, "probability", {"font-size": 13}),
      ...p.flatMap((x, j) => [svg("rect", {x: 75 + 120 * j, y: Y(1 / 3), width: 34, height: 180 - Y(1 / 3), fill: GREY, "fill-opacity": 0.6}), svg("rect", {x: 113 + 120 * j, y: Y(x), width: 34, height: 180 - Y(x), fill: BLUE}), label(111 + 120 * j, 200, NAMES[j], {"text-anchor": "middle"}), label(130 + 120 * j, Y(x) - 6, num(x), {"text-anchor": "middle", "font-size": 13})]));
    node.now = {p, hope, pay, cut, passes};                       // read by the browser test
  }
  const node = frame("Game: the same tries again", said, more, chart, list, el("div", {class: "cb-controls"}, button("One pass", () => pass(1)), button("Twenty passes", () => pass(20)), button("Start again", start)),
    el("div", {class: "cb-controls"}, el("label", {}, "Objective ", rule), button("Twelve other tries", () => { batch = (batch + 1) % TRIES.length; start(); })));
  start();
  return node;
}

// ------------------------------------------------------------------ 2. four cases
export function fourCases() {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 250", role: "img", "aria-label": "What one move adds to the objective, against the ratio. The numbers for the chosen ratio are in the text"});
  const ratio = slider("Ratio", 0, 2, 0.05, 1.3, render), gain = choice("Advantage", {1: "+1", "-1": "−1"}, render), clip = slider("Clip range", 0.1, 0.5, 0.1, 0.2, render);
  const at = r => { const g = +gain.value, c = clip.value, cut = Math.min(Math.max(r, 1 - c), 1 + c); return Math.min(r * g, cut * g); };
  function render() {
    if (!node) return;
    const r = ratio.value, g = +gain.value, c = clip.value, value = at(r), up = r > 1 + c + 1e-9, down = r < 1 - c - 1e-9, slope = (g > 0 && up) || (g < 0 && down) ? 0 : g;
    said.textContent = `Ratio ${num(r)}, advantage ${num(g)}: this move adds ${num(value)}, with a slope of ${num(slope)}.`;
    more.textContent = g > 0 ? (up ? "A good move that has already become much likelier. It gets no further push." : down ? "A good move that has become less likely. The slope pushes it back up." : "A good move inside the range. Its probability is pushed up.")
      : (down ? "A bad move that has already become much rarer. It gets no further push." : up ? "A bad move that has become likelier. The slope pushes it back down." : "A bad move inside the range. Its probability is pushed down.");
    const X = x => 50 + 180 * x, low = g > 0 ? 0 : -2, Y = v => 200 - 90 * (v - low), rs = [...Array(41)].map((_, i) => i / 20);
    const path = (f, more) => svg("path", {d: rs.map((x, i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(f(x)).toFixed(1)}`).join(""), fill: "none", ...more});
    chart.replaceChildren(svg("rect", {x: X(1 - c), y: 20, width: 360 * c, height: 180, fill: GREY, "fill-opacity": 0.18}), line(50, 200, 420, 200), line(50, 20, 50, 200), ...[0, 1, 2].map(x => label(X(x), 218, x, {"text-anchor": "middle", "font-size": 13})), ...[0, 1, 2].map(v => label(44, Y(low + v) + 5, num(low + v), {"text-anchor": "end", "font-size": 13})),
      label(420, 240, "ratio new / old", {"text-anchor": "end", "font-size": 13}), path(x => x * g, {stroke: GREY, "stroke-width": 1.5, "stroke-dasharray": "5 4"}), path(at, {stroke: BLUE, "stroke-width": 3}),
      ...(slope ? [line(X(r), Y(value), X(r) + 40 * g, Y(value) - 20, {stroke: ORANGE, style: `stroke:${ORANGE}`, "stroke-width": 3}), svg("circle", {cx: X(r) + 40 * g, cy: Y(value) - 20, r: 4, fill: ORANGE})] : []), svg("circle", {cx: X(r), cy: Y(value), r: 7, fill: BLUE}));
    node.now = {value, slope};                                    // read by the browser test
  }
  const node = frame("One move and its slope", said, more, chart, el("div", {class: "cb-controls"}, ratio.node, el("label", {}, "Advantage ", gain), clip.node));
  render();
  return node;
}

// ------------------------------------------------------------------ 3. a film of the training
export function film(page) {
  let task = "cart", stage = 0, t = 0, timer = null;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 230", role: "img", "aria-label": "The robot at one moment of the run. What happens is described in the text"});
  const tasks = choice("Task", {cart: "the cart", acrobot: "the two arms"}, () => { task = tasks.value; stage = 0; begin(); });
  const stages = el("select", {"aria-label": "Trained for", onchange: () => { stage = stages.selectedIndex; begin(); }});
  const pause = () => { clearInterval(timer); timer = null; play.textContent = "Play"; };
  const play = button("Play", () => {
    if (timer) return pause();
    if (t >= page[task][stage].frames.length - 1) t = 0;
    play.textContent = "Pause";
    timer = setInterval(() => { if (!node.isConnected || t >= page[task][stage].frames.length - 1) return pause(); t++; render(); }, task === "cart" ? 20 : 60);
  });
  function begin() {
    pause(); t = 0;
    stages.replaceChildren(...page[task].map(x => el("option", {}, `${x.moves.toLocaleString("en").replace(",", " ")} moves`)));
    stages.selectedIndex = stage;
    render();
  }
  function render() {
    const {frames, moves, length, ended} = page[task][stage], now = frames[t];
    said.textContent = `After ${moves.toLocaleString("en").replace(",", " ")} moves of training: ` + (task === "cart" ? (ended ? `the pole falls after ${length} moves.` : `the pole is still up after ${length} moves.`) : (ended ? `the hand is above the line after ${length} moves.` : `the hand is not above the line within ${length} moves.`));
    more.textContent = `Move ${t} of ${frames.length - 1}` + (frames.length - 1 < length ? ", the film stops here." : ".");
    if (task === "cart") {
      const [x, angle] = now, X = 220 + 80 * x;
      chart.replaceChildren(line(28, 180, 412, 180), line(28, 170, 28, 190), line(412, 170, 412, 190), svg("rect", {x: X - 28, y: 162, width: 56, height: 18, fill: "currentColor", "fill-opacity": 0.55}), line(X, 162, X + 110 * Math.sin(angle), 162 - 110 * Math.cos(angle), {stroke: ORANGE, style: `stroke:${ORANGE}`, "stroke-width": 7, "stroke-linecap": "round"}));
    } else {
      const [a, b] = now, x = 220 + 48 * Math.sin(a), y = 115 + 48 * Math.cos(a), u = x + 48 * Math.sin(a + b), v = y + 48 * Math.cos(a + b);
      chart.replaceChildren(line(60, 67, 380, 67, {"stroke-dasharray": "6 5"}), line(220, 115, x, y, {stroke: BLUE, style: `stroke:${BLUE}`, "stroke-width": 7, "stroke-linecap": "round"}), line(x, y, u, v, {stroke: ORANGE, style: `stroke:${ORANGE}`, "stroke-width": 7, "stroke-linecap": "round"}), svg("circle", {cx: 220, cy: 115, r: 5, fill: "currentColor"}), svg("circle", {cx: x, cy: y, r: 5, fill: "currentColor"}));
    }
    node.now = {t, frames: frames.length, length, ended};         // read by the browser test
  }
  const node = frame("Film of the training", said, more, chart, el("div", {class: "cb-controls"}, play, button("Next stage", () => { stage = (stage + 1) % page[task].length; begin(); })), el("div", {class: "cb-controls"}, el("label", {}, "Task ", tasks), el("label", {}, "Trained for ", stages)));
  begin();
  return node;
}
