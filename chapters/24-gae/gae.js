// The interactive parts of chapter 24. data/gae.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, label as small, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const label = (x, y, text, more = {}) => small(x, y, text, {"font-size": 19, ...more});      // large enough for a phone

// ------------------------------------------------------------------ 1. one run, one dial
export function thankGame(page) {
  const {rows, critics} = page.run, T = rows.length;
  const chart = svg("svg", {viewBox: "0 0 540 330", role: "img", "aria-label": "The credit of each move as a bar. The numbers are in the text below"});
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const critic = el("select", {"aria-label": "Critic"}, ...Object.keys(critics).map(name => el("option", {value: name}, name)));
  const X = v => 325 + 4.8 * v, Y = t => 48 + 46 * t;
  let shown = T, timer;                                              // rows from the end that are already worked out
  const errors = () => rows.map((r, t) => r.reward + (t + 1 < T ? critics[critic.value][t + 1] : 0) - critics[critic.value][t]);
  function render() {
    const e = errors(), g = Array(T), lam = dial.value;
    for (let t = T - 1; t >= 0; t--) g[t] = e[t] + (t + 1 < T ? lam * g[t + 1] : 0);
    chart.replaceChildren(label(8, 20, "move"), label(152, 20, "TD error"), label(X(0) + 4, 20, "credit"), line(X(0), 28, X(0), 312, {"stroke-opacity": 0.5}));
    rows.forEach((r, t) => {
      const y = Y(t), done = t >= T - shown;
      chart.append(label(8, y + 6, `${r.room}, ${r.move}`), label(228, y + 6, num(e[t], 1), {"text-anchor": "end"}));
      if (done) {
        chart.append(svg("rect", {x: Math.min(X(0), X(g[t])), y: y - 10, width: Math.abs(4.8 * g[t]), height: 22, fill: g[t] < 0 ? ORANGE : BLUE}));
        const left = g[t] < 0;
        chart.append(label(X(g[t]) + (left ? -4 : 4), y + 6, num(g[t], 1), {"text-anchor": left ? "end" : "start"}));
      }
      chart.append(line(X(r.truth), y - 15, X(r.truth), y + 17, {"stroke-width": 3, "stroke-dasharray": "4 3"}));
    });
    const t = T - shown;
    if (shown < T) said.textContent = shown === 0 ? "The last move first." : `${rows[t].room}, ${rows[t].move}: ${num(e[t], 1)}` + (shown === 1 ? ", nothing comes after it." : ` + ${num(lam)} × ${num(g[t + 1], 1)} = ${num(g[t], 1)}`);
    else {
      const thanked = rows.filter((r, i) => g[i] > 0).map(r => r.name), last = thanked.length > 1 ? `${thanked.slice(0, -1).join(", ")} and ${thanked.at(-1)}` : thanked[0];
      said.textContent = thanked.length === T ? "Every move is praised." : `Praise for ${last}.`;
    }
    more.textContent = (g[0] > 0 && shown === T ? "The bump into the wall is praised too, because the run ended well. " : "") + "The dashed marks are the exact advantages for a robot that moves at random.";
    node.now = {credit: g, errors: e};                               // read by the browser test
  }
  function play() {
    clearTimeout(timer); shown = 0; render();
    const tick = () => { shown += 1; render(); if (shown < T) timer = setTimeout(tick, 900); };
    timer = setTimeout(tick, 600);
  }
  const whole = () => { clearTimeout(timer); shown = T; render(); };
  const dial = slider("λ", 0, 1, 0.05, 0, whole);
  critic.addEventListener("change", whole);
  const node = frame("Whom to thank", said, more, chart, el("div", {class: "cb-controls"}, dial.node, el("label", {}, "The critic ", critic)),
    el("div", {class: "cb-controls"}, button("From the back, step by step", play), button("Start again", () => { dial.set({value: 0}); critic.selectedIndex = 0; whole(); })));
  render();
  return node;
}

// ------------------------------------------------------------------ 2. error of the slope for every lambda
export function errorDial(page) {
  const {lambdas, knows, stages, table} = page.dial, LOW = 0.01, HIGH = 1000, SIZES = [1, 10, 100, 1000, 10000];
  const chart = svg("svg", {viewBox: "0 0 520 300", role: "img", "aria-label": "Error of the slope for every λ. The numbers are in the text below"});
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const X = lam => 66 + 440 * lam, Y = v => 250 - 230 * Math.log10(Math.min(HIGH, Math.max(LOW, v)) / LOW) / Math.log10(HIGH / LOW);
  const stage = el("select", {"aria-label": "Policy"}, ...stages.map((s, i) => el("option", {value: i}, s ? `after ${s} steps` : "moves at random")));
  const size = el("select", {"aria-label": "Runs"}, ...SIZES.map(n => el("option", {value: n}, `${n} run${n > 1 ? "s" : ""}`)));
  function render() {
    const N = +size.value, rows = table[stage.value][know.value], total = rows.map(([b, n]) => b + n / N), k = at.value, best = total.indexOf(Math.min(...total));
    const path = (f, more) => svg("path", {d: rows.map((r, i) => `${i ? "L" : "M"}${X(lambdas[i])},${Y(f(r))}`).join(""), fill: "none", "stroke-width": 2.5, ...more});
    chart.replaceChildren(line(66, 250, 510, 250), line(66, 15, 66, 250));
    for (const v of [0.01, 0.1, 1, 10, 100, 1000]) chart.append(line(62, Y(v), 66, Y(v)), label(58, Y(v) + 6, String(v), {"text-anchor": "end"}));
    for (const v of [0, 0.5, 1]) chart.append(label(X(v), 273, String(v), {"text-anchor": "middle"}));
    chart.append(label(286, 294, "λ", {"text-anchor": "middle"}),
      path(r => r[0], {stroke: ORANGE}), path(r => r[1] / N, {stroke: BLUE}), path(r => r[0] + r[1] / N, {stroke: "currentColor", "stroke-dasharray": "7 4"}),
      svg("circle", {cx: X(lambdas[k]), cy: Y(total[k]), r: 7, fill: "currentColor"}),
      label(80, 24, "bias", {style: `fill:${ORANGE}`}), label(126, 24, "noise", {style: `fill:${BLUE}`}), label(186, 24, "both (dashed)"));
    said.textContent = `λ = ${lambdas[k]}: ${num(rows[k][0], 3)} from bias + ${num(rows[k][1] / N, 3)} from noise = ${num(total[k], 3)}`;
    more.textContent = k === best ? "No λ of the dial has a smaller error." : `The smallest error is ${num(total[best], 3)}. Can you find it?`;
    node.now = {total, best};                                        // read by the browser test
  }
  const at = slider("position of λ", 0, lambdas.length - 1, 1, 0, () => render());
  const know = slider("what the critic knows", 0, knows.length - 1, 1, 2, () => render());
  const names = (dial, list) => { const out = dial.node.querySelector("output"), show = () => { out.textContent = ` ${list[dial.value]}`; }; dial.node.addEventListener("input", show); show(); return show; };
  const showers = [names(at, lambdas), names(know, knows)];
  for (const s of [stage, size]) s.addEventListener("change", render);
  const node = frame("Where is the best λ", said, more, chart, el("div", {class: "cb-controls"}, at.node, know.node),
    el("div", {class: "cb-controls"}, el("label", {}, "The policy ", stage), el("label", {}, "Slope from ", size), button("Start again", () => { at.set({value: 0}); know.set({value: 2}); stage.value = 0; size.value = 1; showers.forEach(f => f()); render(); })));
  render();
  return node;
}
