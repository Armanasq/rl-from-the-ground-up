// The interactive parts of chapter 34. All rules are those of scratch.py; nothing is loaded.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a", MOVES = 6, START = -9;

// ------------------------------------------------------------------ 1. six pushes without looking
export function sixPushes() {
  const REAL = 0.9, PUSHES = [2, 1.5, 1, 0.5, 0, -0.5, -1, -1.5, -2];
  let track, stage, tries;                                         // track: the real positions and speeds so far
  const said = el("p", {class: "big", "aria-live": "polite"}), table = el("div"), history = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 215", role: "img", "aria-label": "Position after each move, as promised by the note and as it really was; the numbers are in the table"});
  const selects = [...Array(MOVES)].map((_, i) => el("select", {"aria-label": `Push ${i + 1}`, onchange: () => render()}, ...PUSHES.map(p => el("option", {value: p}, num(p, 1)))));
  const share = slider("The robot keeps this share of its speed", 0.8, 1, 0.05, 1, () => render());
  const next = (s, a, keep) => { const v = keep * s[1] + a; return [s[0] + v, v]; };
  const promise = () => { let s = track[track.length - 1]; const out = [s]; for (let i = track.length - 1; i < MOVES; i++) out.push(s = next(s, +selects[i].value, share.value)); return out; };
  const off = s => Math.abs(s[0]) + Math.abs(s[1]);
  function move(k) { for (let i = 0; i < k && track.length <= MOVES; i++) track.push(next(track[track.length - 1], +selects[track.length - 1].value, REAL)); if (track.length > MOVES) { stage = "over"; tries.push([track.looked ? "looked after every move" : "all at once", share.value, off(track[MOVES])]); } render(); }
  const all = button("Make all moves without looking", () => { track.looked = track.length > 1; move(MOVES); }), one = button("Make one move, then look", () => { track.looked = true; move(1); });
  const again = () => { track = [[START, 0]]; stage = "plan"; render(); };
  function render() {
    const plan = promise(), from = track.length - 1, X = t => 40 + 62 * t, Y = p => 28 + 13 * (3 - Math.max(-10, Math.min(3, p)));
    chart.replaceChildren(line(40, Y(0), 420, Y(0), {"stroke-dasharray": "4 4"}), label(424, Y(0) - 6, "charger", {"text-anchor": "end"}), label(40, 14, "promised", {style: `fill: ${ORANGE}`}), label(120, 14, "real", {style: `fill: ${BLUE}`}),
      ...[0, 1, 2, 3, 4, 5, 6].map(t => label(X(t), 212, t, {"text-anchor": "middle"})), ...[0, -3, -6, -9].map(p => label(32, Y(p) + 5, num(p), {"text-anchor": "end"})),
      svg("polyline", {fill: "none", stroke: ORANGE, "stroke-width": 2, "stroke-dasharray": "6 4", points: plan.map((s, i) => `${X(from + i)},${Y(s[0])}`).join(" ")}), ...plan.map((s, i) => svg("circle", {cx: X(from + i), cy: Y(s[0]), r: 3.5, fill: ORANGE})),
      svg("polyline", {fill: "none", stroke: BLUE, "stroke-width": 3, points: track.map((s, i) => `${X(i)},${Y(s[0])}`).join(" ")}), ...track.map((s, i) => svg("circle", {cx: X(i), cy: Y(s[0]), r: 4.5, fill: BLUE})));
    const end = plan[plan.length - 1], over = stage === "over", miss = track[from];
    said.textContent = over ? `The robot is at ${num(miss[0])} with a speed of ${num(miss[1])}. ${off(miss) <= 0.5 ? "That is good enough to charge." : "The charger needs both within a total of 0.5."}`
      : `${from ? `After ${count(from, "move")} the robot is really at ${num(track[from][0])} with speed ${num(track[from][1])}. ` : ""}Your plan promises position ${num(end[0])} and speed ${num(end[1])} after move 6.`;
    table.replaceChildren(el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["after move", "push", "position", "speed"].map(h => el("th", {}, h)))),
      el("tbody", {}, ...track.map((s, i) => el("tr", {}, el("td", {}, i), el("td", {}, i ? num(+selects[i - 1].value, 1) : ""), el("td", {}, num(s[0], 3)), el("td", {}, num(s[1], 3)))))));
    history.textContent = tries.length ? "Your drives: " + tries.map(([how, keep, miss]) => `${how} with ${num(keep)}: ${num(miss)} off`).join(", ") : "";
    selects.forEach((s, i) => { s.disabled = i < from || over; }); all.disabled = one.disabled = over;
  }
  tries = []; selects.forEach((s, i) => { s.value = "0"; }); again();
  return frame("Game: six pushes to the charger", said, el("div", {class: "cb-controls"}, "Pushes ", ...selects), chart, el("div", {class: "cb-controls"}, share.node), el("div", {class: "cb-controls"}, all, one, button("Back to the start", again)), history, table);
}

// ------------------------------------------------------------------ 2. two pendulums, one of them imagined
export function twoPendulums() {
  let real, guess, t, timer = null, path;
  const swing = ([a, w], pull) => { w = Math.max(-8, Math.min(8, w + 0.05 * pull * Math.sin(a))); return [a + 0.05 * w, w]; };
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const where = el("select", {"aria-label": "Start", onchange: () => start()}, el("option", {value: "top"}, "almost upright"), el("option", {value: "bottom"}, "almost hanging still"));
  const wrong = slider("Error of the model in %", 0, 10, 1, 5, () => start());
  const picture = svg("svg", {viewBox: "0 0 210 210", role: "img", "aria-label": "The real pendulum in blue and the imagined one in orange"}), chart = svg("svg", {viewBox: "0 0 440 210", role: "img", "aria-label": "Difference between the two angles after each step; the last value is given in the text"});
  const step = () => { real = swing(real, 15); guess = swing(guess, 15 * (1 + wrong.value / 100)); t += 1; path.push(Math.abs(real[0] - guess[0])); };
  const stop = () => { clearInterval(timer); timer = null; };
  const play = button("Play", () => { if (timer) { stop(); return render(); } timer = setInterval(() => { if (!picture.isConnected || t >= 60) stop(); else step(); render(); }, 90); render(); });
  const one = button("One step", () => { step(); render(); }), ten = button("10 steps", () => { for (let i = 0; i < 10 && t < 60; i++) step(); render(); });
  function start() { stop(); real = [where.value === "top" ? 0.05 : Math.PI - 0.05, 0]; guess = [...real]; t = 0; path = [0]; render(); }
  const degrees = a => a * 180 / Math.PI;
  function render() {
    const rod = ([a], colour, width) => { const x = 105 + 80 * Math.sin(a), y = 105 - 80 * Math.cos(a); return [line(105, 105, x, y, {stroke: colour, "stroke-width": width}), svg("circle", {cx: x, cy: y, r: 9, fill: colour})]; };
    picture.replaceChildren(svg("circle", {cx: 105, cy: 105, r: 80, fill: "none", stroke: "currentColor", "stroke-opacity": 0.2}), ...rod(real, BLUE, 5), ...rod(guess, ORANGE, 3), label(4, 14, "real", {style: `fill: ${BLUE}`}), label(4, 32, "model", {style: `fill: ${ORANGE}`}));
    const X = i => 40 + 6.3 * i, Y = d => 180 - 150 * Math.min(1, degrees(d) / 20);
    chart.replaceChildren(line(40, 180, 420, 180), line(40, 180, 40, 25), ...[0, 5, 10, 15, 20].map(d => label(34, 185 - 7.5 * d, `${d}°`, {"text-anchor": "end", "font-size": 13})), ...[0, 20, 40, 60].map(d => label(X(d), 197, d, {"text-anchor": "middle", "font-size": 13})), label(420, 209, "steps", {"text-anchor": "end", "font-size": 13}), label(48, 18, "difference of the angles"),
      svg("polyline", {fill: "none", stroke: ORANGE, "stroke-width": 2.5, points: path.map((d, i) => `${X(i)},${Y(d)}`).join(" ")}));
    said.textContent = t === 0 ? "Both pendulums start in the same place. The model has the pull of gravity slightly wrong." : `After ${count(t, "step")} the model is off by ${num(degrees(path[t]), 2)}°.`;
    more.textContent = t >= 20 ? `After 10 steps it was ${num(degrees(path[10]), 2)}°, after 20 steps ${num(degrees(path[20]), 2)}°.` : "";
    play.textContent = timer ? "Pause" : "Play"; play.disabled = one.disabled = ten.disabled = t >= 60;
  }
  start();
  return frame("Two pendulums, one of them imagined", said, el("div", {class: "cb-controls"}, el("label", {}, "Start ", where), wrong.node), el("div", {class: "cb-panels"}, picture, chart), el("div", {class: "cb-controls"}, play, one, ten, button("Start again", start)), more);
}

// ------------------------------------------------------------------ 3. the cross-entropy method on plans of two pushes
export function searchPlans(random = Math.random) {
  const LIMIT = 2, COUNT = 20, KEEP = 5;
  const gauss = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random()), clip = v => Math.max(-LIMIT, Math.min(LIMIT, v));
  const cost = plan => { let p = -3, v = 0, sum = 0; for (let t = 0; t < 4; t++) { const a = plan[t] ?? 0; sum += p * p + v * v + a * a; v = 0.9 * v + a; p += v; } return sum; };      // the cart of the text from -3, with a push price of 1
  const lowest = (() => { const g = [0, 0], h = [[0, 0], [0, 0]], e = [[1, 0], [0, 1]], c0 = cost([0, 0]); for (let i = 0; i < 2; i++) { g[i] = (cost(e[i]) - cost(e[i].map(x => -x))) / 2; for (let j = 0; j < 2; j++) h[i][j] = cost([e[i][0] + e[j][0], e[i][1] + e[j][1]]) - cost(e[i]) - cost(e[j]) + c0; } const d = h[0][0] * h[1][1] - h[0][1] ** 2; return [(-g[0] * h[1][1] + g[1] * h[0][1]) / d, (-g[1] * h[0][0] + g[0] * h[0][1]) / d]; })();
  let mean, spread, plans, good, phase, round, seen, open;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const map = svg("svg", {viewBox: "0 0 330 330", role: "img", "aria-label": "All plans of two pushes, dark where they cost little, with the plans drawn so far; the best cost is given in the text"});
  const next = button("Next: draw 20 plans", () => {
    if (phase === 0) { plans = [...Array(COUNT)].map(() => mean.map((m, i) => clip(m + spread[i] * gauss()))); seen += COUNT; phase = 1; }
    else if (phase === 1) { good = [...plans].sort((a, b) => cost(a) - cost(b)).slice(0, KEEP); phase = 2; }
    else { mean = [0, 1].map(i => good.reduce((s, p) => s + p[i], 0) / KEEP); spread = [0, 1].map(i => Math.sqrt(good.reduce((s, p) => s + (p[i] - mean[i]) ** 2, 0) / KEEP)); plans = []; good = []; round += 1; phase = 0; }
    render();
  });
  const show = button("Show the exact best plan", () => { open = true; render(); });
  const start = () => { mean = [0, 0]; spread = [1, 1]; plans = []; good = []; phase = round = seen = 0; open = false; render(); };
  const X = a => 40 + 70 * (a + 2), Y = b => 290 - 70 * (b + 2), ground = svg("g");
  for (let i = 0; i < 28; i++) for (let j = 0; j < 28; j++) { const a = -2 + (i + 0.5) / 7, b = -2 + (j + 0.5) / 7; ground.append(svg("rect", {x: X(a) - 5.05, y: Y(b) - 5.05, width: 10.1, height: 10.1, fill: BLUE, "fill-opacity": (0.75 * Math.exp(-(cost([a, b]) - cost(lowest)) / 12)).toFixed(3)})); }
  function render() {
    map.replaceChildren(ground, svg("rect", {x: 40, y: 10, width: 280, height: 280, fill: "none", stroke: "currentColor"}), ...[-2, -1, 0, 1, 2].flatMap(v => [label(X(v), 307, num(v), {"text-anchor": "middle", "font-size": 13}), label(34, Y(v) + 5, num(v), {"text-anchor": "end", "font-size": 13})]), label(320, 325, "first push", {"text-anchor": "end", "font-size": 13}), label(44, 24, "second push", {"font-size": 13}),
      svg("ellipse", {cx: X(mean[0]), cy: Y(mean[1]), rx: Math.max(2, 70 * spread[0]), ry: Math.max(2, 70 * spread[1]), fill: "none", stroke: ORANGE, "stroke-width": 2.5}),
      ...plans.map(p => svg("circle", {cx: X(p[0]), cy: Y(p[1]), r: 4.5, fill: good.includes(p) ? ORANGE : "var(--bs-body-bg, white)", stroke: good.length && !good.includes(p) ? GREY : "currentColor", "stroke-width": 1.5})),
      ...(open ? [svg("path", {d: `M${X(lowest[0]) - 8} ${Y(lowest[1])} h16 m-8 -8 v16`, stroke: "#c0392b", "stroke-width": 3})] : []));
    next.textContent = ["Next: draw 20 plans", "Next: keep the best 5", "Next: fit the cloud to them"][phase];
    said.textContent = phase === 1 ? `Round ${round + 1}: 20 plans drawn. The cheapest costs ${num(Math.min(...plans.map(cost)), 1)}.` : phase === 2 ? `Round ${round + 1}: the best 5 cost between ${num(cost(good[0]), 1)} and ${num(cost(good[KEEP - 1]), 1)}.` : round ? `After ${count(round, "round")} and ${seen} plans the middle of the cloud is (${num(mean[0])}, ${num(mean[1])}). This plan costs ${num(cost(mean), 2)}.` : "The robot stands at −3. The orange line shows where most of the first plans will fall.";
    more.textContent = open ? `The exact best plan is (${num(lowest[0])}, ${num(lowest[1])}) and costs ${num(cost(lowest), 2)}.` : "";
    show.disabled = open || !round;
  }
  start();
  const node = frame("Search for a plan of two pushes", said, el("div", {class: "cb-controls"}, next, button("Start again", start), show), map, more);
  node.lowest = lowest;                                            // read by the browser test
  return node;
}
