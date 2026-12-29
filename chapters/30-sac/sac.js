// The interactive parts of chapter 30. The flat comes from data/flat.json, written by validate.py. The rest is computed here.
import {drawMap, el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const controls = (...nodes) => el("div", {class: "cb-controls"}, ...nodes);
const normal = random => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
const softMax = (q, alpha) => { const top = Math.max(...q); return top + alpha * Math.log(q.reduce((a, x) => a + Math.exp((x - top) / alpha), 0)); };
const shares = (q, alpha) => { const v = softMax(q, alpha); return q.map(x => Math.exp((x - v) / alpha)); };
const entropy = p => p.reduce((a, x) => a - (x > 0 ? x * Math.log(x) : 0), 0);

// ------------------------------------------------------------------ 1. shares for three doors
export function sharesGame(random = Math.random) {
  let pay, alpha, tries, shown, past = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), sum = el("p", {"aria-live": "polite"}), history = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 150", role: "img", "aria-label": "Your shares for the three doors as bars. The numbers are in the text"});
  const first = slider("Door 1, %", 0, 100, 1, 33, () => { fit(second, first); render(); }), second = slider("Door 2, %", 0, 100, 1, 33, () => { fit(first, second); render(); });
  const fit = (other, moved) => { if (other.value + moved.value > 100) other.set({value: 100 - moved.value}); };
  const mine = () => [first.value / 100, second.value / 100, (100 - first.value - second.value) / 100];
  const worth = p => p.reduce((a, x, i) => a + x * pay[i], 0) + alpha * entropy(p);
  const hand = button("Hand in", () => {
    const lost = softMax(pay, alpha) - worth(mine());
    tries += 1;
    if (lost < 0.02 || tries === 5) { shown = true; past.push(num(lost)); }
    render();
  });
  function start() {
    pay = [3, 2, 1].map(x => x + Math.round(10 * random() - 5) / 10).sort(() => random() - 0.5); alpha = [0.5, 1, 1.5][Math.floor(3 * random())];
    tries = 0; shown = false; first.set({value: 33}); second.set({value: 33});
    render();
  }
  function render() {
    const p = mine(), best = shares(pay, alpha), top = softMax(pay, alpha), lost = top - worth(p), average = p.reduce((a, x, i) => a + x * pay[i], 0);
    said.textContent = shown ? `The best shares are ${best.map(x => num(100 * x, 0) + " %").join(", ")}, worth ${num(top)}. You got ${num(worth(p))}.` : `The doors pay ${pay.map(x => num(x, 1)).join(", ")}. Being unpredictable pays ${num(alpha, 1)} times the entropy.`;
    sum.textContent = `Your shares ${p.map(x => num(100 * x, 0) + " %").join(", ")} bring ${num(average)} from the doors and ${num(alpha, 1)} × ${num(entropy(p))} = ${num(alpha * entropy(p))} for the entropy, together ${num(worth(p))}.` + (tries && !shown ? ` Hand-in ${tries} of 5: you are ${num(lost)} below the best.` : "");
    history.textContent = past.length ? `Distance to the best in your rounds: ${past.join(", ")}.` : "";
    hand.disabled = shown;
    chart.replaceChildren(line(30, 120, 410, 120), ...p.flatMap((x, i) => [svg("rect", {x: 60 + 130 * i, y: 120 - 100 * x, width: 60, height: 100 * x, fill: BLUE}), label(90 + 130 * i, 140, `door ${i + 1} pays ${num(pay[i], 1)}`, {"text-anchor": "middle", "font-size": 14}),
      ...(shown ? [line(52 + 130 * i, 120 - 100 * best[i], 128 + 130 * i, 120 - 100 * best[i], {style: `stroke: ${ORANGE}; stroke-width: 4`})] : [])]));
    node.now = {pay, alpha, best, top};                             // read by the browser test
  }
  const node = frame("Game: three doors and a bonus for being unpredictable", said, sum, chart, controls(first.node, second.node), controls(hand, button("New round", start)), history);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. the flat with a temperature
export function softFlat(page, random = Math.random) {
  const rooms = [..."ABCDEFGH"], moves = Object.keys(page.next.A);
  const map = drawMap(page, "The flat with the soft value of every room and the probability of every move. The numbers for A are in the text");
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), walked = el("p", {"aria-live": "polite"});
  const layer = svg("g"), bot = svg("circle", {r: 13, class: "robot"});
  map.top.append(layer, bot);
  const place = where => { const [x, y] = map.centre[where]; bot.setAttribute("cx", x); bot.setAttribute("cy", y + (rooms.includes(where) ? 0 : 30)); };
  const heat = slider("Temperature", 0.05, 0.75, 0.05, 0.3, solve);
  let policy, timer, runs = [];
  function solve() {
    const alpha = heat.value, V = Object.fromEntries(rooms.map(r => [r, 0])), q = {};
    for (let k = 0, change = 1; k < 5000 && change > 1e-9; k++) {
      change = 0;
      for (const r of rooms) { q[r] = moves.map(m => page.next[r][m].reduce((a, [p, to, pay]) => a + p * (pay + (V[to] ?? 0)), 0)); const v = softMax(q[r], alpha); change = Math.max(change, Math.abs(v - V[r])); V[r] = v; }
    }
    policy = Object.fromEntries(rooms.map(r => [r, shares(q[r], alpha)]));
    const all = Object.fromEntries(rooms.map(r => [r, [0, 0, 0]]));     // reward, entropy and moves of a run from each room
    for (let k = 0; k < 5000; k++) for (const r of rooms) all[r] = [0, 1, 2].map(i => moves.reduce((a, m, j) => a + policy[r][j] * page.next[r][m].reduce((b, [p, to, pay]) => b + p * ((i ? 0 : pay) + (all[to]?.[i] ?? 0)), 0), i === 1 ? entropy(policy[r]) : i === 2 ? 1 : 0));
    const [reward, surprise, length] = all.A;
    said.textContent = `From A a run brings ${num(reward)} in rewards and takes ${num(length, 1)} moves.`;
    more.textContent = `The entropies of its moves add up to ${num(surprise)}. With the temperature the plan is worth ${num(reward)} + ${num(heat.value)} × ${num(surprise)} = ${num(V.A)}. In A the robot goes down with ${num(100 * policy.A[moves.indexOf("down")], 0)} %.`;
    const way = {up: [0, -1], down: [0, 1], left: [-1, 0], right: [1, 0]};
    layer.replaceChildren(...rooms.flatMap(r => { const [x, y] = map.centre[r]; return [label(x + 44, y - 26, num(V[r], 1), {"text-anchor": "end", "font-size": 14}),
      ...moves.map((m, j) => line(x + 15 * way[m][0], y + 15 * way[m][1], x + (15 + 26 * policy[r][j]) * way[m][0], y + (15 + 26 * policy[r][j]) * way[m][1], {style: `stroke: ${BLUE}; stroke-width: 7`, "stroke-opacity": 0.25 + 0.75 * policy[r][j]}))]; }));
    stop(); runs = []; walked.textContent = "Press the button to let the robot walk.";
    node.now = {reward, surprise, length, value: V.A, policy};      // read by the browser test
  }
  const pick = (weights) => { let u = random(), k = 0; while (k < weights.length - 1 && u > weights[k]) { u -= weights[k]; k += 1; } return k; };
  function stop() { clearInterval(timer); timer = undefined; place("A"); go.disabled = false; }
  const go = button("Walk once", () => {
    let room = "A", got = 0, n = 0;
    go.disabled = true; place("A");
    timer = setInterval(() => {
      const m = moves[pick(policy[room])], list = page.next[room][m], [, to, pay] = list[pick(list.map(x => x[0]))];
      got += pay; n += 1; room = to; place(room);
      walked.textContent = `Move ${n}: ${m}. Reward so far ${num(got)}.`;
      if (!rooms.includes(room)) { clearInterval(timer); timer = undefined; go.disabled = false; runs.push(got); walked.textContent = `This run took ${count(n, "move")} and brought ${num(got)}. ${count(runs.length, "run")} so far, ${num(runs.reduce((a, b) => a + b, 0) / runs.length)} on average.`; }
    }, 250);
  });
  const node = frame("The flat with a temperature", said, more, map.root, controls(heat.node), controls(go, button("Start again", () => { heat.set({value: 0.3}); solve(); })), walked);
  solve();
  return node;
}

// ------------------------------------------------------------------ 3. two peaks and a policy with one
export function peaksLab(random = Math.random) {
  const pay = a => Math.exp(-0.5 * ((a + 0.5) / 0.1) ** 2) + 0.9 * Math.exp(-0.5 * ((a - 0.4) / 0.3) ** 2);
  const slope = a => -(a + 0.5) / 0.01 * Math.exp(-0.5 * ((a + 0.5) / 0.1) ** 2) - 0.9 * (a - 0.4) / 0.09 * Math.exp(-0.5 * ((a - 0.4) / 0.3) ** 2);
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 270", role: "img", "aria-label": "What each push pays, the best density and the density of the squashed normal policy. The numbers are in the text"});
  const heat = slider("Temperature", 0.05, 1, 0.05, 0.2, () => { stop(); render(); });
  const from = el("select", {"aria-label": "Start"}, ...[["-0.55", "left"], ["0", "middle"], ["0.5", "right"]].map(([v, t]) => el("option", {value: v}, t)));
  let mean, log, steps, until, timer, drawn = [];
  const grid = Array.from({length: 401}, (_, i) => -1 + i / 200);
  function step() {                                                 // 64 actions, a = tanh(mean + spread * noise), slopes through the action
    let gm = 0, gl = 0; drawn = [];
    const sd = Math.exp(log), alpha = heat.value;
    for (let i = 0; i < 64; i++) {
      const e = normal(random), u = mean + sd * e, a = Math.tanh(u), up = slope(a) * (1 - a * a) - 2 * alpha * a;       // of pay(a) + alpha ln(1 - a^2)
      gm += up / 64; gl += (up * sd * e + alpha) / 64; drawn.push(a);
    }
    mean += 0.02 * gm; log += 0.02 * gl; steps += 1;
  }
  const density = a => { const u = Math.atanh(a), sd = Math.exp(log); return Math.exp(-0.5 * ((u - mean) / sd) ** 2) / sd / Math.sqrt(2 * Math.PI) / (1 - a * a); };
  function render() {
    const alpha = heat.value, sd = Math.exp(log);
    const v = 1 + alpha * Math.log(grid.reduce((a, x, i) => a + (i % 400 ? 1 : 0.5) * Math.exp((pay(x) - 1) / alpha), 0) / 200), best = x => Math.exp((pay(x) - v) / alpha);
    let worth = 0, left = 0;
    for (let i = -600; i <= 600; i++) { const z = i / 100, a = Math.tanh(mean + sd * z), w = Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI) / 100; worth += w * (pay(a) + alpha * (0.5 * z * z + log + 0.5 * Math.log(2 * Math.PI) + 2 * (Math.log(2) - (mean + sd * z) - Math.log1p(Math.exp(-2 * (mean + sd * z)))))); left += a < -0.25 ? w : 0; }
    const bestLeft = grid.reduce((a, x) => a + (x < -0.25 ? best(x) / 200 : 0), 0);
    said.textContent = `After ${count(steps, "step")} the policy is worth ${num(worth)}. The best density is worth ${num(v)}.`;
    more.textContent = `The best density gives the left peak ${num(100 * bestLeft, 0)} % of the pushes, the policy ${num(100 * left, 0)} %. The policy's mean before squashing is ${num(mean)} and its spread ${num(sd)}.`;
    const X = a => 220 + 200 * a, Y = d => 250 - 26 * Math.min(6, d), top = x => 80 - 60 * pay(x);
    const path = (f, color, more = {}) => svg("polyline", {fill: "none", stroke: color, "stroke-width": 2.5, points: grid.slice(1, -1).map(a => `${X(a).toFixed(1)},${f(a).toFixed(1)}`).join(" "), ...more});
    chart.replaceChildren(line(20, 80, 420, 80, {"stroke-opacity": 0.4}), path(top, "currentColor"), label(22, 16, "pay", {"font-size": 14}), line(20, 250, 420, 250), path(x => Y(best(x)), ORANGE), path(x => Y(density(x)), BLUE),
      label(22, 104, "best density", {"font-size": 14, style: `fill:${ORANGE}`}), label(22, 122, "policy", {"font-size": 14, style: `fill:${BLUE}`}), ...drawn.map(a => svg("circle", {cx: X(a), cy: 256, r: 3, fill: BLUE, "fill-opacity": 0.5})), ...[-1, 0, 1].map(a => label(X(a), 269, num(a), {"text-anchor": "middle", "font-size": 13})));
    node.now = {worth, v, bestLeft, left, mean, sd, steps};          // read by the browser test
  }
  function stop() { clearInterval(timer); timer = undefined; run.textContent = "Run"; }
  const run = button("Run", () => { if (timer) return stop(); run.textContent = "Pause"; until = steps + 3000; let then = performance.now(); timer = setInterval(() => { const due = Math.min(until - steps, 200, Math.round((performance.now() - then) / 4)); then = performance.now(); for (let i = 0; i < due; i++) step(); render(); if (steps >= until) stop(); }, 40); });      // 250 steps a second, also where drawing is slow
  function start() { stop(); mean = +from.value; log = -2; steps = 0; drawn = []; render(); }
  from.addEventListener("change", start);
  const node = frame("Two peaks and a policy with one", said, more, chart, controls(heat.node, el("label", {}, "Start ", from)), controls(button("One step", () => { stop(); step(); render(); }), run, button("Start again", () => { heat.set({value: 0.2}); from.value = "-0.55"; start(); })));
  start();
  return node;
}
