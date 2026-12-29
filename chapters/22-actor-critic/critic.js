// The interactive parts of chapter 22. data/critic.json is written by validate.py.
import {drawMap, el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", ENDS = {s: "the socket", x: "the stairs", c: "the charger"};

// ------------------------------------------------------------------ 1. praise or blame
export function judgeGame(page, random = Math.random) {
  const rooms = [..."ABCDEFGH"], moves = Object.keys(page.next.A), v = Object.fromEntries(rooms.map((r, i) => [r, page.v[i]]));
  const map = drawMap(page, "The flat with the value of every room for a robot that moves at random. The numbers of the present move are in the text");
  for (const r of rooms) { const [x, y] = map.centre[r]; map.top.append(label(x, y + 34, num(v[r], 1), {"text-anchor": "middle", "font-size": 15})); }
  const bot = svg("circle", {r: 13, class: "robot"});
  map.top.append(bot);
  const said = el("p", {class: "big", "aria-live": "polite"}), sum = el("p", {"aria-live": "polite"});
  let now, round, right, answered;
  const land = (room, move) => { let u = random(), k = 0; const list = page.next[room][move]; while (k < list.length - 1 && u > list[k][0]) { u -= list[k][0]; k += 1; } return list[k]; };
  const error = (room, [, to, reward]) => reward + (v[to] ?? 0) - v[room];
  const place = where => { const [x, y] = map.centre[where]; bot.setAttribute("cx", x); bot.setAttribute("cy", y + (where in v ? -4 : 30)); };
  function next() {
    round += 1; answered = false;
    const room = rooms[Math.floor(random() * 8)], move = moves[Math.floor(random() * 4)], got = land(room, move), [, to, reward] = got;
    now = {room, move, got};
    place(to);
    said.textContent = `Move ${round} of 8. In ${room} the robot chose ${move} and ` + (to === room ? "is still there" : `is now in ${ENDS[to] ?? to}`) + `. It got ${num(reward)}. Praise or blame?`;
    sum.textContent = `${room} is worth ${num(v[room])}` + (to in v ? `, ${to} is worth ${num(v[to])}.` : ", and after an end nothing more comes.");
    buttons();
  }
  function answer(praise) {
    const d = error(now.room, now.got), [, to, reward] = now.got, good = d > 0;
    answered = true; right += praise === good;
    said.textContent = `${praise === good ? "Yes" : "No"}, ${good ? "praise" : "blame"}. The move went ${num(Math.abs(d))} ${good ? "better" : "worse"} than expected.`;
    sum.textContent = `${num(reward)} for the move, plus ${num(v[to] ?? 0)} for what is still to come, minus ${num(v[now.room])} that was expected, is ${num(d)}.` + (round === 8 ? ` You had ${right} of 8 right.` : "");
    buttons();
  }
  function repeat() {
    let total = 0;
    for (let k = 0; k < 10000; k++) total += error(now.room, land(now.room, now.move));
    const i = rooms.indexOf(now.room), j = moves.indexOf(now.move);
    sum.textContent = `${now.move} in ${now.room}, 10 000 times: ${num(total / 10000)} on average. The advantage of this move, computed from the equations of chapter 07, is ${num(page.q[i][j] - page.v[i])}.`;
    node.advantage = page.q[i][j] - page.v[i];                       // read by the browser test
  }
  const yes = button("Praise", () => answer(true)), no = button("Blame", () => answer(false)), more = button("Next move", next), many = button("Repeat this move 10 000 times", repeat);
  const buttons = () => { yes.disabled = no.disabled = answered; more.disabled = !answered || round === 8; many.disabled = !answered; };
  const start = () => { round = 0; right = 0; next(); };
  const node = frame("Game: praise or blame", said, sum, map.root, el("div", {class: "cb-controls"}, yes, no, more), el("div", {class: "cb-controls"}, many, button("Start again", start)));
  node.error = () => error(now.room, now.got);                       // read by the browser test
  start();
  return node;
}

// ------------------------------------------------------------------ 2. how good must the critic be
export function twoErrors(page) {
  const stage = el("select", {"aria-label": "Policy"}, ...Object.entries({0: "the even policy", 100: "after 100 exact steps", 300: "after 300 exact steps"}).map(([v, t]) => el("option", {value: v}, t)));
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 250", role: "img", "aria-label": "Error of the two slopes against the number of runs per step, on logarithmic scales. The numbers for the chosen setting are in the text"});
  const know = slider("Critic knows", 0, 1, 0.05, 0.5, render), size = slider("Runs per step", 0, 4, 0.1, 1, render);
  size.node.lastChild.textContent = "";
  const say = x => x >= 100 ? String(Math.round(x)) : x >= 1 ? num(x, 1) : num(x, 2 + (x < 0.095));
  function render() {
    const [bias, noise, back, cosine] = page.stages[stage.value][Math.round(know.value * 20)], N = Math.round(10 ** size.value);
    const one = n => bias + noise / n, whole = n => back / n, even = bias > 1e-9 ? (back - noise) / bias : Infinity;
    size.node.lastChild.textContent = ` ${N}`;
    said.textContent = `With ${count(N, "run")} the critic's slope has an error of ${say(one(N))}, and the slope from returns ${say(whole(N))}.`;
    more.textContent = `1 means as large as the slope itself. The critic's part consists of ${say(bias)} that stays and ${say(noise / N)} that more runs remove. ` + (even === Infinity ? "A perfect critic is ahead for every number of runs." : `The returns take the lead after ${count(Math.round(even), "run")}. The critic's slope points ${cosine > 0.9 ? "almost the right way" : cosine > 0.6 ? "roughly the right way" : "far off"}, with a cosine of ${num(cosine)}.`);
    const X = n => 60 + 90 * Math.log10(n), Y = e => 200 - 38 * (Math.log10(Math.max(1e-3, Math.min(1e3, e))) + 2), at = [...Array(41)].map((_, i) => 10 ** (i / 10));
    const path = (f, color) => svg("path", {d: at.filter(n => f(n) >= 1e-2).map((n, i) => `${i ? "L" : "M"}${X(n).toFixed(1)} ${Y(f(n)).toFixed(1)}`).join(""), fill: "none", stroke: color, "stroke-width": 2.5});
    chart.replaceChildren(line(60, 200, 420, 200), line(60, 10, 60, 200), ...[1, 10, 100, 1000, 10000].map(n => label(X(n), 218, n, {"text-anchor": "middle", "font-size": 13})), ...[0.01, 1, 100].map(e => label(54, Y(e) + 5, e, {"text-anchor": "end", "font-size": 13})),
      line(60, Y(1), 420, Y(1), {"stroke-opacity": 0.3}), label(420, 240, "runs per step", {"text-anchor": "end", "font-size": 13}), label(66, 18, "error", {"font-size": 13}), path(whole, ORANGE), path(one, BLUE),
      ...(even < 1e4 ? [line(X(even), 200, X(even), Y(whole(even)), {"stroke-dasharray": "4 4", "stroke-opacity": 0.6})] : []),
      ...[[one, BLUE], [whole, ORANGE]].map(([f, color]) => svg("circle", {cx: X(N), cy: Y(Math.max(0.01, f(N))), r: 6, fill: color})),
      label(300, 34, "from returns", {style: `fill:${ORANGE}`, "font-size": 13}), label(300, 52, "from the critic", {style: `fill:${BLUE}`, "font-size": 13}));
    node.now = {bias, noise, back, even};                            // read by the browser test
  }
  stage.addEventListener("change", render);
  const node = frame("How good must the critic be", said, more, chart, el("div", {class: "cb-controls"}, know.node, size.node), el("div", {class: "cb-controls"}, el("label", {}, "Policy ", stage), button("Start again", () => { stage.value = 0; know.set({value: 0.5}); size.set({value: 1}); render(); })));
  render();
  return node;
}
