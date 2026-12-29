// The interactive parts of chapter 66. data/together.json is written by validate.py.
import {el, frame, signed, svg} from "../00-the-problem/world.js"
import {button, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", ROUNDS = 20, DOOR = ["left", "right"];

// ------------------------------------------------------------------ 1. two doors and a cat
export function catGame(page, random = Math.random) {
  const {pays, left, rate} = page.cat, cats = [["The cat that watches", true], ["The cat with a coin", false]];
  let watches = true, habit, total, moves, told, finished = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), score = el("p", {"aria-live": "polite"}), list = el("p"), told_ = el("p", {"aria-live": "polite"});
  const root = svg("svg", {viewBox: "0 0 440 170", role: "img", "aria-label": "Two doors with the robot and the cat of the last round; the message says the same in words"});
  const pick = cats.map(([text, on]) => button(text, () => { watches = on; start(); }));
  const doors = DOOR.map((name, i) => button(`Go ${name}`, () => go(i)));
  const show = button("Show me what the cat does", () => { told = true; render(); });
  function draw(mine, cat) {
    root.replaceChildren(...[0, 1].flatMap(i => [svg("rect", {x: 60 + 190 * i, y: 28, width: 130, height: 120, class: mine === undefined ? "cell" : mine === i ? (cat === i ? "bad" : "good") : "cell"}), label(125 + 190 * i, 20, `${DOOR[i]}, pays ${signed(pays[i][1 - i])}`, {"text-anchor": "middle"})]),
      ...(mine === undefined ? [] : [svg("circle", {cx: 100 + 190 * mine, cy: 96, r: 17, fill: BLUE}), label(100 + 190 * mine, 136, "robot", {"text-anchor": "middle"}), svg("path", {d: "M-16 14 V-14 L-7 -5 H7 L16 -14 V14 Z", fill: ORANGE, transform: `translate(${152 + 190 * cat} 96)`}), label(152 + 190 * cat, 136, "cat", {"text-anchor": "middle"})]));
  }
  function go(mine) {
    const cat = watches ? (habit >= 0.4 ? 0 : 1) : random() < left ? 0 : 1, pay = pays[mine][cat];
    habit += rate * ((mine === 0) - habit);
    total += pay; moves.push(signed(pay));
    draw(mine, cat);
    said.textContent = `You go ${DOOR[mine]}, the cat sits ${DOOR[cat]}. ${mine === cat ? "Caught" : "Through"}, ${signed(pay)}.`;
    if (moves.length === ROUNDS) finished.push(`${signed(total)} against ${watches ? "the cat that watches" : "the coin"}`);
    render();
  }
  function render() {
    const over = moves.length === ROUNDS;
    score.textContent = over ? `${ROUNDS} rounds are over. Your total is ${signed(total)}, an average of ${num(total / ROUNDS)} per round.` : `Round ${moves.length + 1} of ${ROUNDS}, total so far ${signed(total)}.`;
    list.textContent = finished.length ? `Finished games: ${finished.join(", ")}.` : "";
    doors.forEach(b => b.disabled = over);
    pick.forEach((b, i) => b.setAttribute("aria-pressed", watches === cats[i][1]));
    show.disabled = told || moves.length < 10;
    told_.textContent = !told ? "" : watches ? `It keeps an average of your doors in which the last one counts half. If left has at least 40 % in it, it sits left. Right now left has ${num(100 * habit, 0)} %. Whoever takes turns, right door first, gets +30 in 20 rounds, and more is not possible.`
      : "It sits left with a chance of 60 %, whatever you do. Then left brings 0.4 × 2 − 0.6 = 0.2 on average and right 0.6 − 0.4 = 0.2. No plan has an average above 0.2, which is +4 in 20 rounds. The rest is luck.";
  }
  function start() { habit = 0.5; total = 0; moves = []; told = false; draw(); said.textContent = "Choose a door. The cat chooses at the same time."; render(); }
  const node = frame("Game: two doors and a cat", el("div", {class: "cb-controls"}, ...pick), said, root, el("div", {class: "cb-controls"}, ...doors), score, el("div", {class: "cb-controls"}, show, button("Start again", start)), told_, list);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. two learners in the square of their plans
export function duelWalk(page) {
  const names = [["0.1", "both climb, step 0.1"], ["0.3", "both climb, step 0.3"], ["1", "both climb, step 1"], ["0.3 ahead", "both look ahead, step 0.3"]];
  let t = 0, timer = null;
  const choose = el("select", {"aria-label": "Learners"}, ...names.map(([k, v]) => el("option", {value: k}, v)));
  const said = el("p", {class: "big", "aria-live": "off"}), more = el("p");
  const X = p => 60 + 300 * p, Y = p => 316 - 300 * p;
  const root = svg("svg", {viewBox: "0 0 400 368", role: "img", "aria-label": "The chance that the robot goes left against the chance that the cat sits left, with the path of the last rounds and the average of all rounds; both are given in the text"});
  function render() {
    const {plans, means, gaps} = page.paths[choose.value], tail = plans.slice(Math.max(0, t - 80), t + 1), at = ([a, b]) => `${X(a).toFixed(1)},${Y(b).toFixed(1)}`;
    root.replaceChildren(svg("rect", {x: 60, y: 16, width: 300, height: 300, class: "cell"}), ...[0, 0.5, 1].flatMap(v => [label(X(v), 334, v, {"text-anchor": "middle"}), label(52, Y(v) + 5, v, {"text-anchor": "end"})]),
      label(360, 358, "robot goes left", {"text-anchor": "end"}), svg("text", {transform: "translate(18 16) rotate(-90)", "text-anchor": "end", "font-size": 15}, "cat sits left"),
      line(X(0.4) - 8, Y(0.6), X(0.4) + 8, Y(0.6), {"stroke-width": 2}), line(X(0.4), Y(0.6) - 8, X(0.4), Y(0.6) + 8, {"stroke-width": 2}),
      svg("polyline", {points: tail.map(at).join(" "), fill: "none", stroke: BLUE, "stroke-width": 1.5, "stroke-opacity": .6}),
      svg("circle", {cx: X(means[t][0]), cy: Y(means[t][1]), r: 6, fill: ORANGE}), svg("circle", {cx: X(plans[t][0]), cy: Y(plans[t][1]), r: 7, fill: BLUE}));
    said.textContent = `Round ${t}: robot left ${num(plans[t][0])}, cat left ${num(plans[t][1])}. Best answers would win ${num(gaps[t][0])} more.`;
    more.textContent = `Average of all rounds, the orange dot: robot left ${num(means[t][0])}, cat left ${num(means[t][1])}. Best answers would win ${num(gaps[t][1])} more. The cross is the solution, 0.4 and 0.6.`;
  }
  const pause = () => { clearInterval(timer); timer = null; play.textContent = "Play"; };
  const play = button("Play", () => {
    if (timer) return pause();
    if (t >= 400) t = 0;
    play.textContent = "Pause";
    timer = setInterval(() => { if (!node.isConnected || t >= 400) return pause(); t += 1; render(); }, 60);
  });
  choose.addEventListener("change", () => { pause(); t = 0; render(); });
  const node = frame("Two learners, one square", el("div", {class: "cb-controls"}, el("label", {}, "Learners: ", choose)), said, root, more,
    el("div", {class: "cb-controls"}, play, button("One round", () => { pause(); t = Math.min(400, t + 1); render(); }), button("To round 400", () => { pause(); t = 400; render(); }), button("Start again", () => { pause(); t = 0; render(); })));
  render();
  return node;
}

// ------------------------------------------------------------------ 3. three tables that are nearly the same
export function liftTables(page) {
  const jobs = ["lift", "sweep", "dust"], kinds = {sum: "Best sum", rising: "Best rising table", qmix: "What QMIX learns"};
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), panels = el("div", {class: "cb-panels"});
  const pay = slider("Pay for lifting together", 2, 20, 2, 8, () => render());
  const table = (title, values, marked, note) => el("div", {}, el("strong", {}, title), el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["", ...jobs].map(t => el("th", {}, t)))),
    el("tbody", {}, ...values.map((row, i) => el("tr", {}, el("th", {}, jobs[i]), ...row.map((v, j) => el("td", {}, marked(i, j) ? el("strong", {}, num(v, 1)) : num(v, 1))))))), el("p", {}, note));
  function render() {
    const a = pay.value, now = page.lift[a], real = [[a, -12, -12], [-12, 0, 0], [-12, 0, 0]];
    const lifts = k => now[k][0][0] > now[k][1][1] + 1e-6, level = k => Math.abs(now[k][0][0] - now[k][1][1]) <= 1e-6;
    panels.replaceChildren(table("Real pay", real, i => false, "Both robots get this pay"),
      ...Object.entries(kinds).map(([k, title], n) => table(title, now[k], (i, j) => level(k) || (lifts(k) ? i + j === 0 : i * j > 0), `Squared error ${num(now.errors[n], 0)}. ${level(k) ? "All numbers are equal, so the table says nothing" : `The largest number says ${lifts(k) ? "lift" : "do not lift"}`}`)));
    const words = ["sum", "rising", "qmix"].filter(lifts).map(k => kinds[k].toLowerCase().replace("what qmix learns", "QMIX"));
    said.textContent = words.length ? `At a pay of ${a}, the robots lift with: ${words.join(", ")}.` : `At a pay of ${a}, no method makes the robots lift.`;
    more.textContent = `${Math.round(100 * now.share)} of 100 learners with QMIX lifted. The table shows the one with the middle error.`;
  }
  render();
  return frame("One pay table, three descriptions", el("div", {class: "cb-controls"}, pay.node), said, panels, more);
}
