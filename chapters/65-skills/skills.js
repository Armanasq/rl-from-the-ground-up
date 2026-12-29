// The interactive parts of chapter 65. data/skills.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, num} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", SIZE = 40, MOVES = [[-1, 0], [1, 0], [0, -1], [0, 1]];
const COLOURS = ["#2f7ab8", "#cc7a29", "#2f8f5b", "#9b59b6", "#b8a100", "#c0392b", "#16a085", "#7f8c8d", "#34495e", "#e67eaf", "#6b8e23", "#8b5a2b", "#5f9ea0", "#d35400", "#483d8b", "#a0a0a0"];

// the house from above: one square for each place
function plan(page, name) {
  const root = svg("svg", {viewBox: `0 0 ${9 * SIZE + 8} ${9 * SIZE + 8}`, role: "img", "aria-label": name}), top = svg("g");
  const at = i => [4 + SIZE * page.places[i][1], 4 + SIZE * page.places[i][0]];
  const cells = page.places.map((_, i) => { const [x, y] = at(i); return svg("rect", {x, y, width: SIZE, height: SIZE, fill: BLUE, "fill-opacity": 0, stroke: "currentColor", "stroke-opacity": 0.35}); });
  root.append(...cells, top);
  return {root, top, cells, at, middle: i => at(i).map(v => v + SIZE / 2)};
}
const goalMark = (map, i) => { const [x, y] = map.at(i); return svg("rect", {x: x + 4, y: y + 4, width: SIZE - 8, height: SIZE - 8, fill: "none", stroke: ORANGE, "stroke-width": 4}); };

// ------------------------------------------------------------------ 1. drive with moves or with plans
export function driveGame(page) {
  const index = Object.fromEntries(page.places.map((p, i) => [p.join(), i])), doorNames = ["top door", "left door", "right door", "bottom door"], doors = page.doors.map(d => index[d.join()]);
  const GOALS = [[index["6,4"], "the bottom door", 13], [index["8,8"], "the bottom right corner", 21]];
  let at, goal, moves, choices, stage, done, busy;
  const map = plan(page, "The house with four rooms, the robot as a dot and the goal as a square"), dot = svg("circle", {r: 11, class: "robot"}), mark = svg("g");
  map.top.append(mark, dot);
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const arrows = ["Up", "Down", "Left", "Right"].map((text, k) => button(text, () => { choices += 1; step(k); render(); }));
  const go = doorNames.map((text, k) => button(`Go to the ${text}`, () => run(page.plans.find(p => p.door === doors[k] && p.inside.includes(at)))));
  function step(k) {
    const x = Math.random(), turn = x < 0.8 ? k : (k < 2 ? [2, 3] : [0, 1])[x < 0.9 ? 0 : 1], [r, c] = page.places[at];
    at = index[[r + MOVES[turn][0], c + MOVES[turn][1]].join()] ?? at;
    moves += 1;
    if (at === goal) finish();
  }
  function run(p) {
    choices += 1; busy = true;
    const timer = setInterval(() => {
      if (!node.isConnected || !p.inside.includes(at) || at === goal || done) { clearInterval(timer); busy = false; return render(); }
      step(p.moves[at]);
      render();
    }, 90);
    render();
  }
  function finish() {
    done = true;
    said.textContent = `There after ${count(moves, "move")} and ${count(choices, "choice")}.`;
    more.textContent = `The best plan needs about ${GOALS[stage][2]} moves on average. ` + (stage === 0 ? "With plans, two choices are enough for this goal. Now try the next one." : "No door is near this goal. After the last door only single moves help.");
  }
  function begin(k) { stage = k; [goal] = GOALS[k]; at = index["0,0"]; moves = choices = 0; done = busy = false; mark.replaceChildren(goalMark(map, goal)); said.textContent = `Bring the robot to ${GOALS[k][1]}.`; more.textContent = "A move slips to a side in 2 of 10 cases. A button for a door runs a whole plan."; render(); }
  function render() {
    const [x, y] = map.middle(at);
    dot.setAttribute("cx", x); dot.setAttribute("cy", y);
    for (const b of arrows) b.disabled = done || busy;
    go.forEach((b, k) => { b.disabled = done || busy || !page.plans.some(p => p.door === doors[k] && p.inside.includes(at)); });
    if (!done && moves) said.textContent = `${count(moves, "move")}, ${count(choices, "choice")}.`;
    next.disabled = !done || stage === 1;
  }
  const next = button("Next goal", () => begin(1));
  const node = frame("Game: moves or plans", said, map.root, el("div", {class: "cb-controls"}, ...arrows), el("div", {class: "cb-controls"}, ...go), more, el("div", {class: "cb-controls"}, next, button("Start again", () => { if (!busy) begin(0); })));
  begin(0);
  return node;
}

// ------------------------------------------------------------------ 2. how far a sweep sees
export function sweepWalk(page) {
  let k = 0;
  const names = {steps: "single moves", both: "moves and plans", plans: "plans only"}, goals = {door: "the bottom door", corner: "the bottom right corner"};
  const choose = el("select", {"aria-label": "Choices"}, ...Object.entries(names).map(([a, b]) => el("option", {value: a}, b))), where = el("select", {"aria-label": "Goal"}, ...Object.entries(goals).map(([a, b]) => el("option", {value: a}, b)));
  const map = plan(page, "The house, darker where the value is higher; the value of the start is given in the text"), said = el("p", {class: "big", "aria-live": "polite"}), more = el("p");
  const start = page.places.findIndex(p => p.join() === "0,0"), goalAt = {door: page.places.findIndex(p => p.join() === "6,4"), corner: page.places.findIndex(p => p.join() === "8,8")};
  function render() {
    const rows = page.sweeps[`${where.value} ${choose.value}`], v = k ? rows[Math.min(k, rows.length) - 1] : page.places.map((_, i) => +(i === goalAt[where.value]));
    map.cells.forEach((c, i) => c.setAttribute("fill-opacity", (0.85 * v[i]).toFixed(3)));
    map.top.replaceChildren(goalMark(map, goalAt[where.value]), ...page.places.map((_, i) => { const [x, y] = map.middle(i); return label(x, y + 4, v[i] >= 0.005 ? v[i].toFixed(2).replace(/^0/, "") : "", {"text-anchor": "middle", "font-size": 12}); }));
    said.textContent = `After ${count(k, "sweep")} the start is worth ${num(v[start])}.`;
    more.textContent = `The best possible value is ${num(page.best[where.value])}. Places with a value of 0.01 or more: ${v.filter(x => x >= 0.005).length} of 68.`;
  }
  const reset = () => { k = 0; render(); };
  choose.addEventListener("change", reset); where.addEventListener("change", reset);
  const node = frame("How far a sweep sees", el("div", {class: "cb-controls"}, el("label", {}, "Choices: ", choose), el("label", {}, "Goal: ", where)), said, map.root, more,
    el("div", {class: "cb-controls"}, button("One sweep", () => { k = Math.min(40, k + 1); render(); }), button("Ten sweeps", () => { k = Math.min(40, k + 10); render(); }), button("Start again", reset)));
  render();
  return node;
}

// ------------------------------------------------------------------ 3. skills that can be told apart
export function skillWalk(page) {
  let k = 0, timer = null;
  const choose = el("select", {"aria-label": "Skills"}, ...Object.keys(page.skills).map(n => el("option", {value: n}, n)));
  choose.value = "4";
  const map = plan(page, "The house; every place shows the number of the skill that is most likely there, darker when it is more certain"), said = el("p", {class: "big", "aria-live": "off"}), more = el("p");
  function render() {
    const rounds = page.skills[choose.value], {info, share} = rounds[k], owned = new Set();
    map.top.replaceChildren(...share.map((q, i) => {
      const z = q.indexOf(Math.max(...q)), [x, y] = map.middle(i);
      owned.add(z);
      map.cells[i].setAttribute("fill", COLOURS[z]); map.cells[i].setAttribute("fill-opacity", (0.75 * (q[z] - 1 / q.length) / (1 - 1 / q.length)).toFixed(3));
      return label(x, y + 5, z + 1, {"text-anchor": "middle", "font-size": 14});
    }), goalMark(map, page.places.findIndex(p => p.join() === "2,4")));
    said.textContent = `Round ${k}: a place tells ${num(info)} nats about the skill.`;
    more.textContent = `With ${choose.value} skills at most ${num(Math.log(+choose.value))} are possible. ${owned.size} skills are the most likely one somewhere. The square is the start.`;
  }
  const last = () => page.skills[choose.value].length - 1, pause = () => { clearInterval(timer); timer = null; play.textContent = "Play"; };
  const play = button("Play", () => {
    if (timer) return pause();
    if (k >= last()) k = 0;
    play.textContent = "Pause";
    timer = setInterval(() => { if (!node.isConnected || k >= last()) return pause(); k += 1; render(); }, 700);
  });
  choose.addEventListener("change", () => { pause(); k = 0; render(); });
  const node = frame("Skills without a reward", el("div", {class: "cb-controls"}, el("label", {}, "Number of skills: ", choose)), said, map.root, more,
    el("div", {class: "cb-controls"}, play, button("One round", () => { pause(); k = Math.min(last(), k + 1); render(); }), button("Start again", () => { pause(); k = 0; render(); })));
  render();
  return node;
}
