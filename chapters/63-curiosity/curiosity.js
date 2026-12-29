// The interactive parts of chapter 63. The rules are those of scratch.py; tests/test_browser_63.py checks both parts against hand-computed numbers.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, label, num} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";

// ------------------------------------------------------------------ 1. a lock with eight doors
export function lockGame(random = Math.random) {
  const DOORS = 8, SIGNS = ["●", "▲"];
  let code, at, presses, tried, over, notes = false, done = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), total = el("p"), memory = el("div"), robot = el("p", {"aria-live": "polite"}), history = el("p");
  const row = svg("svg", {viewBox: "0 0 440 90", role: "img", "aria-label": "Eight doors in a row; the text says in front of which one you are"});
  const press = SIGNS.map((sign, i) => el("button", {class: "big", "aria-label": `button ${i + 1}`, onclick: () => {
    presses++; const here = at; tried[here][i]++;
    if (i !== code[here]) { at = 0; return render(here === 0 ? "Wrong button. You stay at door 1." : `Wrong button at door ${here + 1}. You are back at door 1.`); }
    if (++at === DOORS) { over = true; done.push(presses); return render(`All ${DOORS} doors are open after ${presses} presses.`); }
    render(`Door ${here + 1} opens. You are at door ${at + 1}.`);
  }}, sign));
  const show = button("Show my notes", () => { notes = !notes; render(said.textContent); });
  const blind = button("Let 100 robots press at random", () => {
    let sum = 0, most = 0;
    for (let k = 0; k < 100; k++) { let d = 0, n = 0; while (d < DOORS) { n++; d = random() < 0.5 ? d + 1 : 0; } sum += n; most = Math.max(most, n); }
    robot.textContent = `They needed ${num(sum / 100, 0)} presses on average, and ${most} in the worst case.`;
  });
  function start() { code = [...Array(DOORS)].map(() => Math.floor(random() * 2)); node.code = code; at = 0; presses = 0; tried = code.map(() => [0, 0]); over = false; render(`${DOORS} doors, two buttons each. One opens the door, the other sends you back to the first.`); }
  function render(message) {
    said.textContent = message;
    total.textContent = `${presses} ${presses === 1 ? "press" : "presses"} so far.`;
    press.forEach(b => b.disabled = over);
    show.textContent = notes ? "Hide my notes" : "Show my notes";
    memory.replaceChildren(...(notes ? [el("table", {class: "table"}, el("thead", {}, el("tr", {}, el("th", {}, "door"), ...code.map((_, i) => el("th", {}, i + 1)))), el("tbody", {}, ...SIGNS.map((sign, i) => el("tr", {}, el("td", {}, `${sign} pressed`), ...tried.map(t => el("td", {}, t[i]))))))] : []));
    history.textContent = done.length ? `Your finished locks: ${done.join(", ")} presses.` : "";
    row.replaceChildren(...code.map((_, i) => svg("rect", {x: 12 + 52 * i, y: 12, width: 34, height: 58, class: i < at ? "good" : "cell"})), ...code.map((_, i) => label(29 + 52 * i, 87, i + 1, {"text-anchor": "middle"})), ...(over ? [] : [svg("circle", {cx: 29 + 52 * at, cy: 41, r: 11, class: "robot"})]));
  }
  const node = frame("Game: a lock with eight doors", said, row, el("div", {class: "cb-controls"}, ...press, show), total, memory, el("div", {class: "cb-controls"}, blind, button("New lock", start)), robot, history);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. a robot that pays itself, and a television
export function televisionGame(random = Math.random) {
  const SIZE = 6, N = SIZE * SIZE, SCREEN = 7, DOTS = 16, GAMMA = 0.95, ALPHA = 0.3, EPSILON = 0.05;
  const MOVES = [[-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]];
  let q, room, steps, seen, guess, size, recent, paid;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const kind = el("select", {"aria-label": "Reward for"}, ...[["error", "a wrong prediction"], ["picture", "a rare picture of the camera"], ["room", "a rare room"]].map(([v, t]) => el("option", {value: v}, t)));
  const tv = el("select", {"aria-label": "Television"}, el("option", {value: "on"}, "on"), el("option", {value: "off"}, "off"));
  const map = svg("svg", {viewBox: "0 0 316 316", role: "img", "aria-label": "Thirty-six rooms, dark where the robot was often during the last 1000 steps; the share of the room with the television is given in the text", style: "max-width: 20rem"});
  function step() {
    const values = q[room], best = Math.max(...values), top = values.flatMap((v, a) => v === best ? [a] : []);
    const a = random() < EPSILON ? Math.floor(random() * 5) : top[Math.floor(random() * top.length)], [dr, dc] = MOVES[a], old = room;
    const r = Math.min(SIZE - 1, Math.max(0, Math.floor(old / SIZE) + dr)), c = Math.min(SIZE - 1, Math.max(0, old % SIZE + dc));
    room = r * SIZE + c;
    const dots = [...Array(DOTS)].map(() => tv.value === "on" && room === SCREEN && random() < 0.5 ? 1 : 0);
    let bonus;
    if (kind.value === "error") {                                 // the best prediction of a noisy picture is its average so far
      const about = `${old} ${a}`, g = guess[about] || (guess[about] = {n: 0, room: Array(N).fill(0), dots: Array(DOTS).fill(0)});
      bonus = 0; g.n++;
      for (let i = 0; i < N; i++) { const e = +(i === room) - g.room[i]; bonus += e * e; g.room[i] += e / g.n; }
      for (let i = 0; i < DOTS; i++) { const e = dots[i] - g.dots[i]; bonus += e * e; g.dots[i] += e / g.n; }
    } else { const key = kind.value === "room" ? room : `${room} ${dots.join("")}`; seen[key] = (seen[key] || 0) + 1; bonus = 1 / Math.sqrt(seen[key]); }
    steps++; size += (bonus * bonus - size) / steps;
    q[old][a] += ALPHA * (bonus / Math.sqrt(size + 1e-8) + GAMMA * Math.max(...q[room]) - q[old][a]);
    recent.push(room); paid.push(bonus); if (recent.length > 1000) { recent.shift(); paid.shift(); }
  }
  const go = n => () => { for (let i = 0; i < n; i++) step(); render(); };
  function start() { q = [...Array(N)].map(() => Array(5).fill(1 / (1 - GAMMA))); room = 0; steps = 0; seen = {}; guess = {}; size = 1e-8; recent = []; paid = []; render(); }
  kind.addEventListener("change", start); tv.addEventListener("change", start);
  function render() {
    const visits = Array(N).fill(0); recent.forEach(r => visits[r]++);
    const share = visits[SCREEN] / Math.max(1, recent.length), there = paid.filter((_, i) => recent[i] === SCREEN), mean = there.reduce((a, b) => a + b, 0) / there.length;
    said.textContent = steps === 0 ? "The robot starts in the upper left room. It gets no reward from the world." : `After ${steps} ${steps === 1 ? "step" : "steps"}. Of the last ${recent.length}, ${Math.round(100 * share)} % were spent in front of the screen.`;
    more.textContent = steps === 0 ? "If it had no favourite, it would be there in 1 of 36 steps, which is 3 %." : there.length ? `Its bonus there was ${num(mean)} on average.` : "It was not there lately.";
    map.replaceChildren(...visits.flatMap((v, i) => { const x = 8 + 50 * (i % SIZE), y = 8 + 50 * Math.floor(i / SIZE); return [svg("rect", {x, y, width: 50, height: 50, class: "cell"}), svg("rect", {x: x + 2, y: y + 2, width: 46, height: 46, fill: BLUE, "fill-opacity": Math.min(1, Math.sqrt(v / Math.max(1, recent.length)) * 1.1)})]; }),
      label(8 + 50 * (SCREEN % SIZE) + 25, 8 + 50 + 21, "TV", {"text-anchor": "middle", style: `fill: ${ORANGE}`, "font-weight": 700, "font-size": 17}), svg("circle", {cx: 33 + 50 * (room % SIZE), cy: 40 + 50 * Math.floor(room / SIZE), r: 8, class: "robot"}));
    node.share = share;                                           // read by the browser test
  }
  const node = frame("A curious robot and a television", el("div", {class: "cb-controls"}, el("label", {}, "The robot pays itself for ", kind), el("label", {}, "Television ", tv)), said, map, more, el("div", {class: "cb-controls"}, button("One step", go(1)), button("100 steps", go(100)), button("2000 steps", go(2000)), button("Start again", start)));
  start();
  return node;
}
