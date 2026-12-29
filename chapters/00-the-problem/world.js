// The interactive parts of chapter 00. The rules come from data/world.json, written by scratch.py and checked by validate.py.
const NS = "http://www.w3.org/2000/svg";
const ARROW = {up: "↑", down: "↓", left: "←", right: "→"};
const TURN = {up: 0, right: 90, down: 180, left: 270};
const END = {s: ["socket", "+3"], x: ["stairs", "−10"], c: ["charger", "+10"]};
const BEST = ["down", "down", "right", "right", "right"];        // validate.py searches every route: none brings more
export const signed = v => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v);

export function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attributes)) k.startsWith("on") ? node.addEventListener(k.slice(2), v) : node.setAttribute(k, v);
  node.append(...children);
  return node;
}

export function svg(tag, attributes = {}, text) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attributes)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

// The frame, the buttons and the panels are styled by Coursebook (.cb-interactive, .cb-controls, .cb-panels).
const STYLE = `
.gridworld .big { font-size: 1.6rem; }
.gridworld svg { width: 100%; height: auto; max-width: 30rem; display: block; }
.gridworld svg text { fill: currentColor; font-family: inherit; }
.gridworld .cell { fill: transparent; stroke: currentColor; }
.gridworld .unknown rect { fill: none; stroke: currentColor; stroke-opacity: .45; stroke-dasharray: 5 6; }
.gridworld .unknown text { opacity: .6; }
.gridworld .wall { fill: currentColor; opacity: .35; }
.gridworld .good { fill: #2f8f5b; fill-opacity: .28; stroke: currentColor; }
.gridworld .bad { fill: #c0392b; fill-opacity: .28; stroke: currentColor; }
.gridworld .robot { fill: #2f7ab8; stroke: #ffffff; stroke-width: 2; }
.gridworld .path { fill: none; stroke: #2f7ab8; stroke-width: 5; stroke-opacity: .55; stroke-linejoin: round; stroke-linecap: round; }
.gridworld .turn { cursor: pointer; }
.gridworld .turn:focus-visible { outline: 3px solid var(--cb-accent); outline-offset: -3px; }
.gridworld p { margin: .4rem 0; }
@media (prefers-reduced-motion: no-preference) { .gridworld .robot { transition: transform .35s; } }`;

export const frame = (label, ...children) => el("div", {class: "cb-interactive gridworld", role: "group", "aria-label": label}, el("style", {}, STYLE), ...children);

// The map. Cells are 100 units wide; `centre` gives the middle of a room or of an end.
export function drawMap(world, label) {
  const root = svg("svg", {viewBox: "0 0 408 308", role: "img", "aria-label": label});
  const centre = {}, cells = {};
  const ground = svg("g"), top = svg("g");
  world.map.forEach((row, r) => [...row].forEach((name, c) => {
    const [x, y] = [4 + 100 * c, 4 + 100 * r];
    centre[name] = [x + 50, y + 50];
    const kind = name === "#" ? "wall" : name === "x" ? "bad" : END[name] ? "good" : "cell";
    const cell = cells[name] = svg("g");
    ground.append(cell);
    cell.append(svg("rect", {x, y, width: 100, height: 100, class: kind}));
    if (END[name]) {
      cell.append(svg("text", {x: x + 50, y: y + 32, "text-anchor": "middle", "font-size": 19}, END[name][0]));
      cell.append(svg("text", {x: x + 50, y: y + 56, "text-anchor": "middle", "font-size": 22}, END[name][1]));
    } else if (name !== "#") cell.append(svg("text", {x: x + 9, y: y + 24, "font-size": 20}, name));
  }));
  root.append(ground, top);
  return {root, centre, cells, top};
}

// Points of a route; it stops short of an end so that the end's label stays readable.
export const route = (centre, rooms) => rooms.map(n => `${centre[n][0] - (END[n] ? 42 : 0)},${centre[n][1]}`).join(" ");

function robot(centre, room) {
  const node = svg("circle", {r: 15, cx: 0, cy: 0, class: "robot"});
  node.moveTo = name => node.style.transform = `translate(${centre[name][0]}px, ${centre[name][1] + (END[name] ? 30 : 0)}px)`;   // below the label of an end
  node.moveTo(room);
  return node;
}

// ------------------------------------------------------------------ 1. the reader is the agent
export function blindGame(world, random = Math.random) {
  const signs = ["●", "▲", "■", "◆"];
  const shuffled = world.moves.map(v => [random(), v]).sort((a, b) => a[0] - b[0]).map(v => v[1]);
  const meaning = Object.fromEntries(signs.map((s, i) => [s, shuffled[i]]));

  let room = "A", sum = 0, attempt = 1, over = false;
  const totals = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), score = el("p"), history = el("p"), answer = el("p", {"aria-live": "polite"});
  const map = drawMap(world, "The part of the map you have seen; the messages say the same in words"), path = svg("polyline", {class: "path"}), bot = robot(map.centre, room);
  const unknown = {};
  for (const [name, cell] of Object.entries(map.cells)) {
    const [x, y] = map.centre[name];
    cell.style.visibility = "hidden";
    unknown[name] = svg("g", {class: "unknown"});
    unknown[name].append(svg("rect", {x: x - 50, y: y - 50, width: 100, height: 100}), svg("text", {x, y: y + 10, "text-anchor": "middle", "font-size": 28}, "?"));
    map.top.append(unknown[name]);
  }
  map.top.append(path, bot);
  const see = name => { map.cells[name].style.visibility = ""; unknown[name].style.display = "none"; };
  const buttons = signs.map((sign, i) => el("button", {class: "big", "aria-label": `button ${i + 1}`, onclick: () => press(sign)}, sign));
  const again = el("button", {onclick: restart}, "Start again");
  const show = el("button", {onclick: showAnswer}, "Show me the answer");

  function render(message) {
    said.textContent = message;
    score.textContent = `Attempt ${attempt}, total so far ${signed(sum)}`;
    history.textContent = `Finished attempts: ${totals.map(signed).join(", ") || "none"}`;
    buttons.forEach(b => b.disabled = over);
    bot.moveTo(room);
  }
  function press(sign) {
    const from = room, [next, reward, ended] = world.step[room][meaning[sign]];
    room = next; sum += reward; over = ended;
    see(room);
    if (room === from) {                                         // the dark cell shows itself when it is hit
      const r = world.map.findIndex(row => row.includes(room)), c = world.map[r].indexOf(room);
      const [dr, dc] = {up: [-1, 0], down: [1, 0], left: [0, -1], right: [0, 1]}[meaning[sign]];
      if (world.map[r + dr]?.[c + dc] === "#") see("#");
    }
    if (ended) totals.push(sum);
    render(ended ? `${signed(reward)}. You reached the ${END[room][0]}. The attempt is over with a total of ${signed(sum)}.`
      : room === from ? `${signed(reward)}. You hit a wall and are still in room ${room}.` : `${signed(reward)}. You moved from room ${from} to room ${room}.`);
    if (ended) again.focus();
  }
  function restart() {
    room = "A"; sum = 0; over = false; attempt += 1;
    render("You are back in room A. The map keeps what you have seen."); buttons[0].focus();
  }
  function showAnswer() {
    Object.keys(map.cells).forEach(see);
    const seen = ["A"]; let best = 0;
    for (const move of BEST) { const [n, r] = world.step[seen.at(-1)][move]; seen.push(n); best += r; }
    path.setAttribute("points", route(map.centre, seen));
    answer.textContent = signs.map(s => `${s} is ${meaning[s]}`).join(", ") + `. The best route is drawn on the map. It takes ${BEST.length} moves and brings ${signed(best)}. You can go on playing.`;
    show.disabled = true;
  }
  see("A");
  render("You are in room A.");
  const node = frame("Game: find the best total without knowing the rules",
    el("div", {class: "cb-panels"}, el("div", {}, said, el("div", {class: "cb-controls"}, ...buttons), score, history), map.root),
    el("div", {class: "cb-controls"}, again, show), answer);
  node.meaning = meaning;                                       // read by the browser test
  return node;
}

// ------------------------------------------------------------------ 2. one episode, one step at a time
export function loopStepper(world, actions = BEST) {
  let t = 0, half = false;
  const map = drawMap(world, "The robot's position on the map");
  const bot = robot(map.centre, "A");
  map.top.append(bot);
  const loop = svg("svg", {viewBox: "0 0 400 230", role: "img", "aria-label": "Agent and environment, with the message that is passing between them"});
  const box = (y, name) => [svg("rect", {x: 130, y, width: 140, height: 50, class: "cell"}), svg("text", {x: 200, y: y + 32, "text-anchor": "middle", "font-size": 20}, name)];
  const down = svg("path", {d: "M270 35 H350 V195 H278", class: "cell"}), up = svg("path", {d: "M130 195 H50 V35 H122", class: "cell"});
  const tips = [svg("path", {d: "M270 195 l12 -6 v12 z", fill: "currentColor"}), svg("path", {d: "M130 35 l-12 -6 v12 z", fill: "currentColor"})];
  const act = svg("text", {x: 342, y: 120, "text-anchor": "end", "font-size": 18}), back = svg("text", {x: 60, y: 108, "font-size": 18}), back2 = svg("text", {x: 60, y: 132, "font-size": 18});
  loop.append(...box(10, "agent"), ...box(170, "environment"), down, up, ...tips, act, back, back2);
  const line = el("p", {"aria-live": "polite"}), said = el("p", {"aria-live": "polite"});
  const states = ["A"], rewards = [];
  for (const a of actions) { const [n, r] = world.step[states.at(-1)][a]; states.push(n); rewards.push(r); }
  const name = s => END[s]?.[0] ?? s;
  const sub = n => String(n).replace(/\d/g, d => "₀₁₂₃₄₅₆₇₈₉"[d]);
  function render() {
    const parts = [`S₀ = A`];
    for (let k = 0; k < t; k++) parts.push(`A${sub(k)} = ${actions[k]}`, `R${sub(k + 1)} = ${signed(rewards[k])}`, `S${sub(k + 1)} = ${name(states[k + 1])}`);
    if (half) parts.push(`A${sub(t)} = ${actions[t]}`);
    line.textContent = parts.join(",  ");
    down.style.strokeWidth = half ? 4 : 1; up.style.strokeWidth = !half ? 4 : 1;
    act.textContent = half ? actions[t] : "";
    back.textContent = half ? "" : t ? `reward ${signed(rewards[t - 1])}` : "";
    back2.textContent = half ? "" : `state ${name(states[t])}`;
    said.textContent = half ? `The agent is in ${states[t]} and chooses ${actions[t]}.` : t === 0 ? "The environment tells the agent where it starts." :
      `The environment answers with a reward of ${signed(rewards[t - 1])} and the next state, ${name(states[t])}.` + (t === actions.length ? ` The episode has ended. The rewards add up to ${signed(rewards.reduce((a, b) => a + b))}.` : "");
    bot.moveTo(states[t]);
    next.disabled = t === actions.length; first.disabled = t === 0 && !half;
  }
  const next = el("button", {onclick: () => { if (half) { half = false; t += 1; } else half = true; render(); }}, "Next message");
  const first = el("button", {onclick: () => { t = 0; half = false; render(); }}, "Back to the start");
  render();
  return frame("The agent-environment loop, step by step", el("div", {class: "cb-panels"}, loop, map.root), said, line, el("div", {class: "cb-controls"}, next, first));
}

// ------------------------------------------------------------------ 3. a policy is one arrow per room
export function policyEditor(world, limit = 50) {
  const policy = {A: "right", B: "right", C: "right", D: "up", E: "right", F: "up", G: "left", H: "up"};
  const map = drawMap(world, "Map with one arrow in each room. Select a room to turn its arrow.");
  map.root.setAttribute("role", "group");
  const said = el("p", {"aria-live": "polite"}), path = svg("polyline", {class: "path"});
  map.top.append(path);
  const follow = start => {
    let room = start, sum = 0; const seen = [room];
    for (let k = 0; k < limit; k++) {
      const [n, r, ended] = world.step[room][policy[room]];
      sum += r; seen.push(n); room = n;
      if (ended) return {sum, seen, ended};
    }
    return {sum, seen, ended: false};
  };
  const arrows = {}, numbers = {}, cells = {};
  for (const room of Object.keys(policy)) {
    const [x, y] = map.centre[room];
    const turn = () => { policy[room] = {up: "right", right: "down", down: "left", left: "up"}[policy[room]]; render(); };
    const g = cells[room] = svg("g", {class: "turn", tabindex: 0, role: "button"});
    g.addEventListener("click", turn);
    g.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); turn(); } });
    arrows[room] = svg("text", {x, y: y + 12, "text-anchor": "middle", "font-size": 40});
    numbers[room] = svg("text", {x: x + 42, y: y + 42, "text-anchor": "end", "font-size": 17});
    g.append(svg("rect", {x: x - 48, y: y - 48, width: 96, height: 96, fill: "transparent"}), arrows[room], numbers[room]);
    map.top.append(g);
  }
  function render() {
    for (const room of Object.keys(policy)) {
      const {sum, ended} = follow(room);
      arrows[room].textContent = ARROW[policy[room]];
      numbers[room].textContent = ended ? signed(sum) : "∞ loop";
      cells[room].setAttribute("aria-label", `Room ${room}, arrow ${policy[room]}, total from here ${ended ? signed(sum) : "never ends"}`);
    }
    const {sum, seen, ended} = follow("A");
    path.setAttribute("points", route(map.centre, seen));
    said.textContent = ended ? `From A: ${seen.map(n => END[n]?.[0] ?? n).join(" → ")}, total ${signed(sum)}.` : `From A the robot never reaches an end. After ${limit} moves it has collected ${signed(sum)}.`;
  }
  render();
  const node = frame("Policy editor", map.root, said);
  node.policy = policy; node.render = render;
  return node;
}

// ------------------------------------------------------------------ 4. a recorded learner
export function learningPlayer(world, runs) {
  let which = Object.keys(runs)[0], n = 0, timer = null;
  const map = drawMap(world, "What the learner has remembered: the best average of each room and its direction");
  const path = svg("polyline", {class: "path"}), notes = svg("g");
  map.top.append(path, notes);
  const chart = svg("svg", {viewBox: "0 0 400 220", role: "img", "aria-label": "Total of each episode"});
  const said = el("p", {"aria-live": "polite"});
  const slider = el("input", {type: "range", min: 0, max: runs[which].length - 1, value: 0, "aria-label": "Episode", oninput: () => { stop(); n = +slider.value; render(); }});
  const play = el("button", {onclick: () => timer ? stop() : start()}, "Play");
  const choose = Object.keys(runs).map(name => el("button", {onclick: () => { stop(); which = name; n = 0; render(); }}, name === "explores" ? "Explores 10 % of the time" : "Never explores"));
  const stop = () => { clearInterval(timer); timer = null; play.textContent = "Play"; };
  const start = () => {
    if (n === runs[which].length - 1) n = 0;
    play.textContent = "Pause";
    timer = setInterval(() => { if (!slider.isConnected || n === runs[which].length - 1) return stop(); n += 1; render(); }, 350);
  };
  function render() {
    const now = runs[which][n];
    slider.value = n;
    choose.forEach((b, i) => { const on = Object.keys(runs)[i] === which; b.setAttribute("aria-pressed", on); });
    notes.replaceChildren();
    for (const [room, average] of Object.entries(now.average)) {
      const tried = average.filter(v => v !== null);
      if (!tried.length) continue;
      const top = Math.max(...average.map(v => v ?? 0)), [x, y] = map.centre[room];
      average.forEach((v, i) => { if ((v ?? 0) === top) notes.append(svg("text", {x, y: y + 2, "text-anchor": "middle", "font-size": 26, opacity: v === null ? .35 : 1, transform: `rotate(${TURN[world.moves[i]]} ${x} ${y}) translate(0 -12)`}, "↑")); });
      notes.append(svg("text", {x: x + 42, y: y + 42, "text-anchor": "end", "font-size": 16}, signed(Math.round(top * 10) / 10)));
    }
    path.setAttribute("points", n ? route(map.centre, now.greedy) : "");
    const Y = v => 20 + (10 - Math.max(v, -50)) * 3, X = i => 50 + i * 340 / (runs[which].length - 1);
    chart.replaceChildren(...[10, 0, -20, -40].flatMap(v => [svg("line", {x1: 46, x2: 392, y1: Y(v), y2: Y(v), stroke: "currentColor", "stroke-opacity": v ? .2 : .7}), svg("text", {x: 40, y: Y(v) + 5, "text-anchor": "end", "font-size": 14}, signed(v))]),
      svg("text", {x: 392, y: 216, "text-anchor": "end", "font-size": 14}, "episode"), svg("text", {x: 50, y: 14, "font-size": 14}, "total of the episode"),
      ...runs[which].slice(1, n + 1).map((f, i) => svg("circle", {cx: X(i + 1), cy: Y(f.total), r: 3.6, fill: "#2f7ab8"})));
    said.textContent = n === 0 ? "Before the first episode nothing is remembered." : `Episode ${n} brought ${signed(now.total)}. Following the best averages from A now leads to ${END[now.end] ? "the " + END[now.end][0] : "no end at all"}.`;
  }
  render();
  return frame("A recorded learner", el("div", {class: "cb-controls"}, ...choose), el("div", {class: "cb-panels"}, map.root, chart), el("div", {class: "cb-controls"}, play, slider), said);
}
