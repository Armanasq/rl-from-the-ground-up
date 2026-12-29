// The interactive parts of chapter 62. The numbers of both worlds come from data/memory.json, written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", percent = x => x > 0.995 && x < 1 ? "more than 99 %" : `${Math.round(100 * x)} %`;

// ------------------------------------------------------------------ 1. two doors that look the same
export function doorsGame(world, random = Math.random) {
  let left, hums, over, total, totals = [], open = false, last = "";
  const said = el("p", {class: "big", "aria-live": "polite"}), heard = el("p", {"aria-live": "polite"}), score = el("p"), chances = el("p", {"aria-live": "polite"});
  const picture = svg("svg", {viewBox: "0 0 440 150", role: "img", "aria-label": "Two doors that look alike; what the robot heard is listed in the text"});
  const listen = button("Listen", () => { total += world.listen; const right = random() < world.right; hums.push(right === left ? "left" : "right"); last = `You heard the hum on the ${hums.at(-1)}.`; render(); });
  const doors = ["left", "right"].map(side => button(`Open the ${side} door`, () => {
    const good = left === (side === "left");
    total += good ? world.good : world.bad; over = true; totals.push(total);
    last = good ? `The charger. This round brought ${num(total, 1)}.` : `The stairs. This round brought ${num(total, 1)}.`; render();
  }));
  const next = button("Next round", start), show = button("Show the chances", () => { open = !open; render(); }), again = button("Start again", () => { totals = []; start(); });
  function start() { left = random() < 0.5; node.left = left; hums = []; over = false; total = 0; last = "A new round. The charger may be behind either door."; render(); }
  function render() {
    const wins = over && left, lead = hums.reduce((s, h) => s + (h === "left" ? 1 : -1), 0), odds = (world.right / (1 - world.right)) ** lead, p = odds / (1 + odds);
    said.textContent = last;
    heard.textContent = hums.length ? `Heard so far: ${hums.join(", ")}.` : "Nothing heard yet.";
    chances.textContent = open ? `Chance that the charger is behind the left door: ${percent(p)}. Behind the right door: ${percent(1 - p)}.` : "";
    const mean = totals.reduce((a, b) => a + b, 0) / totals.length;
    score.textContent = totals.length ? `${count(totals.length, "round")}, ${num(mean, 1)} per round on average.` + (totals.length >= 5 ? ` The best rule earns ${num(world.best, 1)} in the long run.` : "") : "No finished round yet.";
    picture.replaceChildren(line(20, 135, 420, 135), ...[["left", 90], ["right", 280]].flatMap(([side, x]) => [
      svg("rect", {x, y: 25, width: 70, height: 110, class: over ? ((side === "left") === left ? "good" : "bad") : "cell"}), svg("circle", {cx: x + 58, cy: 82, r: 3.5, fill: "currentColor"}),
      label(x + 35, 17, side, {"text-anchor": "middle"}), label(x + 35, 65, over ? ((side === "left") === left ? "charger" : "stairs") : "?", {"text-anchor": "middle"}),
      ...(hums.at(-1) === side && !over ? [label(x + 35, 100, ")))", {"text-anchor": "middle", style: `fill: ${ORANGE}`, "font-size": 20})] : [])]), svg("circle", {cx: 220, cy: 118, r: 15, class: "robot"}));
    listen.disabled = doors[0].disabled = doors[1].disabled = over; next.disabled = !over;
    show.textContent = open ? "Hide the chances" : "Show the chances";
  }
  const node = frame("Game: two doors that look the same", said, picture, el("div", {class: "cb-controls"}, listen, ...doors, next), heard, chances, score, el("div", {class: "cb-controls"}, show, again));
  start();
  return node;
}

// ------------------------------------------------------------------ 2. where in the ring?
export function whereGame(world, random = Math.random) {
  const N = 8, lamp = r => world.lamps.includes(r), signal = r => lamp(r) === (random() < world.sharp);
  let room, belief, moves, over, done = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), list = el("p"), history = el("p");
  const ring = svg("svg", {viewBox: "0 0 440 300", role: "img", "aria-label": "Eight rooms in a ring with the belief of each as a bar; the largest beliefs are given in the text"});
  const guess = el("select", {"aria-label": "Room"}, ...[...Array(N).keys()].map(r => el("option", {value: r}, `room ${r}`)));
  const see = driven => {
    const on = signal(room), before = belief;
    if (driven) belief = before.map((_, r) => (1 - world.drive) * before[r] + world.drive * before[(r + N - 1) % N]);
    belief = belief.map((b, r) => b * (lamp(r) === on ? world.sharp : 1 - world.sharp));
    const sum = belief.reduce((a, b) => a + b, 0); belief = belief.map(b => b / sum);
    return on ? "The camera reports a lamp." : "The camera reports no lamp.";
  };
  const drive = button("Drive on", () => { moves++; if (random() < world.drive) room = (room + 1) % N; render(`Driven. ${see(true)}`); });
  const look = button("Stay and look again", () => { moves++; render(`Stayed. ${see(false)}`); });
  const say = button("This is where it is", () => { over = true; const right = +guess.value === room; done.push(`${right ? "right" : "wrong"} after ${count(moves, "move")}`); render(right ? `Right, the robot is in room ${room}.` : `No, the robot is in room ${room}.`); });
  function start() { room = Math.floor(random() * N); belief = Array(N).fill(1 / N); moves = 0; over = false; render(`The robot wakes up somewhere in the ring. ${see(false)}`); }
  function render(message) {
    said.textContent = message;
    const order = belief.map((b, r) => [b, r]).sort((a, b) => b[0] - a[0]);
    list.textContent = `${count(moves, "move")}. Most likely: ` + order.slice(0, 3).map(([b, r]) => `room ${r} with ${percent(b)}`).join(", ") + ".";
    history.textContent = done.length ? `Your answers: ${done.join(", ")}.` : "";
    ring.replaceChildren(...belief.flatMap((b, r) => {
      const a = 2 * Math.PI * r / N - Math.PI / 2, x = 220 + 105 * Math.cos(a), y = 150 + 105 * Math.sin(a);
      return [svg("circle", {cx: x, cy: y, r: 27, fill: BLUE, "fill-opacity": b, stroke: "currentColor"}), label(x, y + 5, r, {"text-anchor": "middle"}), ...(lamp(r) ? [svg("circle", {cx: 220 + 143 * Math.cos(a), cy: 150 + 143 * Math.sin(a), r: 6, fill: "#e8b93c", stroke: "currentColor"})] : [])];
    }), label(220, 146, "drives this way ↻", {"text-anchor": "middle", "font-size": 14}), label(220, 166, "yellow: lamp", {"text-anchor": "middle", "font-size": 14}),
      ...(over ? [svg("circle", {cx: 220 + 68 * Math.cos(2 * Math.PI * room / N - Math.PI / 2), cy: 150 + 68 * Math.sin(2 * Math.PI * room / N - Math.PI / 2), r: 9, class: "robot"})] : []));
    drive.disabled = look.disabled = say.disabled = over;
    Object.assign(node, {belief, room});                         // read by the browser test
  }
  const node = frame("Game: where is the robot?", said, ring, el("div", {class: "cb-controls"}, drive, look), list, el("div", {class: "cb-controls"}, guess, say, button("New place", start)), history);
  start();
  return node;
}

// ------------------------------------------------------------------ 3. how sure is sure enough?
export function ruleTester(world, random = Math.random) {
  const lead = slider("Open at a lead of", 1, 8, 1, 1, () => clear()), right = slider("Hum on the right side in %", 55, 95, 5, 70, () => clear()), cost = slider("Price of listening", 0, 2, 0.1, 0.5, () => clear());
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 190", role: "img", "aria-label": "What each lead earns; the value of the chosen lead is given in the text"});
  let run = null;
  const exact = k => { const q = right.value / 100, p = q ** k / (q ** k + (1 - q) ** k), n = k * (2 * p - 1) / (2 * q - 1); return {p, n, v: world.good * p + world.bad * (1 - p) - cost.value * n}; };
  const clear = () => { run = null; render(); };
  const go = button("Run 1000 rounds", () => {
    const q = right.value / 100; let sum = 0, square = 0;
    for (let i = 0; i < 1000; i++) { let d = 0, t = 0; while (Math.abs(d) < lead.value) { d += random() < q ? 1 : -1; t -= cost.value; } t += d > 0 ? world.good : world.bad; sum += t; square += t * t; }
    run = {mean: sum / 1000, error: Math.sqrt((square / 1000 - (sum / 1000) ** 2) / 1000)}; render();
  });
  function render() {
    const all = [1, 2, 3, 4, 5, 6, 7, 8].map(exact), here = all[lead.value - 1], best = all.reduce((b, x, i) => x.v > all[b].v ? i : b, 0), low = Math.min(-10, ...all.map(x => x.v)), Y = v => 20 + 140 * (10 - v) / (10 - low), X = k => 60 + 46 * (k - 1);
    said.textContent = `A lead of ${lead.value} is right in ${percent(here.p)} of the rounds, takes ${num(here.n, 1)} ${lead.value === 1 ? "hum" : "hums"} and earns ${num(here.v)} per round.`;
    more.textContent = (run ? `1000 rounds gave ${num(run.mean)}, give or take ${num(2 * run.error, 1)}. ` : "") + (lead.value === best + 1 ? "No other lead earns more." : "Another lead earns more.");
    chart.replaceChildren(line(40, Y(0), 425, Y(0), {"stroke-opacity": 0.5}), label(34, Y(0) + 5, "0", {"text-anchor": "end"}), label(34, 27, "10", {"text-anchor": "end"}), ...all.flatMap((x, i) => [svg("rect", {x: X(i + 1) - 13, width: 26, y: Math.min(Y(0), Y(x.v)), height: Math.max(1, Math.abs(Y(x.v) - Y(0))), fill: i + 1 === lead.value ? ORANGE : BLUE, "fill-opacity": i + 1 === lead.value ? 1 : 0.55}), label(X(i + 1), 182, i + 1, {"text-anchor": "middle"})]));
  }
  const node = frame("How sure is sure enough?", el("div", {class: "cb-controls"}, lead.node, right.node, cost.node), chart, said, more, el("div", {class: "cb-controls"}, go, button("Start again", () => { lead.set({value: 1}); right.set({value: 70}); cost.set({value: 0.5}); clear(); })));
  render();
  return node;
}
