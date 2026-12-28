// The interactive parts of chapter 01. The rules come from data/routes.json, written by scratch.py and checked by validate.py.
import {drawMap, el, frame, route, signed, svg} from "../00-the-problem/world.js"

const COLOUR = {blue: "#2f7ab8", orange: "#cc7a29"};
const two = v => signed(Number(v.toFixed(2)));
const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;
const capital = s => s[0].toUpperCase() + s.slice(1);

// One outcome of a list of [probability, ...outcome], and the random number that chose it.
export function sample(rows, random = Math.random) {
  const u = random();
  let left = u;
  for (const row of rows) { if (left < row[0]) return [row, u]; left -= row[0]; }
  return [rows.at(-1), u];
}

export function drive(page, name, random = Math.random) {
  let room = "A", total = 0, ended = false;
  while (!ended) {
    const [, next, reward, end] = sample(page.answers[room][page.routes[name].action[room]], random)[0];
    room = next; total += reward; ended = end;
  }
  return total;
}

// ------------------------------------------------------------------ 1. two robots, one bet
export function betGame(page, random = Math.random) {
  const robots = ["blue", "orange"];
  let hides, runs, open, bets = 0, right = 0;
  const said = el("p", {class: "big", "aria-live": "polite"}), table = el("p"), score = el("p"), answer = el("p", {"aria-live": "polite"}), where = el("div");
  const chart = svg("svg", {viewBox: "0 0 440 250", role: "img", "aria-label": "Totals of the runs so far, one dot per run; the averages are also given in the text"});
  const mean = c => runs[c].reduce((a, b) => a + b, 0) / runs[c].length;
  const button = (text, onclick) => el("button", {onclick}, text);
  const one = robots.map(c => button(`Run ${c} once`, () => go({[c]: 1})));
  const ten = button("Run both 10 times", () => go({blue: 10, orange: 10}));
  const bet = robots.map(c => button(`Bet on ${c}`, () => reveal(c)));
  const show = button("Show me the answer", () => reveal(null)), again = button("New round", () => { start(); render("Two new robots. Run them, then bet on the better route."); });

  function start() {
    const west = robots[random() < 0.5 ? 0 : 1];
    hides = {[west]: "west", [robots.find(c => c !== west)]: "north"};
    runs = {blue: [], orange: []}; open = false;
    answer.textContent = ""; where.replaceChildren();
    node.hides = hides;                                          // read by the browser test
  }
  function go(times) {
    for (const [c, n] of Object.entries(times)) for (let k = 0; k < n; k++) runs[c].push(drive(page, hides[c], random));
    const [c, n] = Object.entries(times)[0];
    render(n === 1 ? `The ${c} robot brought ${signed(runs[c].at(-1))}.` : "Ten more runs each.");
  }
  function reveal(choice) {
    const best = robots.find(c => hides[c] === "west"), other = robots.find(c => c !== best), {west, north} = page.routes;
    open = true;
    if (choice) { bets += 1; right += choice === best; }
    let text = `The ${best} robot drives down first and then along the bottom, which brings ${west.mean.toFixed(2)} on average. The ${other} robot drives along the top and past the stairs, which brings ${north.mean.toFixed(2)}.`;
    const [a, b] = [runs[best].length, runs[other].length];
    if (choice && a + b <= 400) {
      let wrong = 0;
      const average = (name, n) => { let sum = 0; for (let k = 0; k < n; k++) sum += drive(page, name, random); return sum / n; };
      for (let k = 0; k < 1000; k++) { const d = average("west", a) - average("north", b); wrong += d < 0 ? 1 : d === 0 ? 0.5 : 0; }
      text += ` Of 1000 simulated players who saw as many runs as you did and bet on the higher average, ${Math.round(wrong / 10)} % were wrong.`;
    }
    answer.textContent = text;
    const map = drawMap(page, "Both routes on the map");
    for (const c of robots) {
      const {action} = page.routes[hides[c]], rooms = ["A"], shift = c === best ? 6 : -6;
      while (page.map.join("").includes(rooms.at(-1)) && action[rooms.at(-1)]) rooms.push(page.answers[rooms.at(-1)][action[rooms.at(-1)]][0][1]);
      map.top.append(svg("polyline", {class: "path", points: route(map.centre, rooms), transform: `translate(${shift} ${shift})`, style: `stroke: ${COLOUR[c]}; stroke-opacity: .85`}));
    }
    where.replaceChildren(map.root);
    render(choice === null ? "Here is the answer." : choice === best ? `Right, ${choice} is the better route.`
      : mean(choice) > mean(best) ? `Wrong. The averages pointed to ${choice}, but ${best} has the better route.` : `Wrong, ${best} has the better route.`);
  }
  function render(message) {
    said.textContent = message;
    table.textContent = robots.map(c => `${capital(c)}: ${runs[c].length ? `${count(runs[c].length, "run")}, average ${two(mean(c))}` : "no runs yet"}`).join(". ") + ".";
    score.textContent = bets ? `Bets that were right: ${right} of ${bets}` : "";
    bet.forEach(b => b.disabled = open || !runs.blue.length || !runs.orange.length);
    show.disabled = open;
    const X = v => 12 + (Math.max(v, -24) + 24) * 13.8;
    chart.replaceChildren(...[-20, -15, -10, -5, 0, 5].flatMap(v => [svg("line", {x1: X(v), x2: X(v), y1: 10, y2: 222, stroke: "currentColor", "stroke-opacity": .15}), svg("text", {x: X(v), y: 242, "text-anchor": "middle", "font-size": 15}, signed(v))]));
    robots.forEach((c, i) => {
      const floor = 108 + 112 * i, piles = {};
      for (const v of runs[c]) piles[v] = (piles[v] ?? 0) + 1;
      const tall = Math.max(1, ...Object.values(piles)), gap = Math.min(12, 82 / tall);
      chart.append(svg("line", {x1: 6, x2: 434, y1: floor, y2: floor, stroke: "currentColor", "stroke-opacity": .6}), svg("text", {x: 6, y: floor - 80, "font-size": 16}, c));
      for (const [v, n] of Object.entries(piles)) for (let k = 0; k < n; k++) chart.append(svg("circle", {cx: X(+v), cy: floor - 7 - k * gap, r: 5, fill: COLOUR[c]}));
      if (runs[c].length) chart.append(svg("path", {class: "mean", d: `M${X(mean(c))} ${floor + 1} v-92`, stroke: "currentColor", "stroke-width": 2.5}));
    });
  }
  const node = frame("Game: which robot has the better route", said, el("div", {class: "cb-controls"}, ...one, ten), chart, table, el("div", {class: "cb-controls"}, ...bet, show, again), score, el("div", {class: "cb-panels"}, answer, where));
  start(); render("Run the robots, then bet on the better route.");
  return node;
}

// ------------------------------------------------------------------ 2. from a random number to an outcome
export function sampler(page, random = Math.random) {
  const cases = [["B", "right"], ["E", "down"], ["A", "down"]];
  let which = 0, seen, n;
  const said = el("p", {"aria-live": "polite"}), table = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 250", role: "img", "aria-label": "The interval from 0 to 1 cut into outcomes, and how often each outcome has come up"});
  const rows = () => page.answers[cases[which][0]][cases[which][1]];
  const name = place => ({s: "socket", x: "stairs", c: "charger"})[place] ?? `room ${place}`;
  const choose = cases.map(([room, action], i) => el("button", {onclick: () => { which = i; reset(); }}, `${room}, ${action}`));
  const roll = k => { let last; for (let i = 0; i < k; i++) { last = sample(rows(), random); seen[rows().indexOf(last[0])] += 1; n += 1; } render(last); };
  const reset = () => { seen = rows().map(() => 0); n = 0; render(null); };
  function render(last) {
    choose.forEach((b, i) => b.setAttribute("aria-pressed", i === which));
    said.textContent = last ? `The random number is ${last[1].toFixed(3)}. The robot is now ${last[0][3] ? `on the ${name(last[0][1])}` : `in ${name(last[0][1])}`}.` : `The robot is in room ${cases[which][0]} and the wheels are told to go ${cases[which][1]}.`;
    table.textContent = n ? `After ${count(n, "move")}: ` + rows().map((r, i) => `${name(r[1])} ${(100 * seen[i] / n).toFixed(1)} %, expected ${Math.round(100 * r[0])} %`).join("; ") + "." : "No move yet.";
    chart.replaceChildren();
    const X = u => 15 + 410 * u;
    let left = 0;
    rows().forEach((r, i) => {
      const x = X(left), w = 410 * r[0], mid = x + w / 2;
      chart.append(svg("rect", {x, y: 150, width: w, height: 40, class: "cell", style: `fill: ${["#2f7ab8", "#cc7a29", "#8a5bb0"][i]}; fill-opacity: .45`}), svg("text", {x: mid, y: 176, "text-anchor": "middle", "font-size": w > 60 ? 16 : 13}, w > 60 ? name(r[1]) : r[1] === "x" ? "stairs" : r[1]));
      chart.append(svg("text", {x, y: 212, "text-anchor": "middle", "font-size": 14}, String(Number(left.toFixed(2)))));
      const h = n ? 125 * seen[i] / n : 0;
      chart.append(svg("rect", {x: mid - 15, y: 138 - h, width: 30, height: h, style: `fill: ${["#2f7ab8", "#cc7a29", "#8a5bb0"][i]}`}), svg("line", {x1: mid - 19, x2: mid + 19, y1: 138 - 125 * r[0], y2: 138 - 125 * r[0], stroke: "currentColor", "stroke-width": 2, "stroke-dasharray": "5 3"}));
      left += r[0];
    });
    chart.append(svg("text", {x: X(1), y: 212, "text-anchor": "middle", "font-size": 14}, "1"), svg("text", {x: 11, y: 240, "font-size": 14}, "random number"));
    if (last) chart.append(svg("path", {class: "needle", d: `M${X(last[1])} 194 l-7 -0 l7 -14 l7 14 z`, fill: "currentColor"}));
  }
  reset();
  return frame("From a random number to an outcome", el("div", {class: "cb-controls"}, ...choose), said, chart, table,
    el("div", {class: "cb-controls"}, ...[1, 10, 1000].map(k => el("button", {onclick: () => roll(k)}, k === 1 ? "Move once" : `Move ${k} times`)), el("button", {onclick: reset}, "Start again")));
}

// ------------------------------------------------------------------ 3. averages that settle
export function runningAverages(page, random = Math.random) {
  const N = 2000, names = ["west", "north"];
  let name = "west", series = [];
  const said = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 300", role: "img", "aria-label": "Running averages against the number of runs, with the expectation and the band of two standard errors"});
  const choose = names.map(k => el("button", {onclick: () => { name = k; series = []; render(); }}, `${capital(k)} route`));
  const X = n => 40 + 390 * Math.log10(n) / Math.log10(N), Y = v => 20 + (9 - Math.min(9, Math.max(-9, v))) * 13.5;
  const add = () => {
    let average = 0; const line = [];
    for (let n = 1; n <= N; n++) { average += (drive(page, name, random) - average) / n; line.push(average); }
    series = [...series.slice(-5), line]; render();
  };
  function render() {
    const {mean, sd} = page.routes[name], grid = [...Array(60)].map((_, i) => N ** (i / 59));
    choose.forEach((b, i) => b.setAttribute("aria-pressed", names[i] === name));
    chart.replaceChildren(
      ...[-8, -4, 0, 4, 8].flatMap(v => [svg("line", {x1: 40, x2: 430, y1: Y(v), y2: Y(v), stroke: "currentColor", "stroke-opacity": .15}), svg("text", {x: 33, y: Y(v) + 5, "text-anchor": "end", "font-size": 14}, signed(v))]),
      ...[1, 10, 100, 1000].map(n => svg("text", {x: X(n), y: 276, "text-anchor": "middle", "font-size": 14}, String(n))), svg("text", {x: 430, y: 296, "text-anchor": "end", "font-size": 14}, "runs"),
      svg("path", {d: "M" + grid.map(n => `${X(n)} ${Y(mean + 2 * sd / n ** .5)}`).join("L") + "L" + grid.reverse().map(n => `${X(n)} ${Y(mean - 2 * sd / n ** .5)}`).join("L") + "z", fill: "currentColor", "fill-opacity": .1}),
      svg("line", {x1: 40, x2: 430, y1: Y(mean), y2: Y(mean), stroke: "currentColor", "stroke-width": 1.5, "stroke-dasharray": "6 4"}),
      ...series.map((line, i) => svg("polyline", {class: "series", fill: "none", stroke: COLOUR.blue, "stroke-width": i === series.length - 1 ? 2.5 : 1.2, "stroke-opacity": i === series.length - 1 ? 1 : .5,
        points: line.map((v, k) => [k + 1, v]).filter(([n]) => n < 50 || n % Math.ceil(n / 50) === 0).map(([n, v]) => `${X(n).toFixed(1)},${Y(v).toFixed(1)}`).join(" ")})));
    said.textContent = series.length ? `Latest series: ${[10, 100, 2000].map(n => `${two(series.at(-1)[n - 1])} after ${n} runs`).join(", ")}. The expectation is ${mean.toFixed(2)}.` : "Draw a series of 2000 runs. The dashed line is the expectation.";
  }
  render();
  return frame("Running averages", el("div", {class: "cb-controls"}, ...choose), chart, said, el("div", {class: "cb-controls"}, el("button", {onclick: add}, "Draw a series"), el("button", {onclick: () => { series = []; render(); }}, "Clear")));
}
