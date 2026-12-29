// The interactive parts of chapter 67. data/transfer.json is written by validate.py.
import {drawMap, el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", TURN = {up: 0, down: 180, left: 270, right: 90}, MOVES = ["up", "down", "left", "right"], ENDS = ["socket", "stairs", "charger"];
const arrow = (at, move, size, stroke) => svg("path", {d: "M0 0 V-26 M-7 -18 L0 -26 L7 -18", fill: "none", stroke, "stroke-width": size, "stroke-linecap": "round", transform: `translate(${at.join(" ")}) rotate(${TURN[move]})`});

// ------------------------------------------------------------------ 1. where should the dial wait?
export function waitingDial(page) {
  const jobs = page.dial.jobs, names = ["job A", "job B"], colours = [BLUE, ORANGE];
  let stepping = false, tries = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), list = el("p", {"aria-live": "polite"});
  const root = svg("svg", {viewBox: "0 0 440 236", role: "img", "aria-label": "The loss of both jobs against the setting of the dial, with the waiting place and the settings after one step; the losses are given in the text"});
  const X = v => 30 + 38 * v, Y = v => 200 - 7 * v, loss = ([c, a], x) => a / 2 * (x - c) ** 2;
  const place = slider("Waiting place of the dial", 0, 10, 0.5, 5, () => draw());
  const modes = [["No step", false], ["One step for the job", true]].map(([text, on]) => button(text, () => { stepping = on; tries = []; draw("Now find the best waiting place."); }));
  const ends = () => jobs.map(([c, a]) => place.value - (stepping ? page.dial.step * a * (place.value - c) : 0));
  function draw(message) {
    const end = ends();
    root.replaceChildren(line(30, 200, 420, 200), ...[0, 2, 4, 6, 8, 10].map(v => label(X(v), 218, v, {"text-anchor": "middle"})), label(420, 234, "setting of the dial", {"text-anchor": "end", "font-size": 13}), label(34, 14, "loss", {"font-size": 13}),
      ...jobs.map((job, i) => svg("polyline", {fill: "none", stroke: colours[i], "stroke-width": 2, points: [...Array(101).keys()].map(k => k / 10).filter(x => loss(job, x) < 26).map(x => `${X(x).toFixed(1)},${Y(loss(job, x)).toFixed(1)}`).join(" ")})),
      label(X(3.6), 30, names[0], {fill: colours[0], style: `fill: ${colours[0]}`}), label(X(1.3), 66, names[1], {style: `fill: ${colours[1]}`}),
      line(X(place.value), 200, X(place.value), 20, {"stroke-dasharray": "5 4"}), ...jobs.map((job, i) => svg("circle", {cx: X(end[i]), cy: Math.max(8, Y(loss(job, end[i]))), r: 6, fill: colours[i]})));
    modes.forEach((b, i) => b.setAttribute("aria-pressed", stepping === (i === 1)));
    if (message) said.textContent = message;
    list.textContent = tries.length ? `${count(tries.length, "try").replace("trys", "tries")}: ${tries.map(([x, l]) => `${x} gives ${num(l)}`).join(", ")}. Best so far: ${num(Math.min(...tries.map(t => t[1])))}.` : "";
    show.disabled = tries.length < 3;
  }
  const test = button("Send both jobs", () => {
    const losses = ends().map((x, i) => loss(jobs[i], x)), sum = losses[0] + losses[1];
    tries.push([place.value, sum]);
    draw(`Waiting at ${place.value}: job A loses ${num(losses[0])}, job B ${num(losses[1])}, together ${num(sum)}.`);
  });
  const show = button("Show me the answer", () => { const x = page.dial.best[stepping ? 1 : 0]; place.set({value: x}); draw(stepping ? "The best waiting place is 8, with 2.56 together. Job A is steep and comes back by itself." : "The best waiting place is 2, with 16 together. Job A is steep, so the dial has to be near it."); });
  const node = frame("Game: where should the dial wait?", el("div", {class: "cb-controls"}, ...modes), said, root, el("div", {class: "cb-controls"}, place.node, test, show), list);
  draw("One of two jobs will come. Choose where the dial waits.");
  return node;
}

// ------------------------------------------------------------------ 2. old plans, new prices
export function oldPlans(page) {
  const {socket, stairs, charger, table} = page.prices, said = el("p", {"aria-live": "polite"}), rows = el("div");
  const map = drawMap({map: page.map.map(r => r)}, "The flat, with the move of the combined plan in every room"), arrows = svg("g"), colours = [BLUE, "#c0392b", "#2f8f5b"];
  map.top.append(arrows);
  // the prices of the ends are set by the sliders, so the numbers of the usual flat are replaced
  const signs = {s: "socket", x: "stairs", c: "charger"};
  const sliders = {s: slider("Pay at the socket", socket[0], socket.at(-1), socket[1] - socket[0], 6, () => render()), x: slider("Pay at the stairs", stairs[0], stairs.at(-1), stairs[1] - stairs[0], -10, () => render()), c: slider("Pay at the charger", charger[0], charger.at(-1), charger[1] - charger[0], 10, () => render())};
  function render() {
    const now = table[[sliders.s.value, sliders.x.value, sliders.c.value].join(" ")], [a, b, c, mixed, best] = now.v;
    for (const k of Object.keys(signs)) map.cells[k].querySelectorAll("text")[1].textContent = num(sliders[k].value);
    arrows.replaceChildren(...[..."ABCDEFGH"].map((room, i) => { const [x, y] = map.centre[room]; return arrow([x + 12, y + 22], MOVES[now.m[i]], 5, colours[now.from[i]]); }));
    const old = Math.max(a, b, c);
    rows.replaceChildren(el("table", {class: "table"}, el("thead", {}, el("tr", {}, el("th", {}, "Plan"), el("th", {}, "average total from B"))), el("tbody", {},
      ...[["old, for a parcel to the socket (blue)", a], ["old, for a parcel to the stairs (red)", b], ["old, for a parcel to the charger (green)", c], ["combined from the old ones", mixed], ["best for these pays", best]].map(([t, v]) => el("tr", {}, el("td", {}, t), el("td", {}, num(v)))))));
    said.textContent = mixed > old + 0.005 ? `The combined plan earns ${num(mixed - old)} more than any old plan` + (best - mixed > 0.005 ? `, and ${num(best - mixed)} less than the best one.` : ". It is the best plan.") : best - mixed > 0.005 ? `The combined plan is as good as the best old one and ${num(best - mixed)} below the best plan.` : "The combined plan is as good as the best old one, and there is no better plan.";
  }
  render();
  return frame("Old plans, new prices", el("div", {class: "cb-controls"}, ...Object.values(sliders).map(s => s.node)), el("div", {class: "cb-panels"}, map.root, rows), said);
}

// ------------------------------------------------------------------ 3. one step from four starts
export function starts(page) {
  const names = {"equal chances": "equal chances everywhere", "0 steps": "the best single policy", "1 step": "a start made for one step", "3 steps": "a start made for three steps"};
  let k = 0, timer = null;
  const pick = (name, options) => el("select", {"aria-label": name}, ...options.map(([v, t]) => el("option", {value: v}, t)));
  const from = pick("Start", Object.entries(names)), job = pick("Job", ENDS.map((t, i) => [i, `parcel to the ${t}`]));
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const map = drawMap(page, "The flat with the chance of every move, drawn as the width of an arrow; the totals are given in the text"), arrows = svg("g");
  map.top.append(arrows);
  ["s", "x", "c"].forEach(e => map.cells[e].querySelectorAll("text")[1].textContent = "");
  function render() {
    const paths = page.starts[from.value], now = paths[job.value], chances = now.chances[k];
    ["s", "x", "c"].forEach((e, i) => map.cells[e].querySelectorAll("text")[1].textContent = i === +job.value ? "+10" : "0");
    arrows.replaceChildren(...[..."ABCDEFGH"].flatMap((room, i) => MOVES.map((move, m) => chances[4 * i + m] < 0.02 ? "" : arrow([map.centre[room][0] + 6, map.centre[room][1] + 8], move, 1 + 9 * chances[4 * i + m], BLUE)).filter(Boolean)));
    said.textContent = `After ${count(k, "step")}: average total ${num(now.totals[k])} for this job.`;
    more.textContent = `Average over the three jobs after ${count(k, "step")}: ${num(paths.reduce((s, p) => s + p.totals[k], 0) / 3)}. A robot that is told the job gets ${num(page.told)}.`;
    next.disabled = k >= 10;
  }
  const pause = () => { clearInterval(timer); timer = null; play.textContent = "Play"; };
  const next = button("One step", () => { pause(); k = Math.min(10, k + 1); render(); });
  const play = button("Play", () => {
    if (timer) return pause();
    if (k >= 10) k = 0;
    play.textContent = "Pause"; render();
    timer = setInterval(() => { if (!node.isConnected || k >= 10) return pause(); k += 1; render(); }, 700);
  });
  [from, job].forEach(s => s.addEventListener("change", () => { pause(); k = 0; render(); }));
  const node = frame("Four starts, three jobs", el("div", {class: "cb-controls"}, el("label", {}, "Start from: ", from), el("label", {}, "Job: ", job)), said, map.root, el("div", {class: "cb-controls"}, next, play, button("Back to the start", () => { pause(); k = 0; render(); })), more);
  render();
  return node;
}
