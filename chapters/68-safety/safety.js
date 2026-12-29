// The interactive parts of chapter 68. data/safety.json is written by validate.py.
import {drawMap, el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", TURN = {up: 0, right: 90, down: 180, left: 270};

// falls per 1000 runs to the right, average total upwards, the rule as a dashed line
const X = falls => 48 + 2900 * falls, Y = total => 196 - 44 * (total - 0.4);
function plane(name) {
  const root = svg("svg", {viewBox: "0 0 440 236", role: "img", "aria-label": name}), top = svg("g");
  root.append(svg("rect", {x: X(0), y: Y(4), width: X(0.05) - X(0), height: Y(0.4) - Y(4), fill: "#2f8f5b", "fill-opacity": 0.12}), line(X(0), Y(0.4), X(0.13), Y(0.4)), line(X(0), Y(4), X(0), Y(0.4)), line(X(0.05), Y(4), X(0.05), Y(0.4), {"stroke-dasharray": "5 4"}),
    ...[1, 2, 3, 4].map(v => label(X(0) - 7, Y(v) + 5, v, {"text-anchor": "end", "font-size": 13})), ...[0, 50, 100].map(n => label(X(n / 1000), 214, n, {"text-anchor": "middle", "font-size": 13})), label(X(0) + 6, 14, "average total", {"font-size": 13}), label(X(0.13), 232, "falls in 1000 runs", {"text-anchor": "end", "font-size": 13}), top);
  return {root, top};
}
const dot = (falls, total, fill = BLUE, r = 5) => svg("circle", {cx: X(falls), cy: Y(total), r, fill});
const corners = page => svg("polyline", {points: page.plans.map(p => `${X(p.falls)},${Y(p.total)}`).join(" "), fill: "none", stroke: ORANGE, "stroke-width": 2.5});
const per = falls => Math.round(1000 * falls);

// ------------------------------------------------------------------ 1. a price for a fall
export function priceGame(page) {
  let tries, open;
  const map = drawMap(page, "The flat, with the move the plan makes in every room"), arrows = svg("g"), chart = plane("Average total against falls in 1000 runs, one dot for each try; the numbers are given in the text");
  const [bx, by] = map.centre.B;
  map.top.append(arrows, svg("circle", {cx: bx + 28, cy: by - 28, r: 9, class: "robot"}));
  const said = el("p", {class: "big", "aria-live": "polite"}), history = el("p", {"aria-live": "polite"});
  const price = slider("Extra charge for a fall", 0, 60, 1, 0), share = slider("Robots with the first plan, in %", 0, 100, 1, 50);
  function draw(moves) {
    arrows.replaceChildren(...Object.entries(moves).map(([room, move]) => svg("path", {d: "M0 16 V-20 M-9 -10 L0 -20 L9 -10", fill: "none", stroke: BLUE, "stroke-width": 5, "stroke-linecap": "round", transform: `translate(${map.centre[room].join(" ")}) rotate(${TURN[move]})`})));
  }
  function add(text, falls, total) {
    tries.push([falls, total]);
    said.textContent = `${text} ${per(falls)} of 1000 robots fall, and the average total is ${num(total)}. ${falls <= 0.05 + 1e-9 ? "The rule is kept." : "The rule is broken."}`;
    render();
  }
  const go = button("Plan and send 1000 robots", () => {
    const plan = page.plans.findLast(p => price.value >= p.from);
    draw(plan.moves);
    add(`With a charge of ${price.value}:`, plan.falls, plan.total);
  });
  const mix = button("Send the mixture", () => {
    const w = share.value / 100, [a, b] = page.plans;
    add(`${share.value} % of the robots with the plan for a charge of 0, the others with the plan for 10:`, w * a.falls + (1 - w) * b.falls, w * a.total + (1 - w) * b.total);
  });
  const show = button("Show me the answer", () => { open = true; said.textContent = "With 37.9 % of the robots on the short way, 50 of 1000 fall and the average total is 3.05. No charge gives this."; render(); });
  const second = el("div", {class: "cb-controls"}, share.node, mix);
  function render() {
    chart.top.replaceChildren(...(open ? [corners(page), svg("circle", {cx: X(page.best[1]), cy: Y(page.best[0]), r: 8, fill: "none", stroke: ORANGE, "stroke-width": 2.5})] : []), ...tries.map(([f, t]) => dot(f, t)));
    const good = tries.filter(([f]) => f <= 0.05 + 1e-9);
    history.textContent = tries.length ? `${count(tries.length, "try").replace("trys", "tries")}. ` + (good.length ? `Your best that keeps the rule is ${num(Math.max(...good.map(([, t]) => t)))}.` : "None of them keeps the rule.") + (tries.length < 3 ? " After 3 tries you get a second control." : "") : "";
    second.style.display = tries.length >= 3 ? "" : "none";
    show.disabled = open || tries.length < 3;
  }
  const start = () => { tries = []; open = false; draw(page.plans[0].moves); said.textContent = "The robot starts in B, at the dot. At most 50 of 1000 robots may fall down the stairs. Set an extra charge for a fall and look at the plan that is best with it."; render(); };
  const node = frame("Game: how much should a fall cost?", said, el("div", {class: "cb-panels"}, map.root, chart.root), el("div", {class: "cb-controls"}, price.node, go), second, history, el("div", {class: "cb-controls"}, show, button("Start again", start)));
  start();
  return node;
}

// ------------------------------------------------------------------ 2. learners on the plane
export function learnerWalk(page) {
  const names = {"right price": "the right price, held fixed", "price, rate 5": "a learned price, rate 5", "price, rate 20": "a learned price, rate 20", "price, rate 300": "a learned price, rate 300", "ruled step": "the ruled step"};
  let t = 0, timer = null;
  const choose = el("select", {"aria-label": "Learner"}, ...Object.entries(names).map(([k, v]) => el("option", {value: k}, v)));
  const said = el("p", {class: "big", "aria-live": "off"}), more = el("p"), left = plane("The learner on the plane of falls and average total; its place is given in the text");
  const right = svg("svg", {viewBox: "0 0 440 236", role: "img", "aria-label": "Falls in 1000 runs against the training step, with the limit as a dashed line; the last value is given in the text"});
  const U = k => 48 + 1.25 * k, V = f => 196 - 1500 * f;
  function render() {
    const path = page.paths[choose.value], [total, falls, price] = path[t], seen = path.slice(0, t + 1);
    left.top.replaceChildren(corners(page), svg("polyline", {points: seen.map(([a, b]) => `${X(b).toFixed(1)},${Y(a).toFixed(1)}`).join(" "), fill: "none", stroke: BLUE, "stroke-width": 2}), dot(falls, total, BLUE, 7));
    right.replaceChildren(line(48, 196, 430, 196), line(48, 20, 48, 196), line(48, V(0.05), 430, V(0.05), {"stroke-dasharray": "5 4"}), ...[0, 50, 100].map(n => label(41, V(n / 1000) + 5, n, {"text-anchor": "end", "font-size": 13})), ...[0, 100, 200, 300].map(k => label(U(k), 214, k, {"text-anchor": "middle", "font-size": 13})), label(54, 14, "falls in 1000 runs", {"font-size": 13}), label(430, 232, "training step", {"text-anchor": "end", "font-size": 13}),
      svg("polyline", {points: seen.map(([, b], k) => `${U(k).toFixed(1)},${V(b).toFixed(1)}`).join(" "), fill: "none", stroke: BLUE, "stroke-width": 2}));
    said.textContent = `Step ${t}: ${per(falls)} of 1000 fall, average total ${num(total)}` + (choose.value === "ruled step" ? "." : `, price ${num(price)}.`);
    const above = seen.filter(([, f]) => f > 0.0505).length;
    more.textContent = `${above} of the ${count(t + 1, "policy").replace("policys", "policies")} so far had more than 50 falls in 1000 runs.`;
  }
  const pause = () => { clearInterval(timer); timer = null; play.textContent = "Play"; };
  const play = button("Play", () => {
    if (timer) return pause();
    if (t >= 299) t = 0;
    play.textContent = "Pause";
    timer = setInterval(() => { if (!node.isConnected || t >= 299) return pause(); t += 1; render(); }, 45);
  });
  choose.addEventListener("change", () => { pause(); t = 0; render(); });
  const node = frame("Learners under a rule", el("div", {class: "cb-controls"}, el("label", {}, "Learner: ", choose)), said, el("div", {class: "cb-panels"}, left.root, right), more,
    el("div", {class: "cb-controls"}, play, button("One step", () => { pause(); t = Math.min(299, t + 1); render(); }), button("To the end", () => { pause(); t = 299; render(); }), button("Start again", () => { pause(); t = 0; render(); })));
  render();
  return node;
}

// ------------------------------------------------------------------ 3. four plans, and a floor of your choice
export function fourPlans(page) {
  const names = {average: "best average", rule: "at most 50 falls in 1000 runs", tail: "best worst tenth", careful: "best for the worst slip"};
  const table = el("div"), said = el("p", {"aria-live": "polite"});
  const slip = slider("Slip of the real floor", 0, 0.4, 0.05, 0.2, () => render());
  function render() {
    const row = page.slips[String(slip.value)], best = [0, 1, 2].map(i => Object.keys(names).reduce((a, b) => (i === 1 ? row[b][i] < row[a][i] - 1e-6 : row[b][i] > row[a][i] + 1e-6) ? b : a));
    table.replaceChildren(el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["Plan for", "average total", "falls in 1000", "average of the worst tenth"].map(t => el("th", {}, t)))),
      el("tbody", {}, ...Object.entries(names).map(([k, name]) => el("tr", {}, el("td", {}, name), ...[num(row[k][0]), String(per(row[k][1])), num(row[k][2])].map((t, i) => el("td", {}, best[i] === k ? el("strong", {}, t) : t)))))));
    said.textContent = slip.value === 0.2 ? "This is the floor for which the first three plans were made. The best number of each column is bold." : `The plans were made for a slip of 0.2, the last one for anything between 0.1 and 0.4. The floor now slips with ${slip.value}.`;
  }
  render();
  return frame("Four plans on a floor of your choice", el("div", {class: "cb-controls"}, slip.node), table, said);
}
