// The interactive parts of chapter 20. data/policies.json is written by validate.py.
import {drawMap, el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";

// ------------------------------------------------------------------ 1. three rooms that look alike
export function switchedGame(random = Math.random) {
  const exact = p => (4 - 2 * p) / (p * (1 - p)), X = i => 20 + 100 * i;
  let place = 0, moves = 0, timer = null, tries = [], open = false;
  const said = el("p", {class: "big", "aria-live": "polite"}), history = el("p", {"aria-live": "polite"});
  const picture = svg("svg", {viewBox: "0 0 440 100", role: "img", "aria-label": "Three rooms and the exit in a row. The robot's place is given in the text"});
  ["first room", "second room", "third room", "exit"].forEach((name, i) => picture.append(svg("rect", {x: X(i), y: 14, width: 100, height: 60, class: i === 3 ? "good" : "cell"}), label(X(i) + 50, 92, name, {"text-anchor": "middle", "font-size": 13})));
  const bot = svg("circle", {r: 12, cx: 0, cy: 44, class: "robot"});
  picture.append(bot);
  const chart = svg("svg", {viewBox: "0 0 440 206", role: "img", "aria-label": "Average number of moves against the share of right, one dot per setting you tried"});
  const share = slider("Share of right", 0.05, 0.95, 0.05, 0.9);
  const step = at => { const right = random() < share.value; return (at === 1) !== right ? at + 1 : Math.max(0, at - 1); };
  function walkOnce() {
    place = 0; moves = 0; busy(true); render();
    timer = setInterval(() => {
      if (!node.isConnected) return stop();
      const before = place;
      place = step(place); moves += 1;
      said.textContent = place === 3 ? `Out after ${count(moves, "move")}.` : `Move ${moves}: ` + (place > before ? "one room further" : place < before ? "one room back" : "against the wall");
      bot.style.transform = `translate(${X(place) + 50}px, 0px)`;
      if (place === 3) stop();
    }, 260);
  }
  const stop = () => { clearInterval(timer); timer = null; busy(false); };
  function many() {
    let sum = 0;
    for (let k = 0; k < 1000; k++) { let at = 0; while (at < 3) { at = step(at); sum += 1; } }
    tries.push([share.value, sum / 1000]);
    said.textContent = `1000 walks with ${share.value} took ${num(sum / 1000, 1)} moves on average.`;
    draw();
  }
  function render() {
    bot.style.transform = `translate(${X(place) + 50}px, 0px)`;
    said.textContent = moves || tries.length ? said.textContent : "All three rooms look the same to the robot, and one of them is odd. Choose how often it goes right, then watch a walk.";
    draw();
  }
  function draw() {
    const U = p => 50 + 370 * p, V = m => 160 - 1.5 * Math.min(m, 100);
    chart.replaceChildren(line(50, 160, 420, 160), line(50, 10, 50, 160), ...[0, 50, 100].map(m => label(44, V(m) + 5, m, {"text-anchor": "end", "font-size": 13})), ...[0, 0.5, 1].map(p => label(U(p), 178, p, {"text-anchor": "middle", "font-size": 13})), label(56, 18, "moves to the exit", {"font-size": 13}), label(420, 198, "share of right", {"text-anchor": "end", "font-size": 13}),
      ...(open ? [svg("path", {d: [...Array(187)].map((_, i) => 0.035 + i * 0.005).map((p, i) => `${i ? "L" : "M"}${U(p).toFixed(1)} ${V(exact(p)).toFixed(1)}`).join(""), fill: "none", stroke: ORANGE, "stroke-width": 2.5})] : []), ...tries.map(([p, m]) => svg("circle", {cx: U(p), cy: V(m), r: 5, fill: BLUE})));
    const best = tries.reduce((a, b) => b[1] < a[1] ? b : a, [0, Infinity]);
    history.textContent = open ? "The best share is 0.586, with 11.66 moves on average. Always left and always right never arrive." : tries.length ? `${count(tries.length, "setting")} tried. Your best is ${best[0]} with ${num(best[1], 1)} moves.` : "";
    show.disabled = open || tries.length < 3;
  }
  const one = button("Walk once", walkOnce), thousand = button("1000 walks", many), show = button("Show the curve (after 3 settings)", () => { open = true; draw(); });
  const busy = on => { one.disabled = thousand.disabled = share.node.querySelector("input").disabled = on; };
  const again = button("Start again", () => { stop(); place = 0; moves = 0; tries = []; open = false; render(); });
  const node = frame("Game: one knob for three rooms", said, picture, el("div", {class: "cb-controls"}, share.node, one, thousand), chart, history, el("div", {class: "cb-controls"}, show, again));
  render();
  return node;
}

// ------------------------------------------------------------------ 2. uphill in the flat
function solve(A, b) {                                             // Gauss with pivots; changes A and b
  const n = b.length;
  for (let i = 0; i < n; i++) {
    let k = i;
    for (let j = i + 1; j < n; j++) if (Math.abs(A[j][i]) > Math.abs(A[k][i])) k = j;
    [A[i], A[k]] = [A[k], A[i]]; [b[i], b[k]] = [b[k], b[i]];
    for (let j = i + 1; j < n; j++) { const f = A[j][i] / A[i][i]; for (let m = i; m < n; m++) A[j][m] -= f * A[i][m]; b[j] -= f * b[i]; }
  }
  const x = Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) x[i] = (b[i] - A[i].reduce((s, v, m) => m > i ? s + v * x[m] : s, 0)) / A[i][i];
  return x;
}

export function uphill(page) {
  const rooms = [..."ABCDEFGH"], moves = Object.keys(page.next.A), turn = {up: 0, right: 90, down: 180, left: 270}, index = Object.fromEntries(rooms.map((r, i) => [r, i]));
  let h, steps, path, now, room = "A", timer = null;
  const soft = row => { const top = Math.max(...row), e = row.map(x => Math.exp(x - top)), sum = e.reduce((a, b) => a + b); return e.map(x => x / sum); };
  function judge() {
    const p = h.map(soft), chain = rooms.map(() => Array(8).fill(0)), pays = rooms.map(r => moves.map(a => page.next[r][a].reduce((s, [q, , reward]) => s + q * reward, 0)));
    rooms.forEach((r, i) => moves.forEach((a, j) => page.next[r][a].forEach(([q, to]) => { if (to in index) chain[i][index[to]] += p[i][j] * q; })));
    const v = solve(chain.map((row, i) => row.map((x, j) => (i === j) - x)), pays.map((row, i) => row.reduce((s, x, j) => s + p[i][j] * x, 0)));
    const often = solve(chain.map((_, j) => chain.map((row, i) => (i === j) - row[j])), rooms.map((_, i) => +(i === 0)));
    const q = rooms.map((r, i) => moves.map((a, j) => pays[i][j] + page.next[r][a].reduce((s, [w, to]) => s + w * (to in index ? v[index[to]] : 0), 0)));
    return {p, v, q, often, slope: q.map((row, i) => row.map((x, j) => often[i] * p[i][j] * (x - v[i])))};
  }
  const map = drawMap(page, "The flat. In every room an arrow per move, the darker the likelier. The numbers of the chosen room are in the table"), arrows = {};
  for (const r of rooms) {
    const [x, y] = map.centre[r];
    arrows[r] = moves.map(a => { const g = svg("path", {d: "M0 -12 V-38 M-6 -30 L0 -38 L6 -30", fill: "none", stroke: "currentColor", "stroke-width": 5, "stroke-linecap": "round", transform: `translate(${x} ${y}) rotate(${turn[a]})`}); map.top.append(g); return g; });
  }
  const chart = svg("svg", {viewBox: "0 0 440 230", role: "img", "aria-label": "The value of the policy in A against the number of steps; the last value is given in the text"});
  const said = el("p", {class: "big", "aria-live": "polite"}), table = el("div");
  const start = el("select", {"aria-label": "Start from"}, el("option", {value: "even"}, "the even policy, 0.25 for each move"), el("option", {value: "habit"}, "a habit, 0.97 for the way to the socket"));
  const choose = el("select", {"aria-label": "Room in the table"}, ...rooms.map(r => el("option", {value: r}, r)));
  const go = n => { for (let k = 0; k < n; k++) { h = h.map((row, i) => row.map((x, j) => x + 0.1 * now.slope[i][j])); now = judge(); steps += 1; path.push(now.v[0]); } render(); };
  const pause = () => { clearInterval(timer); timer = null; play.textContent = "Play"; };
  const play = button("Play", () => {
    if (timer) return pause();
    play.textContent = "Pause";
    timer = setInterval(() => { if (!node.isConnected || steps >= 5000) return pause(); go(steps < 50 ? 1 : steps < 500 ? 5 : 50); }, 120);
  });
  const reset = () => { pause(); h = rooms.map((_, i) => moves.map(a => start.value === "habit" && a === page.socket[i] ? Math.log(97) : 0)); steps = 0; now = judge(); path = [now.v[0]]; render(); };
  start.addEventListener("change", reset);
  choose.addEventListener("change", () => { room = choose.value; render(); });
  function render() {
    rooms.forEach((r, i) => arrows[r].forEach((g, j) => g.setAttribute("stroke-opacity", (0.04 + 0.96 * now.p[i][j]).toFixed(3))));
    const X = n => 50 + 370 * Math.log10(1 + n) / Math.log10(5001), Y = v => 44 - 5.4 * Math.max(v, -26);
    chart.replaceChildren(...[-20, -10, 0].map(v => line(50, Y(v), 425, Y(v), {"stroke-opacity": 0.25})), ...[-20, -10, 0].map(v => label(44, Y(v) + 5, num(v), {"text-anchor": "end", "font-size": 13})), line(50, Y(page.best), 425, Y(page.best), {"stroke-dasharray": "5 4"}), label(425, Y(page.best) - 6, "best 4.12", {"text-anchor": "end", "font-size": 13}),
      ...[0, 10, 100, 1000, 5000].map(n => label(X(n), 204, n, {"text-anchor": "middle", "font-size": 13})), label(425, 226, "steps", {"text-anchor": "end", "font-size": 13}), svg("path", {d: path.map((v, n) => [n, v]).filter(([n]) => n < 60 || n % 10 === 0 || n === steps).map(([n, v], i) => `${i ? "L" : "M"}${X(n).toFixed(1)} ${Y(v).toFixed(1)}`).join(""), fill: "none", stroke: ORANGE, "stroke-width": 2.5}));
    said.textContent = `${count(steps, "step")}. The policy is worth ${num(now.v[0])} in A.`;
    const i = index[room];
    table.replaceChildren(el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...[`Move in ${room}`, "probability", "better than average by", "slope"].map(t => el("th", {}, t)))),
      el("tbody", {}, ...moves.map((a, j) => el("tr", {}, el("td", {}, a), el("td", {}, num(now.p[i][j], 3)), el("td", {}, num(now.q[i][j] - now.v[i])), el("td", {}, num(now.slope[i][j], 3)))))), el("p", {}, `A run is in room ${room} ${num(now.often[i])} times on average. Each slope is this number times the probability times the third column.`));
    node.now = now;                                                // read by the browser test
  }
  const node = frame("Uphill in the flat", said, el("div", {class: "cb-controls"}, el("label", {}, "Start from ", start)), el("div", {class: "cb-panels"}, map.root, chart),
    el("div", {class: "cb-controls"}, button("One step", () => go(1)), play, button("Start again", reset), el("label", {}, "Table for room ", choose)), table);
  reset();
  return node;
}
