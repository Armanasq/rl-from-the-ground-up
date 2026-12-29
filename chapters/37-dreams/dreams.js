// The interactive parts of chapter 37. The rules of the shaft are those of scratch.py; the weights of the model come from data/dream.json, written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", W = 5, HIDDEN = [2, 3], NAMES = ["left", "stay", "right"];
const draw = p => { let u = Math.random(), i = 0; while (i < p.length - 1 && (u -= p[i]) > 0) i++; return i; };

// ------------------------------------------------------------------ the world, and a picture of 5 x 5 pixels
export function makeShaft(random = Math.random) {
  const pick = n => Math.floor(random() * n), s = {tray: pick(W)};
  const fresh = () => { s.row = 0; s.ball = pick(W); s.drift = pick(3) - 1; };
  s.step = a => {
    s.tray = Math.max(0, Math.min(W - 1, s.tray + a - 1));
    if (s.row === W - 1) fresh();
    else { if (s.ball + s.drift < 0 || s.ball + s.drift >= W) s.drift = -s.drift; s.ball += s.drift; s.row += 1; }
    return s.row === W - 1 && s.ball === s.tray ? 1 : 0;
  };
  s.picture = () => { const x = Array(W * W).fill(0); if (!HIDDEN.includes(s.row)) x[s.row * W + s.ball] = 1; x[(W - 1) * W + s.tray] = 1; return x; };
  fresh();
  return s;
}

function screen(name) {
  const root = svg("svg", {viewBox: "0 0 212 212", role: "img", "aria-label": name, style: "max-width: 17rem"}), cells = [];
  for (let i = 0; i < W * W; i++) root.append(cells[i] = svg("rect", {x: 6 + 40 * (i % W), y: 6 + 40 * Math.floor(i / W), width: 40, height: 40, fill: BLUE, "fill-opacity": 0, stroke: "currentColor", "stroke-opacity": 0.35}));
  const board = svg("rect", {x: 6, y: 86, width: 200, height: 80, fill: "currentColor", "fill-opacity": 0.12});
  const cover = svg("rect", {x: 6, y: 6, width: 200, height: 200, fill: "currentColor", "fill-opacity": 0}), word = svg("text", {x: 106, y: 112, "text-anchor": "middle", "font-size": 18}, "");
  root.append(board, cover, word);
  return {root, show(x, dark = "") { cells.forEach((c, i) => c.setAttribute("fill-opacity", dark ? 0 : (0.95 * x[i]).toFixed(3))); cover.setAttribute("fill-opacity", dark ? 0.25 : 0); word.textContent = dark; }};
}

// ------------------------------------------------------------------ 1. catch with open and with closed eyes
export function catchGame(random = Math.random) {
  const ROUNDS = 5, view = screen("The picture of the camera, 5 rows and 5 columns; what can be seen is also given as text"), done = [];
  let world, caught, balls, last;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), history = el("p");
  const mode = el("select", {"aria-label": "Camera", onchange: () => start()}, el("option", {value: "on"}, "is always on"), el("option", {value: "off"}, "goes off after two pictures of each ball"));
  const moves = NAMES.map((name, a) => button(["← Left", "Stay", "Right →"][a], () => move(a)));
  const dark = () => mode.value === "off" && world.row > 1 && world.row < W - 1;
  function start() { world = makeShaft(random); node.world = world; caught = balls = 0; last = ""; render(); }
  function move(a) {
    const paid = world.step(a);
    if (world.row === W - 1) { caught += paid; balls += 1; last = `The ball landed in column ${world.ball + 1}, your tray was in column ${world.tray + 1}. `; if (balls === ROUNDS) done.push(`${caught} of ${ROUNDS} with a camera that ${mode.selectedOptions[0].textContent}`); }
    render();
  }
  function render() {
    const over = balls === ROUNDS;
    view.show(world.picture(), dark() ? "camera off" : "");
    said.textContent = over ? `You caught ${caught} of ${ROUNDS} balls.` : balls ? `${caught} of ${count(balls, "ball")} caught.` : "Bring the tray under the ball before it lands.";
    more.textContent = world.row === W - 1 ? last + (over ? "" : "The next move brings a new ball.") : dark() ? "No picture. Where is the ball, and where is your tray?" : HIDDEN.includes(world.row) ? `The ball is behind the board. Your tray is in column ${world.tray + 1}.` : `A ball in row ${world.row + 1}, column ${world.ball + 1}. Your tray is in column ${world.tray + 1}.`;
    history.textContent = done.length ? "Your rounds: " + done.join(", ") : "";
    moves.forEach(b => { b.disabled = over; });
  }
  const node = frame("Game: catch the balls", said, el("div", {class: "cb-controls"}, el("label", {}, "The camera ", mode)), view.root, el("div", {class: "cb-controls"}, ...moves, button("New round", () => start())), more, history);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. the bound, for a light under a door
export function boundLab() {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 215", role: "img", "aria-label": "The bound against q, with the evidence as a dashed line; the numbers are in the table"}), table = el("div");
  const picture = el("select", {"aria-label": "What the robot sees", onchange: () => render()}, el("option", {value: "lit"}, "light"), el("option", {value: "dark"}, "no light"));
  const q = slider("q, the belief that somebody is at home", 0, 1, 0.01, 0.5, () => render()), left = slider("Chance of light if nobody is at home", 0.1, 0.9, 0.1, 0.3, () => render());
  const PRIOR = [0.2, 0.8], part = (a, b) => a > 0 ? a * Math.log(a / b) : 0;
  const chance = () => picture.value === "lit" ? [0.9, left.value] : [0.1, 1 - left.value];
  const evidence = () => { const c = chance(); return PRIOR[0] * c[0] + PRIOR[1] * c[1]; }, best = () => PRIOR[0] * chance()[0] / evidence();
  const painted = v => v * Math.log(chance()[0]) + (1 - v) * Math.log(chance()[1]), price = v => part(v, PRIOR[0]) + part(1 - v, PRIOR[1]), bound = v => painted(v) - price(v);
  const show = button("Show the best q", () => { q.set({value: Math.round(100 * best()) / 100}); render(true); });
  function render(open = false) {
    const v = q.value, top = Math.log(evidence()), X = u => 50 + 370 * u, Y = b => 20 + 160 * Math.min(1, -b / 3.2);
    chart.replaceChildren(line(50, 20, 50, 180), ...[0, -1, -2, -3].map(b => label(42, Y(b) + 5, num(b), {"text-anchor": "end", "font-size": 13})), ...[0, 0.2, 0.4, 0.6, 0.8, 1].map(u => label(X(u), 198, num(u, 1), {"text-anchor": "middle", "font-size": 13})), label(420, 213, "q", {"font-size": 13}),
      line(50, Y(top), 420, Y(top), {"stroke-dasharray": "6 4"}), label(54, Y(top) - 6, "evidence, ln p(x)", {"font-size": 13}),
      svg("polyline", {fill: "none", stroke: BLUE, "stroke-width": 2.5, points: [...Array(101).keys()].map(i => `${X(i / 100)},${Y(bound(i / 100))}`).join(" ")}),
      line(X(v), Y(bound(v)), X(v), Y(top), {stroke: ORANGE, "stroke-width": 4}), svg("circle", {cx: X(v), cy: Y(bound(v)), r: 6, fill: ORANGE}));
    const gap = top - bound(v);
    said.textContent = gap < 0.0005 ? "The bound touches the evidence." : `The bound is ${num(gap, 3)} below the evidence.`;
    more.textContent = open ? `By Bayes' rule somebody is at home with the chance ${num(best(), 3)}. That is the q for which nothing is lost.` : "";
    table.replaceChildren(el("table", {class: "table"}, el("tbody", {}, ...[["how well q explains what is seen", painted(v)], ["price of q", price(v)], ["bound, the first minus the second", bound(v)], ["evidence", top]].map(([a, b]) => el("tr", {}, el("td", {}, a), el("td", {}, num(b, 3)))))));
  }
  render();
  return frame("A bound for a light under a door", said, el("div", {class: "cb-controls"}, el("label", {}, "The robot sees ", picture), q.node, left.node), chart, table, el("div", {class: "cb-controls"}, show), more);
}

// ------------------------------------------------------------------ 3. inside a trained model
const layer = ({W, b}, x) => b.map((c, j) => { let s = c; for (let i = 0; i < x.length; i++) if (x[i]) s += x[i] * W[i][j]; return s; });
const sigmoid = v => 1 / (1 + Math.exp(-v)), silu = v => v * sigmoid(v), net = ([a, b], x) => layer(b, layer(a, x).map(silu));
const softmax = x => { const m = Math.max(...x), e = x.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b); return e.map(v => v / s); };

export function makeModel(data) {
  const {groups, classes, memory} = data;
  const m = {
    begin: () => ({h: Array(memory).fill(0), z: Array(groups * classes).fill(0)}),
    remember({h, z}, a) {
      const za = [...z, ...[0, 1, 2].map(i => +(i === a))], gates = layer(data.gates, [...h, ...za]).map(sigmoid), reset = gates.slice(0, memory), keep = gates.slice(memory);
      const fresh = layer(data.proposal, [...h.map((v, i) => v * reset[i]), ...za]).map(Math.tanh);
      return h.map((v, i) => keep[i] * v + (1 - keep[i]) * fresh[i]);
    },
    chances: x => [...Array(groups).keys()].map(g => softmax(x.slice(g * classes, (g + 1) * classes)).map(p => 0.99 * p + 0.01 / classes)),
    expected: h => m.chances(net(data.guess, h)),
    seen: (h, x) => m.chances(net(data.look, [...h, ...x])),
    paint: s => net(data.paint, [...s.h, ...s.z]).map(sigmoid),
    pay: s => sigmoid(net(data.pay, [...s.h, ...s.z])[0]),
    act: s => { const x = net(data.actor, [...s.h, ...s.z]); return x.indexOf(Math.max(...x)); },
    note: (p, choose = draw) => p.flatMap(g => { const k = choose(g); return g.map((_, i) => +(i === k)); }),
  };
  return m;
}

export async function dreamLab(promise) {
  const data = await promise, model = makeModel(data);
  let world, state, eyes, t, dreamt, timer = null;
  const real = screen("What the camera sees"), inner = screen("What the model paints; darker pixels have a higher probability");
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), sum = el("p", {"aria-live": "polite"});
  const lids = button("Close the eyes", () => { eyes = !eyes; if (eyes) start(); else render(); });
  const moves = ["← Left", "Stay", "Right →"].map((name, a) => button(name, () => step(a)));
  const stop = () => { clearInterval(timer); timer = null; };
  const robot = button("Let the robot play", () => { if (timer) { stop(); return render(); } timer = setInterval(() => { if (!real.root.isConnected) return stop(); step(model.act(state)); }, 700); render(); });
  function look(h) { const x = world.picture(), p = model.seen(h, x), e = model.expected(h); state = {h, z: model.note(p)}; dreamt.news = p.reduce((s, g, i) => s + g.reduce((a, v, j) => a + v * Math.log(v / e[i][j]), 0), 0); }
  function start() { stop(); world = makeShaft(); t = 0; eyes = true; dreamt = {balls: 0, sum: 0}; look(model.remember(model.begin(), 1)); render(); }
  function step(a) {
    const h = model.remember(state, a);
    if (eyes) { world.step(a); look(h); } else { state = {h, z: model.note(model.expected(h))}; const p = model.pay(state); if (p > 0.5) dreamt.sum += 1; dreamt.balls += 1; dreamt.pay = p; }
    t += 1; render();
  }
  function render() {
    real.show(world.picture(), eyes ? "" : "eyes closed"); inner.show(model.paint(state));
    lids.textContent = eyes ? "Close the eyes" : "Open the eyes and start again"; robot.textContent = timer ? "Pause" : "Let the robot play";
    said.textContent = eyes ? `Step ${t}, eyes open. This picture was a surprise of ${num(dreamt.news, 2)} nats.` : `Step ${t}, a dream. ${dreamt.balls ? `A catch in this step: ${num(100 * dreamt.pay, 0)} %.` : ""}`;
    more.textContent = eyes ? "The first grid is the camera, the second one what the model paints from its own state." : "The world stands still. The second grid comes from the model alone.";
    sum.textContent = dreamt.balls ? `${count(dreamt.balls, "dreamt step")}, ${count(dreamt.sum, "dreamt catch").replace("catchs", "catches")}.` : "";
  }
  const node = frame("Inside the model", said, el("div", {class: "cb-panels"}, real.root, inner.root), el("div", {class: "cb-controls"}, ...moves), el("div", {class: "cb-controls"}, lids, robot, button("Start again", start)), more, sum);
  start();
  node.check = () => { let s = model.begin(), a = 1; return data.test.map(({picture, action, note}) => { const h = model.remember(s, action), p = model.seen(h, picture), e = model.expected(h); s = {h, z: note}; return {seen: p.flat(), expected: e.flat(), paint: model.paint(s), pay: model.pay(s)}; }); };       // read by the browser test
  return node;
}
