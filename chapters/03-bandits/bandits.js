// The interactive parts of chapter 03. data/sockets.json is written by scratch.py and checked by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const lot = (scores, random) => { const top = Math.max(...scores), best = scores.flatMap((v, i) => v === top ? [i] : []); return best[Math.floor(random() * best.length)]; };

// ------------------------------------------------------------------ 1. sixty visits
export function socketGame(page, random = Math.random) {
  const K = page.chances.length, N = page.visits, top = Math.max(...page.chances);
  let chance, tried, charged, chosen, open, games = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), score = el("p"), answer = el("p", {"aria-live": "polite"}), history = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 210", role: "img", "aria-label": "Visits and charges of each socket so far, also given on the buttons"});
  const sockets = [...Array(K).keys()].map(i => button("", () => visit(i, 1)));
  const more = button("The same socket 5 more times", () => visit(chosen.at(-1), 5));
  const show = button("Show me the answer", () => finish("Here is the answer."));

  function start() {
    chance = page.chances.map(v => [random(), v]).sort((a, b) => a[0] - b[0]).map(v => v[1]);
    tried = Array(K).fill(0); charged = Array(K).fill(0); chosen = []; open = false; answer.textContent = "";
    node.chances = chance;                                       // read by the browser test
    render("Choose a socket.");
  }
  function visit(i, times) {
    let sum = 0, n = 0;
    while (n < times && chosen.length < N) { const r = random() < chance[i] ? 1 : 0; tried[i] += 1; charged[i] += r; chosen.push(i); sum += r; n += 1; }
    if (chosen.length === N) return finish(`The day is over with ${charged.reduce((a, b) => a + b)} charges.`);
    render(n === 1 ? `Socket ${i + 1} ${sum ? "charged the robot" : "gave nothing"}.` : `Socket ${i + 1} charged ${sum} of ${n} times.`);
  }
  function finish(message) {
    open = true;
    const worth = chosen.reduce((a, i) => a + chance[i], 0), n = chosen.length;
    let text = `The chances were ${chance.map((v, i) => `${Math.round(100 * v)} % for socket ${i + 1}`).join(", ")}.`;
    if (n === N) {
      games.push(num(top * N - worth, 1));
      text += ` Always taking the best one brings ${num(top * N)} charges on average, and choices like yours bring ${num(worth, 1)}. The difference of ${games.at(-1)} is your regret.`
        + ` Simulated players average ${page.players["by lot"]} if they choose by lot and ${page.players.greedy} if they try every socket once and then always take the best average.`;
    }
    answer.textContent = text; render(message);
  }
  function render(message) {
    said.textContent = message;
    score.textContent = `Visit ${chosen.length} of ${N}, ${count(charged.reduce((a, b) => a + b), "charge")} so far`;
    history.textContent = games.length ? `Regret of your finished days: ${games.join(", ")}` : "";
    sockets.forEach((b, i) => { b.textContent = `Socket ${i + 1}`; b.disabled = open; });
    more.disabled = open || !chosen.length; show.disabled = open;
    chart.replaceChildren(line(20, 160, 420, 160));
    for (let i = 0; i < K; i++) {
      const x = 70 + 100 * i, share = tried[i] ? charged[i] / tried[i] : 0;
      chart.append(svg("rect", {x: x - 28, y: 20, width: 56, height: 140, class: "cell", "stroke-opacity": .3}), svg("rect", {class: "share", x: x - 28, y: 160 - 140 * share, width: 56, height: 140 * share, fill: BLUE, "fill-opacity": .6}),
        label(x, 180, `Socket ${i + 1}`, {"text-anchor": "middle"}), label(x, 200, tried[i] ? `${charged[i]} of ${tried[i]}` : "not tried", {"text-anchor": "middle"}));
      if (open) chart.append(line(x - 36, 160 - 140 * chance[i], x + 36, 160 - 140 * chance[i], {stroke: ORANGE, "stroke-width": 4}));
    }
  }
  const node = frame("Game: sixty visits to four sockets", said, el("div", {class: "cb-controls"}, ...sockets), chart, score, el("div", {class: "cb-controls"}, more, show, button("New day", start)), answer, history);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. what a method sees
export function insideView(page, random = Math.random) {
  const p = page.chances, K = p.length;
  const gamma = shape => {                                        // Marsaglia and Tsang's method, for shape >= 1
    const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
    for (;;) {
      const x = Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random()), v = (1 + c * x) ** 3;
      if (v > 0 && Math.log(1 - random()) < x * x / 2 + d - d * v + d * Math.log(v)) return d * v;
    }
  };
  const beta = (a, b) => { const x = gamma(a), y = gamma(b); return x / (x + y); };
  const kinds = ["Greedy", "UCB, c = 0.5", "Thompson sampling"];
  let kind = 1, n, s, loss, last, scores;
  const said = el("p", {"aria-live": "polite"}), counts = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 330", role: "img", "aria-label": "One row per socket with its average, its score and its true chance; the counts are also in the text"});
  const choose = kinds.map((k, i) => button(k, () => { kind = i; start(); }));
  const start = () => { n = Array(K).fill(0); s = Array(K).fill(0); loss = 0; last = null; scores = null; render(); };
  function visit() {
    const t = n.reduce((a, b) => a + b, 0) + 1, average = n.map((v, i) => v ? s[i] / v : 0);
    scores = kind === 2 ? n.map((v, i) => beta(1 + s[i], 1 + v - s[i])) : n.map((v, i) => v ? average[i] + (kind === 1 ? 0.5 * Math.sqrt(Math.log(t) / v) : 0) : Infinity);
    const a = kind < 2 && n.includes(0) ? n.indexOf(0) : lot(scores, random), r = random() < p[a] ? 1 : 0;
    last = {a, r, before: {n: [...n], s: [...s]}}; n[a] += 1; s[a] += r; loss += Math.max(...p) - p[a];
  }
  const go = k => { for (let i = 0; i < k; i++) visit(); render(); };
  const X = v => 30 + 270 * v;
  function render() {
    choose.forEach((b, i) => b.setAttribute("aria-pressed", i === kind));
    const view = last?.before ?? {n, s};
    said.textContent = last ? `Visit ${n.reduce((a, b) => a + b, 0)}: ${kind < 2 && last.before.n[last.a] === 0 ? `socket ${last.a + 1} had not been tried` : `socket ${last.a + 1} had the highest score`}. It ${last.r ? "charged" : "gave nothing"}. Regret so far ${num(loss, 1)}.` : "No visit yet.";
    counts.textContent = `Visits: ${n.map((v, i) => `${v} to socket ${i + 1}`).join(", ")}`;
    chart.replaceChildren(...[0, 0.5, 1].flatMap(v => [line(X(v), 10, X(v), 300, {"stroke-opacity": .2}), label(X(v), 322, v, {"text-anchor": "middle"})]));
    for (let i = 0; i < K; i++) {
      const y = 70 + 74 * i, a = view.n[i] ? view.s[i] / view.n[i] : null;
      chart.append(line(20, y, 434, y, {"stroke-opacity": .4}), label(4, y - 48, `Socket ${i + 1}`, {"font-size": 13}), line(X(p[i]), y - 40, X(p[i]), y, {stroke: ORANGE, "stroke-width": 2.5, "stroke-dasharray": "5 4"}));
      if (kind === 2) {
        const f = x => x ** view.s[i] * (1 - x) ** (view.n[i] - view.s[i]), xs = [...Array(201)].map((_, k) => k / 200), top = f(a ?? 0.5) || 1;
        chart.append(svg("path", {d: `M${X(0)} ${y}` + xs.map(x => `L${X(x).toFixed(1)} ${(y - 40 * f(x) / top).toFixed(1)}`).join("") + `L${X(1)} ${y}z`, fill: BLUE, "fill-opacity": .35, stroke: BLUE}));
      } else if (a !== null) chart.append(svg("circle", {cx: X(a), cy: y - 10, r: 6, fill: BLUE}));
      if (scores && Number.isFinite(scores[i])) {
        const z = Math.min(scores[i], 1.48);
        if (kind === 1) chart.append(line(X(a), y - 10, X(z), y - 10, {stroke: BLUE, "stroke-width": 2}));
        chart.append(svg("path", {class: "score", d: `M${X(z)} ${y - 18} v16`, stroke: last.a === i ? "currentColor" : BLUE, "stroke-width": last.a === i ? 6 : 3}));
      }
    }
  }
  start();
  return frame("Inside a method", el("div", {class: "cb-controls"}, ...choose), said, chart, counts,
    el("div", {class: "cb-controls"}, button("One visit", () => go(1)), button("Ten visits", () => go(10)), button("200 visits", () => go(200)), button("Start again", start)));
}
