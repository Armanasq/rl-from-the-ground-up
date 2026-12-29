// The interactive parts of chapter 55. data/scores.json holds the tables of the paper, data/claims.json the claims of card.yaml.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const mean = v => v.reduce((a, b) => a + b, 0) / v.length;
const median = v => { const s = [...v].sort((a, b) => a - b), k = s.length >> 1; return s.length % 2 ? s[k] : (s[k - 1] + s[k]) / 2; };
const percent = (score, r, human = r.human) => 100 * (score - r.random) / Math.abs(human - r.random);
const games = table => Object.entries(table.rows).filter(([, r]) => r.scores[0] !== null).map(([name, r]) => ({name, r, old: percent(r.scores[0], r), now: percent(r.scores[1], r)}));

// ------------------------------------------------------------------ 1. how many games carry the mean?
export function takeOut(tables) {
  const choice = el("select", {"aria-label": "Evaluation"}, ...Object.keys(tables).map(k => el("option", {value: k}, k)));
  const guess = slider("My guess", 1, 48, 1, 24, () => { guessed = true; render(); });
  let all, gone, guessed = false;
  const said = el("p", {class: "big", "aria-live": "polite"}), detail = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 200", role: "img", "aria-label": "One bar for each game, the gain of the new method in points; the games that were taken out are hollow. The averages are given in the text"});
  const next = button("Take out the largest gain", () => { gone += 1; render(); }), again = button("Put all back", start);
  const left = () => all.slice(gone), over = () => mean(left().map(g => g.now)) <= mean(left().map(g => g.old));
  function start() { all = games(tables[choice.value]).sort((a, b) => (b.now - b.old) - (a.now - a.old)); gone = 0; render(); }
  function render() {
    const rest = left(), a = mean(rest.map(g => g.old)), b = mean(rest.map(g => g.now)), end = over();
    const Y = v => 130 - Math.sign(v) * 2.2 * Math.sqrt(Math.abs(v)), w = 400 / all.length;
    chart.replaceChildren(...[-100, 100, 1000, 2500].flatMap(v => [line(38, Y(v), 438, Y(v), {"stroke-opacity": .2}), label(34, Y(v) + 4, num(v, 0), {"text-anchor": "end", "font-size": 12})]),
      ...all.map((g, i) => { const y = Y(g.now - g.old), out = i < gone; return svg("rect", {x: 38 + w * i + 1, y: Math.min(y, 130), width: w - 2, height: Math.max(Math.abs(y - 130), 1), fill: out ? "none" : g.now > g.old ? BLUE : ORANGE, stroke: g.now > g.old ? BLUE : ORANGE}); }),
      line(38, 130, 438, 130), label(438, 196, "49 games, the largest gain on the left", {"text-anchor": "end", "font-size": 13}));
    said.textContent = !gone ? `With all ${all.length} games the mean goes from ${num(a, 0)} % to ${num(b, 0)} % of a human. How many games must go until the new method is no longer better?`
      : `Without ${all[gone - 1].name}${gone > 1 ? ` and ${count(gone - 1, "other")}` : ""} the mean goes from ${num(a, 0)} % to ${num(b, 0)} %.` + (end ? ` ${count(gone, "game")} had to go.${guessed ? ` Your guess was ${guess.value}.` : ""}` : "");
    detail.textContent = `Median: from ${num(median(rest.map(g => g.old)), 0)} % to ${num(median(rest.map(g => g.now)), 0)} %. The new method is better in ${rest.filter(g => g.now > g.old).length} of ${rest.length} games.`;
    next.disabled = end;
  }
  choice.addEventListener("change", start);
  const node = frame("Game: take games out of the table", said, el("div", {class: "cb-controls"}, guess.node, next, again), chart, detail, el("div", {class: "cb-controls"}, el("label", {}, "Evaluation ", choice)));
  start();
  return node;
}

// ------------------------------------------------------------------ 2. a sentence and what stands behind it
export function claims(list, random = Math.random) {
  const kinds = ["proved", "shown", "only said", "does not fit"];
  let order, k, right, open;
  const said = el("p", {class: "big"}), answer = el("p", {"aria-live": "polite"}), record = el("p", {"aria-live": "polite"});
  const picks = kinds.map(name => button(name[0].toUpperCase() + name.slice(1), () => {
    const c = order[k], hit = c.evidence === name;
    right += hit; open = false;
    answer.textContent = `${hit ? "Yes" : "No"}, ${c.evidence}. ${c.note}.`;
    render();
  }));
  const next = button("Next sentence", () => { k += 1; show(); }), again = button("Start again", start);
  function render() {
    picks.forEach(b => b.disabled = !open);
    next.disabled = open || k === order.length - 1;
    record.textContent = `Sentence ${k + 1} of ${order.length}, ${right} right.`;
  }
  function show() { open = true; said.textContent = `“${order[k].quote}” (p. ${order[k].page})`; answer.textContent = "What stands behind this sentence in the paper?"; node.now = order[k]; render(); }
  function start() { order = list.map(c => [random(), c]).sort((a, b) => a[0] - b[0]).map(x => x[1]); k = 0; right = 0; show(); }
  const node = frame("What stands behind a sentence", said, el("div", {class: "cb-controls"}, ...picks), answer, el("div", {class: "cb-controls"}, next, again), record);
  start();
  return node;
}

// ------------------------------------------------------------------ 3. the human in the denominator
export function human(table) {
  const all = games(table), name = "Double Dunk", {r} = all.find(g => g.name === name), rest = all.filter(g => g.name !== name);
  const said = el("p", {class: "big", "aria-live": "polite"}), detail = el("p", {"aria-live": "polite"});
  const other = slider("Score of the human", -18, -6, 0.5, r.human, () => render());
  function render() {
    const [a, b] = [0, 1].map(i => percent(r.scores[i], r, other.value)), [A, B] = [a, b].map((x, i) => mean([...rest.map(g => i ? g.now : g.old), x]));
    said.textContent = `In ${name} DQN reaches ${num(a, 0)} % and Double DQN ${num(b, 0)} % of this human.`;
    detail.textContent = `The random player has ${num(r.random, 1)} points, DQN ${num(r.scores[0], 1)} and Double DQN ${num(r.scores[1], 1)}. The mean over all ${all.length} games goes from ${num(A, 0)} % to ${num(B, 0)} %.`;
  }
  const node = frame("The human in the denominator", el("div", {class: "cb-controls"}, other.node), said, detail);
  render();
  return node;
}
