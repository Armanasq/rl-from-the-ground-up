// The interactive parts of chapter 56. data/plan.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const average = x => x.reduce((a, b) => a + b, 0) / x.length;
const variance = x => { const m = average(x); return x.reduce((sum, v) => sum + (v - m) ** 2, 0) / (x.length - 1); };
const bell = random => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());

// ------------------------------------------------------------------ 1. pay for runs, then decide
export function betGame(page, random = Math.random) {
  const ROUNDS = 10, MIDDLE = 50, SPREAD = 15, EFFECT = 10;
  let better, groups, points, right, bought, open;
  const said = el("p", {class: "big", "aria-live": "polite"}), detail = el("p"), record = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 130", role: "img", "aria-label": "The scores of the old and of the new learner as dots, with their means; the means are given in the text"});
  const size = slider("Runs of each learner", 1, 60, 1, 3);
  const buy = button("Pay and run", () => { groups = [0, better ? EFFECT : 0].map(more => Array.from({length: size.value}, () => MIDDLE + more + SPREAD * bell(random))); points -= size.value; bought += size.value; render(); });
  const answers = [["The new one is better", true], ["They are equal", false]].map(([text, says]) => button(text, () => { open = {says}; if (says === better) { points += 100; right += 1; } round += 1; render(); }));
  const next = button("Next pair of learners", () => { deal(); render(); });
  let round;
  function deal() { better = random() < 0.5; groups = null; open = null; node.better = better; }
  function start() { points = right = bought = round = 0; deal(); render(); }
  function render() {
    const X = v => 60 + 3.6 * Math.max(0, Math.min(100, v)), done = round === ROUNDS;
    chart.replaceChildren(line(60, 105, 420, 105), ...[0, 50, 100].map(v => label(X(v), 124, v, {"text-anchor": "middle", "font-size": 13})), label(4, 36, "old"), label(4, 81, "new"),
      ...(groups ?? []).flatMap((x, i) => [...x.map(v => svg("circle", {cx: X(v), cy: 30 + 45 * i, r: 4, fill: i ? ORANGE : BLUE, "fill-opacity": .5})), line(X(average(x)), 16 + 45 * i, X(average(x)), 44 + 45 * i, {"stroke-width": 3})]));
    said.textContent = open ? `${open.says === better ? "Right" : "Wrong"}. The new learner is ${better ? "better by 10" : "not better"}.` : groups ? "Is the new learner better?" : `Round ${round + 1} of ${ROUNDS}. How many runs do you pay for?`;
    detail.textContent = groups ? `Means: old ${num(average(groups[0]), 1)}, new ${num(average(groups[1]), 1)}.` : "A run of each learner costs 1 point together. A right answer pays 100 points.";
    record.textContent = done ? `Finished: ${count(right, "right answer")} in ${ROUNDS} rounds, ${bought} points paid for runs, ${points} points in total. A player who always pays for ${page.best} runs and answers "better" when the difference is above 5 gets ${num(10 * page.points[page.best], 0)} on average.` : round ? `So far ${points} points after ${count(round, "round")}, ${right} right.` : "";
    size.node.querySelector("input").disabled = buy.disabled = !!groups;
    answers.forEach(b => b.disabled = !groups || !!open);
    next.disabled = !open || done;
  }
  const node = frame("Game: how many runs do you pay for?", said, chart, detail, el("div", {class: "cb-controls"}, size.node, buy), el("div", {class: "cb-controls"}, ...answers, next, button("Start again", start)), record);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. a thousand studies
export function studies(page, random = Math.random) {
  const STUDIES = 1000;
  let result;
  const effect = slider("True difference", 0, 20, 1, 15, () => clear()), spread = slider("Spread of the runs", 5, 30, 1, 15, () => clear()), size = slider("Runs per learner", 2, 100, 1, 5, () => clear());
  const said = el("p", {class: "big", "aria-live": "polite"}), detail = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 190", role: "img", "aria-label": "How often each difference was measured, orange for the studies that found one; the shares are given in the text"});
  const go = button(`Run ${STUDIES} studies`, () => {
    result = Array.from({length: STUDIES}, () => {
      const [x, y] = [effect.value, 0].map(middle => Array.from({length: size.value}, () => middle + spread.value * bell(random))), gap = average(x) - average(y);
      return {gap, found: Math.abs(gap) > page.limit[size.value] * Math.sqrt((variance(x) + variance(y)) / size.value)};
    });
    render();
  });
  const clear = () => { result = null; render(); };
  function render() {
    const X = v => 220 + 5 * v, BINS = 42, bins = Array.from({length: BINS}, () => [0, 0]);                    // two points per bin, from -42 to 42
    for (const r of result ?? []) bins[Math.max(0, Math.min(BINS - 1, Math.floor((r.gap + 42) / 2)))][+r.found] += 1;
    const top = Math.max(1, ...bins.map(b => b[0] + b[1]));
    chart.replaceChildren(line(10, 155, 430, 155), ...[-40, -20, 0, 20, 40].map(v => label(X(v), 173, num(v), {"text-anchor": "middle", "font-size": 13})), label(430, 188, "measured difference", {"text-anchor": "end", "font-size": 13}),
      ...bins.flatMap((b, i) => { const x = X(2 * i - 42), a = 135 * b[0] / top, c = 135 * b[1] / top; return [svg("rect", {x, y: 155 - a, width: 9, height: a, fill: BLUE}), svg("rect", {x, y: 155 - a - c, width: 9, height: c, fill: ORANGE})]; }),
      line(X(effect.value), 12, X(effect.value), 155, {"stroke-dasharray": "5 4"}));
    const need = effect.value ? Math.ceil(2 * 2.8 ** 2 * (spread.value / effect.value) ** 2) : null;
    detail.textContent = (need ? `The formula asks for ${need} runs per learner to find this difference in 80 % of the studies.` : "The learners are equal. Whatever is found is an accident.");
    if (!result) { said.textContent = "Guess first: how many of the 1000 studies will find the difference?"; return; }
    const hits = result.filter(r => r.found);
    said.textContent = `${hits.length} of ${STUDIES} studies find a difference.` + (hits.length && effect.value ? ` On average they report ${num(average(hits.map(r => r.gap)), 1)}, and the truth is ${effect.value}.` : "");
  }
  const node = frame("A thousand studies of the same question", el("div", {class: "cb-controls"}, effect.node, spread.node, size.node), el("div", {class: "cb-controls"}, go), chart, said, detail);
  render();
  return node;
}
