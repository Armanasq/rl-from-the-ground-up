// The interactive parts of chapter 41. data/offline.json is written by validate.py.
import {el, frame} from "../00-the-problem/world.js"
import {button, count, num, slider} from "../02-descent/descent.js"
import {arrows} from "../05-decisions/decisions.js"

const table = (head, rows) => el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...head.map(t => el("th", {}, t)))), el("tbody", {}, ...rows.map(cells => el("tr", {}, ...cells.map(t => el("td", {}, t))))));

// ------------------------------------------------------------------ 1. a notebook of cafés
const VISITS = [1, 2, 3, 5, 10, 20, 40, 80], NAMES = ["Anchor", "Bridge", "Corner", "Dial", "Elm", "Fountain", "Garden", "Harbour"];

export function notebook(random = Math.random) {
  const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  const open = () => {                                             // true averages around 5, single marks that scatter by 2 around them
    const visits = VISITS.map(v => [random(), v]).sort((a, b) => a[0] - b[0]).map(p => p[1]);
    return visits.map((n, i) => { const truth = 5 + normal(); return {name: NAMES[i], n, truth, average: truth + 2 * normal() / Math.sqrt(n)}; });
  };
  const top = (book, value) => book.reduce((a, b) => value(b) > value(a) ? b : a);
  const highest = book => top(book, c => c.average), careful = (book, width) => top(book, c => c.average - 2 * width / Math.sqrt(c.n));
  let book = open(), done = false;
  const sums = {you: [0, 0, 0], rule: [0, 0, 0]};
  const said = el("p", {class: "big", "aria-live": "polite"}), stage = el("div"), so = el("p"), many = el("div", {"aria-live": "polite"});
  const next = button("Next notebook", () => { book = open(); done = false; render(); });
  const width = slider("Caution", 0, 3, 0.5, 1, () => many.replaceChildren());
  const add = (sum, cafe) => { sum[0] += 1; sum[1] += cafe.average; sum[2] += cafe.truth; };
  function go(cafe) {
    done = true; add(sums.you, cafe); add(sums.rule, highest(book)); render();
    const best = top(book, c => c.truth);
    said.textContent = `The notebook gives ${cafe.name} ${num(cafe.average, 1)}. In truth it is worth ${num(cafe.truth, 1)}. ${best === cafe ? "No other café is better." : `The best one was ${best.name} with ${num(best.truth, 1)}.`}`;
  }
  function render() {
    said.textContent = done ? "" : "Where will you have lunch from now on?";
    stage.replaceChildren(el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["café", "visits", "average mark", done ? "true average" : ""].map(t => el("th", {}, t)))),
      el("tbody", {}, ...book.map(c => el("tr", {}, el("td", {}, c.name), el("td", {}, String(c.n)), el("td", {}, num(c.average, 1)), el("td", {}, done ? num(c.truth, 1) : button("Go here", () => go(c))))))));
    next.disabled = !done;
    const [n, a, b] = sums.you, [, c, d] = sums.rule;
    so.textContent = n ? `After ${count(n, "notebook")}, your cafés had ${num(a / n, 1)} in the notebook and ${num(b / n, 1)} in truth. The highest average each time: ${num(c / n, 1)} and ${num(d / n, 1)}.` : "";
  }
  const run = button("Try both rules on 5000 notebooks", () => {
    const both = [[0, 0, 0], [0, 0, 0]];
    for (let k = 0; k < 5000; k++) { const b = open(); add(both[0], highest(b)); add(both[1], careful(b, width.value)); }
    many.replaceChildren(table(["rule", "in the notebook", "in truth"], both.map(([n, a, b], i) => [i ? `average − ${num(width.value, 1)} × 2/√visits` : "highest average", num(a / n), num(b / n)])));
  });
  render();
  return frame("Game: a notebook of cafés", said, stage, el("div", {class: "cb-controls"}, next), so, el("div", {class: "cb-controls"}, width.node, run), many);
}

// ------------------------------------------------------------------ 2. the action that nobody tried
export function untried(page) {
  const TITLES = {expert: "the expert", careless: "a careless expert", random: "a random driver"};
  let name = "expert";
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p"), stage = el("div"), logs = Object.keys(TITLES);
  const first = slider("Starting value of every action", -20, 20, 2, 0, () => render());
  const buttons = logs.map(k => button(`Log of ${TITLES[k]}`, () => { name = k; render(); }));
  function render() {
    const {tried, driver, rows} = page.logs[name], [, best, promised, gets, blind] = rows.find(r => r[0] === first.value);
    buttons.forEach((b, i) => b.setAttribute("aria-pressed", logs[i] === name));
    const map = arrows(page, {s: 3, x: -10, c: 10}, Object.fromEntries(page.rooms.map((r, i) => [r, best[i]])));
    map.querySelectorAll(".arrow").forEach((mark, i) => { if (blind[i]) mark.setAttribute("style", "fill: #cc7a29"); });
    stage.replaceChildren(map);
    said.textContent = `The table promises ${num(promised)} points from room A. The robot gets ${num(gets)}.`;
    const rooms = page.rooms.filter((_, i) => blind[i]);
    more.textContent = `The log of ${TITLES[name]} holds ${tried} of 32 pairs of room and action, and its driver got ${num(driver)} points on average. ${rooms.length ? `Orange arrows are actions that are not in the log. They win in ${rooms.join(", ")}.` : "In every room an action from the log wins."}`;
  }
  render();
  return frame("The action that nobody tried", el("div", {class: "cb-controls"}, ...buttons), el("div", {class: "cb-controls"}, first.node), said, stage, more);
}
