// The interactive parts of chapter 23. data/parallel.json is written by validate.py.
import {drawMap, el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, num} from "../02-descent/descent.js"

const ROOMS = [..."ABCDEFGH"], ENDS = {s: "the socket", x: "the stairs", c: "the charger"};

function pick(list, random) {                                      // list of [probability, ...]
  let u = random(), k = 0;
  while (k < list.length - 1 && u > list[k][0]) { u -= list[k][0]; k += 1; }
  return list[k];
}

// ------------------------------------------------------------------ 1. one robot for a long time or many for a moment
export function batchGame(page, random = Math.random) {
  const moves = Object.keys(page.next.A), TOTAL = 64;
  const map = drawMap(page, "The flat with the number of moves made in each room. The numbers are in the text below");
  const dots = svg("g"), seen = {};
  for (const r of ROOMS) { const [x, y] = map.centre[r]; map.top.append(seen[r] = label(x, y + 8, "", {"text-anchor": "middle", "font-size": 28})); }
  map.top.append(dots);
  const crew = el("select", {"aria-label": "Robots"}, ...[1, 2, 4, 8, 16, 32, 64].map(k => el("option", {value: k}, `${k} robot${k > 1 ? "s" : ""}, ${TOTAL / k} move${k < TOTAL ? "s" : ""} each`)));
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  let timer;
  const begin = () => pick(ROOMS.map((r, i) => [page.share[i], r]), random)[1];
  const step = room => { const to = pick(page.next[room][moves[Math.floor(random() * 4)]], random)[1]; return to in ENDS ? "A" : to; };
  const error = counts => ROOMS.reduce((sum, r, i) => sum + (counts[r] / TOTAL - page.share[i]) ** 2, 0);
  const empty = () => Object.fromEntries(ROOMS.map(r => [r, 0]));
  const best = () => ROOMS.map((r, i) => `${r} ${Math.round(page.share[i] * TOTAL)}`).join(", ");
  const show = counts => ROOMS.forEach(r => { seen[r].textContent = counts[r]; });
  const lock = on => { one.disabled = many.disabled = crew.disabled = on; };
  function ready() {
    clearTimeout(timer); lock(false); show(empty()); dots.replaceChildren();
    said.textContent = "Collect 64 moves.";
    more.textContent = `The robots have been walking for a long time. In the long run, 64 moves would be made in these rooms: ${best()}.`;
  }
  function collect() {
    const K = +crew.value, T = TOTAL / K, counts = empty(), where = Array.from({length: K}, begin);
    lock(true);
    let t = 0;
    const tick = () => {
      dots.replaceChildren(...where.map(r => { const [x, y] = map.centre[r]; return svg("circle", {cx: x - 30 + 60 * random(), cy: y + 18 + 24 * random(), r: K > 8 ? 5 : 8, class: "robot"}); }));
      where.forEach((r, i) => { counts[r] += 1; where[i] = step(r); });
      t += 1; show(counts);
      said.textContent = `Move ${t} of ${T}.`;
      if (t < T) timer = setTimeout(tick, 70);
      else {
        lock(false);
        said.textContent = `${count(K, "robot")}: the squared error of the shares is ${num(error(counts), 3)}.`;
        more.textContent = `In the long run it would be ${best()}. One batch says little, so repeat it.`;
      }
    };
    tick();
  }
  function repeat() {
    const K = +crew.value, T = TOTAL / K; let sum = 0;
    for (let n = 0; n < 2000; n++) {
      const counts = empty();
      for (let k = 0; k < K; k++) { let r = begin(); for (let t = 0; t < T; t++) { counts[r] += 1; r = step(r); } }
      sum += error(counts);
    }
    const found = sum / 2000, exact = K * page.worth[T];
    dots.replaceChildren(); ROOMS.forEach(r => { seen[r].textContent = ""; });
    said.textContent = `2000 batches from ${count(K, "robot")}: the squared error is ${num(found, 4)} on average.`;
    more.textContent = `That is as good as ${num(page.alone / found, 0)} moves drawn independently. The equation of this section says ${num(exact, 1)}.`;
    node.found = page.alone / found; node.exact = exact;              // read by the browser test
  }
  const one = button("Collect 64 moves", collect), many = button("Collect 2000 batches", repeat);
  crew.addEventListener("change", ready);
  const node = frame("Who saw more of the flat", said, more, map.root, el("div", {class: "cb-controls"}, crew, one, many, button("Start again", () => { crew.value = 1; ready(); })));
  ready();
  return node;
}

// ------------------------------------------------------------------ 2. what may be learned from each row
export function logGame(page, random = Math.random) {
  const moves = Object.keys(page.next.A), v = Object.fromEntries(ROOMS.map((r, i) => [r, page.v[i]])), LIMIT = 4, ROWS = 8;
  const CHOICES = {"": "choose", next: "reward + V(next)", alone: "reward only", skip: "do not learn from it"};
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {}), list = el("div"), values = el("p");
  let rows, asked;
  const draw = () => {
    const log = []; let room = "A", age = 0, over = false;
    for (let t = 0; t < ROWS; t++) {
      const move = moves[Math.floor(random() * 4)];
      if (over) { log.push({room, move, reward: 0, to: "A", ended: false, stopped: false, right: "skip"}); room = "A"; age = 0; over = false; continue; }
      const [, to, reward] = pick(page.next[room][move], random);
      age += 1;
      const ended = to in ENDS, stopped = age >= LIMIT;
      log.push({room, move, reward, to, ended, stopped, right: ended ? "alone" : "next"});
      over = ended || stopped; room = to;
    }
    return log;
  };
  const target = row => row.right === "skip" ? null : row.reward + (row.right === "next" ? v[row.to] : 0);
  function start() {
    do rows = draw(); while (!rows.some(r => r.ended) || !rows.slice(0, -1).some(r => r.stopped && !r.ended));       // both kinds of end are in every log
    asked = rows.map((row, t) => {
      const answer = el("select", {"aria-label": `Row ${t + 1}`}, ...Object.entries(CHOICES).map(([value, name]) => el("option", {value}, name)));
      answer.addEventListener("change", tell);
      const note = el("span", {style: "flex: 1 1 100%"});
      const at = r => ENDS[r] ?? r;
      return {answer, note, node: el("div", {style: "display:flex; flex-wrap:wrap; gap:.2rem .8rem; align-items:center; border-top:1px solid currentColor; padding:.35rem 0"},
        el("span", {style: "flex: 1 1 15rem"}, `${t + 1}. ${at(row.room)}, ${row.move}, reward ${num(row.reward)}, next ${at(row.to)}` + (row.ended ? ", terminated" : "") + (row.stopped ? ", truncated" : "")), answer, note)};
    });
    list.replaceChildren(...asked.map(a => a.node));
    values.textContent = "The critic says " + ROOMS.map(r => `${r} ${num(v[r], 1)}`).join(", ") + ".";
    more.textContent = "";
    tell();
  }
  const tell = () => { const open = asked.filter(a => !a.answer.value).length; said.textContent = open ? `One robot, 8 rows, a clock of 4 moves. ${count(open, "row")} still to answer.` : "All rows have an answer."; check.disabled = open > 0; };
  function grade() {
    let good = 0;
    rows.forEach((row, t) => {
      const ok = asked[t].answer.value === row.right; good += ok;
      const why = row.right === "skip" ? "the run was over, so the button did nothing and the world only began again"
        : row.right === "alone" ? `nothing follows a real end, so the target is ${num(target(row), 1)}`
        : `${row.stopped ? "the clock stopped a robot that could have gone on, so " : ""}the target is ${num(row.reward)} ${v[row.to] < 0 ? "−" : "+"} ${num(Math.abs(v[row.to]), 1)} = ${num(target(row), 1)}`;
      asked[t].note.textContent = `${ok ? "Yes" : "No"}, ${why}.`;
    });
    said.textContent = `${good} of 8 rows are right.`;
    more.textContent = good === 8 ? "A program needs three signs per row for this: over before, terminated, truncated." : "Change the answers and check again.";
  }
  const check = button("Check", grade);
  const node = frame("Read the log of a robot", said, more, values, list, el("div", {class: "cb-controls"}, check, button("New log", start)));
  node.right = () => rows.map(r => r.right);                           // read by the browser test
  start();
  return node;
}
