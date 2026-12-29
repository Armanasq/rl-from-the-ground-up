// The interactive parts of chapter 51. data/groups.json holds exact shares of right answers of writer 0 and the exact noise of its slope for each group size.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a", TOTAL = 128, SIZES = [2, 4, 8, 16, 32];

// ------------------------------------------------------------------ 1. how to spend 128 answers
export function spend(page, random = Math.random) {
  let kind, size = 8, groups = null, run = 0;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), table = el("div");
  const chart = svg("svg", {viewBox: "0 0 440 236", role: "img", "aria-label": "One square for each of 128 answers, the answers to one sum side by side in a frame; the counts are in the text"});
  const kinds = [["Three digits", "three"], ["Three and four digits", "mixed"]].map(([name, key]) => [key, button(name, () => { kind = key; table.replaceChildren(); clear(); })]);
  const sizes = SIZES.map(k => [k, el("button", {"aria-label": `${k} answers for each sum`, onclick: () => { size = k; clear(); }}, k)]);
  const go = button("Write 128 answers", async () => {
    const all = page[kind].sums, mine = ++run;
    groups = Array.from({length: TOTAL / size}, (_, i) => { const half = all.length / 2, sum = all[(i % 2) * half + Math.floor(random() * half)]; return {q: sum.q, right: Array.from({length: size}, () => random() < sum.p)}; });
    for (const g of groups) g.shown = 0;
    for (let k = 1; k <= size && mine === run; k++) { groups.forEach(g => { g.shown = k; }); render(); await new Promise(r => setTimeout(r, Math.max(15, 320 / size))); }
  });
  const tell = button("Show the noise", () => {
    const row = page[kind];
    table.replaceChildren(el("p", {}, "So many answers are needed until the noise of the slope is as large as the slope itself."),
      el("table", {class: "table"}, el("thead", {}, el("tr", {}, el("th", {}, "answers for each sum"), el("th", {}, "answers needed"))), el("tbody", {}, ...SIZES.map(k => el("tr", {}, el("td", {}, k), el("td", {}, num(row.noise[k], 0)))))));
  });
  function clear() { run += 1; groups = null; render(); }
  const same = g => g.right.every(x => x === g.right[0]);
  function render() {
    kinds.forEach(([k, b]) => b.setAttribute("aria-pressed", k === kind)); sizes.forEach(([k, b]) => b.setAttribute("aria-pressed", k === size));
    const across = {2: 16, 4: 8, 8: 4, 16: 2, 32: 1}[size], wide = 13.4, parts = [];
    for (let i = 0; i < TOTAL / size; i++) {
      const g = groups?.[i], x0 = 6 + (i % across) * (428 / across), y0 = 6 + Math.floor(i / across) * 57, done = g && g.shown === size, off = done && same(g);
      const box = svg("g", {opacity: off ? 0.25 : 1});
      box.append(svg("rect", {x: x0, y: y0, width: 428 / across - 3, height: 50, rx: 3, fill: "none", stroke: GREY}));
      for (let k = 0; k < size; k++) { const seen = g && k < g.shown, right = seen && g.right[k]; box.append(svg("rect", {x: x0 + 1.2 + (k * (428 / across - 5)) / size, y: y0 + 6, width: (428 / across - 5) / size - 1.6, height: 38, rx: 1.5, fill: seen ? (right ? BLUE : ORANGE) : "none", stroke: seen ? "none" : GREY, "stroke-opacity": 0.4})); }
      parts.push(box);
    }
    chart.replaceChildren(...parts);
    node.size = size; node.groups = groups; node.kind = kind;
    if (!groups) { said.textContent = `${TOTAL / size} sums with ${size} answers each.`; more.textContent = "Each frame is a sum, each square an answer. A frame in which all answers are right, or all are wrong, will turn pale. Nothing can be compared there."; return; }
    if (groups[0].shown < size) return;
    const mixed = groups.filter(g => !same(g)).length;
    said.textContent = `${mixed} of ${groups.length} sums have right and wrong answers.`;
    const hard = groups.find(g => same(g) && !g.right[0]), easy = groups.find(g => same(g) && g.right[0]);
    more.textContent = [easy ? `All answers to ${easy.q} are right.` : "", hard ? `All answers to ${hard.q} are wrong.` : "", "Which size of a group would you choose for the training?"].filter(Boolean).join(" ");
  }
  const node = frame("How to spend 128 answers", el("div", {class: "cb-controls"}, ...kinds.map(k => k[1])), el("div", {class: "cb-controls"}, el("span", {}, "Answers for each sum"), ...sizes.map(k => k[1])), el("div", {class: "cb-controls"}, go, tell), said, chart, more, table);
  kind = "mixed"; clear();
  return node;
}

// ------------------------------------------------------------------ 2. what the scatter does to the weights
export function pull(share, group) {
  let total = 0, chance = (1 - share) ** group;                                  // chance of k right answers, starting with k = 0
  for (let k = 0; k <= group; k++) { total += chance * Math.sqrt(k * (group - k)); chance *= (group - k) / (k + 1) * share / (1 - share); }
  return total / (group * share * (1 - share));
}

export function scatter() {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), chart = svg("svg", {viewBox: "0 0 440 250", role: "img", "aria-label": "Curve of the pull over the share of right answers; the value at the chosen share is in the text"});
  const share = slider("Share of right answers in %", 1, 99, 1, 50, render), group = slider("Answers for each question", 2, 64, 1, 8, render);
  const reset = button("Start again", () => { share.set({min: 1, max: 99, step: 1, value: 50}); group.set({min: 2, max: 64, step: 1, value: 8}); render(); });
  const X = p => 44 + 380 * p, Y = v => 214 - 26 * v;
  function render() {
    const p = share.value / 100, g = group.value, k = Math.min(g - 1, Math.max(1, Math.round(p * g))), now = pull(p, g);
    const path = f => Array.from({length: 99}, (_, i) => `${i ? "L" : "M"}${X((i + 1) / 100).toFixed(1)},${Y(Math.min(7.8, f((i + 1) / 100))).toFixed(1)}`).join("");
    const mark = (x, y, t, more = {}) => { const m = svg("text", {x, y, "font-size": 13, fill: "currentColor", ...more}); m.textContent = t; return m; };
    chart.replaceChildren(...[0, 2, 4, 6].flatMap(v => [svg("line", {x1: 44, x2: 424, y1: Y(v), y2: Y(v), stroke: GREY, "stroke-opacity": 0.35}), mark(36, Y(v) + 4, v, {"text-anchor": "end"})]), ...[0, 50, 100].map(v => mark(X(v / 100), 232, `${v} %`, {"text-anchor": v === 100 ? "end" : "middle"})),
      svg("path", {d: path(() => 1 - 1 / g), fill: "none", stroke: GREY, "stroke-width": 1.5, "stroke-dasharray": "5 4"}), svg("path", {d: path(q => pull(q, g)), fill: "none", stroke: BLUE, "stroke-width": 2.2}), svg("circle", {cx: X(p), cy: Y(Math.min(7.8, now)), r: 5, fill: ORANGE}));
    said.textContent = `Pull ${num(now, 2)}, without the scatter ${num(1 - 1 / g, 2)}.`;
    more.textContent = `With ${k} right of ${g}, a right answer has the weight ${num(Math.sqrt((g - k) / k), 2)} and a wrong one ${num(-Math.sqrt(k / (g - k)), 2)}. All ${g} answers are right or all are wrong in ${num(100 * (p ** g + (1 - p) ** g), 1)} % of the groups.`;
    node.pull = now;
  }
  const node = frame("What the scatter does to the pull", el("div", {class: "cb-controls"}, share.node, group.node, reset), said, chart, more);
  render();
  return node;
}
