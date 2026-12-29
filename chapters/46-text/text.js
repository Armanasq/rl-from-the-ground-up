// The interactive parts of chapter 46. The small language model runs in the page. Its weights are data/writer.json, the numbers of the pupils data/text.json.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", TOKENS = "0123456789+=,.?<> ", END = TOKENS.indexOf("."), WIDTH = 40, HEADS = 4;
const percent = p => p >= 0.9995 ? "100 %" : p < 0.0005 ? "below 0.1 %" : `${num(100 * p, 1)} %`;

// ------------------------------------------------------------------ the transformer of scratch.py
export function brain(file) {
  const bytes = Uint8Array.from(atob(file.data), c => c.charCodeAt(0)), half = new Uint16Array(bytes.buffer), w = {};
  const float = h => { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023; return s * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * m / 1024); };
  let at = 0;
  for (const [name, count] of file.shapes) { w[name] = Float32Array.from(half.subarray(at, at + count), float); at += count; }
  const size = w["norm.weight"].length, blocks = file.shapes.filter(([n]) => n.endsWith("mix.bias")).length, part = size / HEADS;
  const linear = (name, x) => { const W = w[name + ".weight"], b = w[name + ".bias"], out = new Float32Array(b.length); for (let i = 0; i < b.length; i++) { let sum = b[i]; for (let j = 0, r = i * x.length; j < x.length; j++) sum += W[r + j] * x[j]; out[i] = sum; } return out; };
  const norm = (name, x) => { const mean = x.reduce((a, b) => a + b, 0) / size, sd = Math.sqrt(x.reduce((a, b) => a + (b - mean) ** 2, 0) / size + 1e-5); return x.map((v, i) => (v - mean) / sd * w[name + ".weight"][i] + w[name + ".bias"][i]); };
  // one more token; the cache holds the keys and values of all tokens before it
  function read(cache, token) {
    const place = cache.length, seen = [], kept = [];
    let x = Float32Array.from({length: size}, (_, i) => w["token.weight"][token * size + i] + w["place.weight"][place * size + i]);
    for (let b = 0; b < blocks; b++) {
      const all = linear(`blocks.${b}.qkv`, norm(`blocks.${b}.norm1`, x)), q = all.subarray(0, size), k = all.slice(size, 2 * size), v = all.slice(2 * size), mixed = new Float32Array(size);
      kept.push([k, v]);
      const past = [...cache.map(c => c[b]), [k, v]];
      seen.push([...Array(HEADS)].map((_, h) => {
        const fit = past.map(([key]) => { let s = 0; for (let i = h * part; i < (h + 1) * part; i++) s += q[i] * key[i]; return s / Math.sqrt(part); });
        const weights = softmax(fit);
        past.forEach(([, value], t) => { for (let i = h * part; i < (h + 1) * part; i++) mixed[i] += weights[t] * value[i]; });
        return weights;
      }));
      const y = linear(`blocks.${b}.mix`, mixed);
      x = x.map((a, i) => a + y[i]);
      const z = linear(`blocks.${b}.down`, linear(`blocks.${b}.up`, norm(`blocks.${b}.norm2`, x)).map(a => Math.max(0, a)));
      x = x.map((a, i) => a + z[i]);
    }
    return {cache: [...cache, kept], logits: [...linear("out", norm("norm", x))], seen};
  }
  const readAll = text => { let state = {cache: []}; for (const c of text) state = read(state.cache, TOKENS.indexOf(c)); return state; };
  return {read, readAll};
}
export function softmax(x) { const top = Math.max(...x), e = x.map(v => Math.exp(v - top)), sum = e.reduce((a, b) => a + b, 0); return e.map(v => v / sum); }
const chances = (logits, temperature) => { if (temperature > 0) return softmax(logits.map(v => v / temperature)); const best = logits.indexOf(Math.max(...logits)); return logits.map((_, i) => +(i === best)); };
const draw = (p, random) => { let u = random(); for (let i = 0; i < p.length; i++) if ((u -= p[i]) < 0) return i; return p.indexOf(Math.max(...p)); };

// ------------------------------------------------------------------ the homework
export const careless = (a, b) => { let total = 0, place = 1; while (a >= 10 || b >= 10) { total += (a + b) % 10 * place; a = Math.floor(a / 10); b = Math.floor(b / 10); place *= 10; } return total + (a + b) * place; };
export const worked = (a, b) => [...String(Math.max(a, b))].map((_, i, all) => 10 ** (all.length - 1 - i)).map(p => Math.floor(a / p) * p + Math.floor(b / p) * p).join(",");
export const heldOut = (a, b) => (a * 7919 + b * 104729) % 1000003 % 10 === 0;
function pupils(a, b) {
  const right = String(a + b), wrong = String(careless(a, b)), out = new Map();
  for (const [text, share] of [[wrong, 0.5], [right, 0.15], [worked(a, b), 0.15], [`${wrong},${right}`, 0.1], [`${right},${wrong}`, 0.1]]) out.set(text + ".", (out.get(text + ".") || 0) + share);
  return out;
}
const isRight = (a, b, answer) => answer.endsWith(".") && answer.slice(0, -1).split(",").at(-1) === String(a + b);

// ------------------------------------------------------------------ 1. one character at a time
export function writeAlong(model, random = Math.random) {
  let a, b, state, text, steps, tally = {done: 0, right: 0}, byHand;
  const A = el("input", {type: "number", min: 100, max: 999, value: 348, "aria-label": "First number"}), B = el("input", {type: "number", min: 100, max: 999, value: 286, "aria-label": "Second number"});
  const said = el("p", {"aria-live": "polite"}), page = el("p", {class: "big", style: "font-family: monospace; min-height: 2.2rem"}), trail = el("p"), record = el("p"), answer = el("div", {"aria-live": "polite"});
  const choices = el("div", {class: "cb-controls", role: "group", "aria-label": "The most probable next characters"});
  const over = () => steps.length && (steps.at(-1)[0] === END || text.length >= WIDTH);
  function add(token) {
    const p = softmax(state.logits)[token];
    steps.push([token, p]); text += TOKENS[token];
    if (!over()) state = model.read(state.cache, token);
    else if (!byHand) { tally.done += 1; tally.right += isRight(a, b, text.split("=").slice(1).join("=")); }
  }
  const one = button("Let it draw one character", () => { add(draw(softmax(state.logits), random)); render(); });
  const all = button("Let it finish", () => { while (!over()) add(draw(softmax(state.logits), random)); render(); });
  const show = button("Show the pupils' answers", () => {
    const rows = [...pupils(a, b)].map(([t, share]) => { let s = model.readAll(`${a}+${b}=`), p = 1; [...t].forEach((c, i) => { p *= softmax(s.logits)[TOKENS.indexOf(c)]; if (i < t.length - 1) s = model.read(s.cache, TOKENS.indexOf(c)); }); return [t, isRight(a, b, t) ? "right" : "wrong", percent(share), percent(p)]; });
    answer.replaceChildren(el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["answer", "", "pupils", "the writer"].map(t => el("th", {}, t)))), el("tbody", {}, ...rows.map(r => el("tr", {}, ...r.map(t => el("td", {}, t)))))));
  });
  function start() {
    [a, b] = [A, B].map(i => Math.min(999, Math.max(100, Math.round(+i.value) || 100))); A.value = a; B.value = b;
    text = `${a}+${b}=`; steps = []; byHand = false; state = model.readAll(text); answer.replaceChildren(); render();
  }
  for (const i of [A, B]) i.addEventListener("change", start);
  function render() {
    page.textContent = text + (over() ? "" : "▁");
    const p = softmax(state.logits), order = p.map((v, i) => [v, i]).sort((x, y) => y[0] - x[0]).filter(([v], i) => i < 2 || (i < 5 && v >= 0.0005));
    choices.replaceChildren(...(over() ? [] : order.map(([v, i]) => el("button", {onclick: () => { byHand = true; add(i); render(); }, "aria-label": `Write ${TOKENS[i]}, probability ${percent(v)}`, style: `background: linear-gradient(to top, color-mix(in srgb, ${BLUE} 40%, transparent) ${100 * v}%, transparent ${100 * v}%)`}, el("b", {}, TOKENS[i]), ` ${percent(v)}`))));
    const whole = steps.reduce((x, s) => x * s[1], 1), ok = over() && isRight(a, b, text.split("=").slice(1).join("="));
    said.textContent = over() ? `The answer is finished, and it is ${ok ? "right" : `wrong. ${a} + ${b} = ${a + b}`}.` : "The buttons show how probable the writer finds each next character. Press one to choose it yourself, or let the writer draw.";
    trail.textContent = steps.length ? `Probability of ${over() ? "this answer" : "what is written so far"}: ${steps.map(s => num(s[1], 3)).join(" × ")} = ${num(whole, 3)}` : "Nothing is written yet.";
    record.textContent = tally.done ? `Drawn by the writer alone: ${tally.right} of ${tally.done} right.` : "";
    one.disabled = all.disabled = over();
  }
  start();
  return frame("A writer of answers", el("div", {class: "cb-controls"}, el("label", {}, A), " + ", el("label", {}, B)), page, said, choices, el("div", {class: "cb-controls"}, one, all, button("Same problem again", start), show), trail, record, answer);
}

// ------------------------------------------------------------------ 2. where does a place look?
export function lookBack(model) {
  const texts = ["348+286=500,620,634.", "348+286=524,634.", "137+542=600,670,679."];
  let maps, text;
  const pick = el("select", {"aria-label": "Text"}, ...texts.map(t => el("option", {value: t}, t)));
  const said = el("p", {"aria-live": "polite"}), row = svg("svg", {viewBox: "0 0 640 92", role: "img", "aria-label": "The text; dark places get much attention. The largest shares are given in words below", style: "max-width: 100%"});
  const place = slider("Place", 1, 20, 1, 13, render), block = slider("Block", 1, 3, 1, 1, render), head = slider("Head", 1, 4, 1, 1, render);
  function read() { text = pick.value; let s = {cache: []}; maps = [...text].map(c => (s = model.read(s.cache, TOKENS.indexOf(c))).seen); place.set({max: text.length - 1}); render(); }
  pick.addEventListener("change", read);
  function render() {
    if (!maps) return;
    const now = Math.min(place.value, text.length - 1) - 1, shares = maps[now][block.value - 1][head.value - 1], wide = 640 / texts[0].length;
    row.replaceChildren(...[...text].flatMap((c, i) => [svg("rect", {x: i * wide + 1, y: 14, width: wide - 2, height: 44, fill: ORANGE, "fill-opacity": i <= now ? shares[i] : 0, stroke: "currentColor", "stroke-opacity": i === now ? 1 : 0.2, "stroke-width": i === now ? 2.5 : 1}),
      svg("text", {x: (i + 0.5) * wide, y: 45, "text-anchor": "middle", "font-size": 24, opacity: i <= now ? 1 : 0.3}, c), svg("text", {x: (i + 0.5) * wide, y: 78, "text-anchor": "middle", "font-size": 13, opacity: 0.7}, i + 1)]));
    const top = shares.map((v, i) => [v, i]).sort((x, y) => y[0] - x[0]).slice(0, 3).filter(([v]) => v >= 0.05);
    said.textContent = `Place ${now + 1} holds “${text[now]}” and has to predict “${text[now + 1]}”. It looks at ` + top.map(([v, i]) => `“${text[i]}” in place ${i + 1} (${Math.round(100 * v)} %)`).join(", ") + ".";
  }
  read();
  return frame("Where a place looks", el("div", {class: "cb-controls"}, el("label", {}, "Text ", pick), place.node, block.node, head.node), row, said);
}

// ------------------------------------------------------------------ 3. temperature
export function manyAnswers(model, page, random = Math.random) {
  const KINDS = ["right, short", "forgot the carries", "worked, right", "two answers, last right", "two answers, last wrong", "something else"], FIRST = page.shares;
  let counts, total, right, busy = false;
  const said = el("p", {class: "big", "aria-live": "polite"}), sample = el("p", {style: "font-family: monospace"}), answer = el("div");
  const chart = svg("svg", {viewBox: "0 0 440 200", role: "img", "aria-label": "Share of each kind of answer; the share of right answers is given in the text"});
  const heat = slider("Temperature", 0, 4, 0.25, 1, () => start());
  function kind(a, b, t) {
    const r = String(a + b), w = String(careless(a, b)), n = t.slice(0, -1);
    return n === r ? 0 : n === w ? 1 : n === worked(a, b) ? 2 : n === `${w},${r}` ? 3 : n === `${r},${w}` ? 4 : 5;
  }
  function one() {
    let a, b;
    do { a = 100 + Math.floor(900 * random()); b = 100 + Math.floor(900 * random()); } while (!heldOut(a, b));
    let s = model.readAll(`${a}+${b}=`), t = "";
    while (t.length < WIDTH - 8) { const i = draw(chances(s.logits, heat.value), random); t += TOKENS[i]; if (i === END) break; s = model.read(s.cache, i); }
    counts[kind(a, b, t)] += 1; total += 1; right += isRight(a, b, t);
    sample.textContent = `${a}+${b}=${t}`;
  }
  const go = button("Write 100 answers", async () => { busy = true; render(); for (let i = 0; i < 100 && busy; i++) { one(); if (i % 5 === 4) { render(); await new Promise(r => setTimeout(r, 0)); } } busy = false; render(); });
  const show = button("Show measured numbers", () => { answer.replaceChildren(el("table", {class: "table"}, el("thead", {}, el("tr", {}, el("th", {}, "temperature"), el("th", {}, "right answers"))), el("tbody", {}, ...page.temperature.map(([t, r]) => el("tr", {}, el("td", {}, num(t)), el("td", {}, `${num(100 * r, 1)} %`)))))); });
  const start = () => { busy = false; counts = KINDS.map(() => 0); total = right = 0; sample.textContent = ""; render(); };
  function render() {
    chart.replaceChildren(...KINDS.flatMap((name, i) => { const y = 24 + 28 * i, v = total ? counts[i] / total : 0; return [label(4, y + 5, name, {"font-size": 13}), svg("rect", {x: 170, y: y - 7, width: 220 * v, height: 15, fill: [0, 2, 3].includes(i) ? BLUE : ORANGE}), line(170 + 220 * FIRST[i], y - 10, 170 + 220 * FIRST[i], y + 11, {"stroke-width": 2}), label(396, y + 5, total ? `${Math.round(100 * v)} %` : "", {"font-size": 13})]; }), label(170, 194, "upright mark: the share among the pupils", {"font-size": 12}));
    said.textContent = total ? `${right} of ${total} answers are right, ${Math.round(100 * right / total)} %.` : "Do you expect more or fewer right answers at a low temperature?";
    go.disabled = busy;
  }
  start();
  return frame("One hundred answers", el("div", {class: "cb-controls"}, heat.node, go, button("Start again", start), show), said, sample, chart, answer);
}
