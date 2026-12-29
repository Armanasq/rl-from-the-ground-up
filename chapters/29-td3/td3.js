// The interactive parts of chapter 29.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", GREY = "#8a8a8a";
const normal = random => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
const dot = (cx, cy, r, fill, more = {}) => svg("circle", {cx, cy, r, fill, ...more});
const controls = (...nodes) => el("div", {class: "cb-controls"}, ...nodes);
const GRID = Array.from({length: 201}, (_, i) => -1 + i / 100);
const curve = (f, X, Y, more) => svg("polyline", {fill: "none", "stroke-width": 2.5, points: GRID.map(a => `${X(a).toFixed(1)},${Y(f(a)).toFixed(1)}`).join(" "), ...more});
const axis = X => [line(30, 205, 410, 205), ...[-1, -0.5, 0, 0.5, 1].map(x => label(X(x), 224, num(x), {"text-anchor": "middle", "font-size": 13}))];

// ------------------------------------------------------------------ 1. choose the best promise
export function promiseGame(random = Math.random) {
  let best, critics, chosen, rounds, sums;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"}), many = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 230", role: "img", "aria-label": "The curve of a critic over the actions, with random errors. The numbers are in the text"});
  const where = slider("Your action", -1, 1, 0.01, 0, render);
  const wiggle = () => { const c = Array.from({length: 8}, () => 0.1 * normal(random)); return a => c.reduce((s, v, i) => s + v * (i % 2 ? Math.sin : Math.cos)((Math.floor(i / 2) + 1) * Math.PI * a), 0); };
  const truth = a => -((a - best) ** 2);
  const draw = () => { best = -0.5 + random(); critics = [wiggle(), wiggle()].map(w => a => truth(a) + w(a)); };
  const take = button("Take this action", () => { chosen = where.value; rounds.push([critics[0](chosen), truth(chosen)]); render(); });
  const next = button("Next critic", () => { draw(); chosen = null; where.set({value: 0}); render(); });
  const auto = button("Let an actor choose 1000 times", () => {
    sums = [0, 0, 0, 0];
    for (let i = 0; i < 1000; i++) {
      draw();
      const a = GRID.reduce((x, y) => critics[0](y) > critics[0](x) ? y : x), one = critics[0](a), two = critics[1](a);
      [one, two, Math.min(one, two), truth(a)].forEach((v, k) => { sums[k] += v / 1000; });
    }
    chosen = null;
    render();
  });
  function start() { rounds = []; sums = null; chosen = null; draw(); where.set({value: 0}); render(); }
  function render() {
    const X = x => 220 + 190 * x, Y = v => 60 - 90 * Math.max(-1.6, Math.min(0.6, v)), a = where.value, over = chosen !== null;
    const mean = k => rounds.reduce((s, r) => s + r[k], 0) / rounds.length;
    said.textContent = over ? `Promised ${num(critics[0](a))}, paid ${num(truth(a))}.` : `The critic promises ${num(critics[0](a))} for ${num(a)}.`;
    more.textContent = rounds.length ? `After ${rounds.length} ${rounds.length === 1 ? "choice" : "choices"} you were promised ${num(mean(0))} and paid ${num(mean(1))} on average.` : "The critic is right on average, and wrong by about 0.2 at every single action.";
    many.textContent = sums ? `An actor that takes the highest point was promised ${num(sums[0])} and paid ${num(sums[3])}. A second critic, with errors of its own, said ${num(sums[1])} about the same actions. The lower of the two was ${num(sums[2])}.` : "";
    take.disabled = over; next.disabled = !over;
    chart.replaceChildren(...axis(X), line(30, Y(0), 410, Y(0), {"stroke-dasharray": "4 4", "stroke-opacity": 0.5}), label(34, Y(0) - 5, "0", {"font-size": 13}), ...(over ? [curve(truth, X, Y, {stroke: ORANGE}), dot(X(a), Y(truth(a)), 7, ORANGE)] : []), curve(critics[0], X, Y, {stroke: BLUE}), dot(X(a), Y(critics[0](a)), 7, BLUE, {class: "robot"}));
    node.now = {promise: critics[0](a), truth: truth(a), sums};                  // read by the browser test
  }
  const node = frame("Game: the best promise", said, more, chart, controls(where.node, take, next), controls(auto, button("Start again", start)), many);
  start();
  return node;
}

// ------------------------------------------------------------------ 2. a narrow spike in the critic
export function spikeLab() {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 230", role: "img", "aria-label": "A critic with a narrow spike, and its average over nearby actions. The numbers are in the text"});
  const width = slider("Width of the spike", 0.02, 0.4, 0.01, 0.05, render), noise = slider("Noise in the target", 0, 0.4, 0.05, 0.2, render);
  const truth = a => -((a + 0.3) ** 2), critic = a => truth(a) + 0.8 * Math.exp(-(((a - 0.5) / width.value) ** 2) / 2);
  const smooth = a => {                                            // the average over a + noise, with the noise cut off at 0.5 as in TD3
    if (!noise.value) return critic(a);
    let total = 0, weight = 0;
    for (let z = -4; z <= 4.0001; z += 0.1) { const w = Math.exp(-z * z / 2), n = Math.max(-0.5, Math.min(0.5, z * noise.value)); total += w * critic(Math.max(-1, Math.min(1, a + n))); weight += w; }
    return total / weight;
  };
  function render() {
    const X = x => 220 + 190 * x, Y = v => 95 - 85 * Math.max(-1.25, Math.min(0.9, v)), top = GRID.reduce((x, y) => smooth(y) > smooth(x) ? y : x);
    said.textContent = `The spike promises ${num(critic(0.5))}, the average around it ${num(smooth(0.5))}.`;
    more.textContent = `In truth the action 0.5 pays ${num(truth(0.5))}, and the best action is −0.3. The highest point of the average is at ${num(top)}.`;
    chart.replaceChildren(...axis(X), curve(truth, X, Y, {stroke: GREY, "stroke-dasharray": "5 4"}), curve(critic, X, Y, {stroke: BLUE}), curve(smooth, X, Y, {stroke: ORANGE}), dot(X(top), Y(smooth(top)), 7, ORANGE));
    node.now = {top, spike: critic(0.5), average: smooth(0.5)};
  }
  const node = frame("A spike in the critic", said, more, chart, controls(width.node, noise.node));
  render();
  return node;
}
