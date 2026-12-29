// The interactive parts of chapter 43. data/actors.json is written by validate.py.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29";
const path = (points, more) => svg("polyline", {fill: "none", "stroke-width": 2.5, points: points.map(p => p.join(",")).join(" "), ...more});
const top = list => list.indexOf(Math.max(...list));

// ------------------------------------------------------------------ 1. follow the critic or stay with the log?
export const mixture = (state, page, alpha) => top(page.torques.map((a, i) => alpha * state.critic[i] / 10 / page.size - (a / 2 - state.logged / 2) ** 2));
export function follow(page) {
  let at, open, lost;
  const said = el("p", {class: "big", "aria-live": "polite"}), told = el("p"), so = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 250", role: "img", "aria-label": "What the critic says about every torque, with the logged torques; the numbers are also in the text"});
  const trust = slider("Trust in the critic", 0, 20, 0.5, 2, () => render());
  const go = button("Push", () => {
    const s = page.states[at], best = Math.max(...s.truth);
    open = true;
    lost.push([mixture(s, page, trust.value), mixture(s, page, 0), top(s.critic)].map(i => best - s.truth[i]));
    render();
  });
  const next = button("Next state", () => { at += 1; if (at === page.states.length) start(); else { open = false; render(); } });
  function start() { at = 0; open = false; lost = []; render(); }
  function render() {
    const s = page.states[at], i = mixture(s, page, trust.value);
    said.textContent = `The robot pushes with ${num(page.torques[i], 1)}. The critic promises ${num(s.critic[i], 0)} points.` + (open ? ` In truth this push is worth ${num(s.truth[i], 0)}, and the best one ${num(Math.max(...s.truth), 0)}.` : "");
    told.textContent = `State ${at + 1} of ${page.states.length}. The rod is ${num(Math.abs(s.angle), 0)} degrees from the top and turns with ${num(Math.abs(s.speed), 1)} radians per second. The driver of the log pushed with ${num(s.logged, 1)} here. The critic's favourite is ${num(page.torques[top(s.critic)], 1)}.`;
    const all = open ? [...s.critic, ...s.truth] : s.critic, low = Math.min(...all), high = Math.max(...all), pad = 0.12 * (high - low) + 0.5;
    const X = a => 60 + 90 * (a + 2), Y = v => 195 - 170 * (v - low + pad) / (high - low + 2 * pad);
    chart.replaceChildren(line(60, 200, 420, 200), ...[-2, -1, 0, 1, 2].map(a => label(X(a), 220, num(a), {"text-anchor": "middle"})), label(240, 240, "torque", {"text-anchor": "middle", "font-size": 14}),
      ...[low, high].map(v => label(54, Y(v) + 5, num(v, 0), {"text-anchor": "end", "font-size": 13})),
      ...s.near.map(a => line(X(a), 200, X(a), 190, {stroke: "currentColor", "stroke-width": 2})),
      path(page.torques.map((a, k) => [X(a), Y(s.critic[k])]), {stroke: ORANGE}), svg("circle", {cx: X(page.torques[i]), cy: Y(s.critic[i]), r: 6, fill: ORANGE}));
    if (open) chart.append(path(page.torques.map((a, k) => [X(a), Y(s.truth[k])]), {stroke: BLUE, "stroke-dasharray": "6 4"}), svg("circle", {cx: X(page.torques[i]), cy: Y(s.truth[i]), r: 6, fill: BLUE}));
    go.disabled = open; next.disabled = !open;
    next.textContent = at === page.states.length - 1 ? "Start again" : "Next state";
    const average = k => num(lost.reduce((sum, l) => sum + l[k], 0) / lost.length);
    so.textContent = lost.length ? `Points lost per push, over ${count(lost.length, "state")}. Your pushes ${average(0)}, always the driver's ${average(1)}, always the critic's favourite ${average(2)}.` : "";
  }
  start();
  return frame("Game: follow the critic or the log?", said, el("div", {class: "cb-controls"}, trust.node), told, chart,
    el("p", {}, "The orange line is the critic, a network trained on the log. The short marks at the bottom are the torques of the twelve most similar states of the log. After the push a dashed blue line shows the true values."),
    el("div", {class: "cb-controls"}, go, next), so);
}

// ------------------------------------------------------------------ 2. the balance
export function expectile(values, tau) {
  let low = Math.min(...values), high = Math.max(...values);
  for (let k = 0; k < 100; k++) {
    const m = (low + high) / 2, pull = values.reduce((sum, v) => sum + (v > m ? tau : 1 - tau) * (v - m), 0);
    if (pull > 0) low = m; else high = m;
  }
  return (low + high) / 2;
}
export function balance() {
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const tau = slider("τ", 0.5, 0.99, 0.01, 0.5, () => render()), best = slider("Value of the best action", 2, 10, 1, 6, () => render());
  const chart = svg("svg", {viewBox: "0 0 440 130", role: "img", "aria-label": "Four values on a line and the point where their pulls balance, also given in the text"});
  const X = v => 30 + 38 * v;
  const node = frame("Where the pulls balance", said, el("div", {class: "cb-controls"}, tau.node, best.node), chart, more);
  function render() {
    const values = [0, 1, 2, best.value], m = expectile(values, tau.value);
    const up = values.reduce((sum, v) => sum + (v > m ? tau.value * (v - m) : 0), 0);
    said.textContent = `The balance is at ${num(m)}. The average is ${num(values.reduce((a, b) => a + b) / 4)} and the largest value ${best.value}.`;
    more.textContent = `The values above pull up with ${num(tau.value)} times their distance, those below pull down with ${num(1 - tau.value)} times theirs. Both sides pull with ${num(up)}.`;
    chart.replaceChildren(line(X(0), 70, X(10), 70), ...[0, 2, 4, 6, 8, 10].map(v => label(X(v), 118, v, {"text-anchor": "middle"})),
      ...values.map(v => line(X(m), 70, X(v), 70, {stroke: v > m ? ORANGE : BLUE, "stroke-width": 1 + 9 * (v > m ? tau.value : 1 - tau.value), "stroke-opacity": 0.45})),
      ...values.map(v => svg("circle", {cx: X(v), cy: 70, r: 8, fill: v > m ? ORANGE : BLUE})),
      svg("polygon", {points: `${X(m)},78 ${X(m) - 10},98 ${X(m) + 10},98`, fill: "currentColor"}));
  }
  render();
  return node;
}
