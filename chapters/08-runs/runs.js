// The interactive parts of chapter 08. data/cards.json is written by scratch.py and checked by validate.py.
import {el, frame, signed, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const draw = () => Math.min(10, 1 + Math.floor(13 * Math.random()));
const add = ([total, soft], card) => {                            // an ace counts 11 as long as that is not too much
  total += card;
  if (card === 1 && total + 10 <= 21) return [total + 10, true];
  return total > 21 && soft ? [total - 10, false] : [total, soft];
};
const sum = cards => cards.reduce(add, [0, false]);
const at = (total, dealer, soft) => (soft ? 100 : 0) + (total - 12) * 10 + dealer - 1;     // the place in the lists of cards.json
const show = card => card === 1 ? "ace" : String(card);

// ------------------------------------------------------------------ 1. the card game
export function cardGame(page) {
  let mine, dealer, over, choices = [], results = [];
  const said = el("p", {class: "big", "aria-live": "polite"}), table = el("p", {"aria-live": "polite"}), score = el("p"), verdict = el("p", {"aria-live": "polite"});
  const hit = button("Take a card", () => { note("hit"); mine.push(draw()); if (sum(mine)[0] > 21) end(-1, `Your sum is ${sum(mine)[0]}, which is more than 21. You lose.`); else render(); });
  const stick = button("Stop", () => {
    note("stick");
    while (sum(dealer)[0] < 17) dealer.push(draw());
    const [a] = sum(mine), [b] = sum(dealer);
    end(b > 21 || a > b ? 1 : a < b ? -1 : 0, `The dealer has ${dealer.map(show).join(", ")}, which makes ${b}. ` + (b > 21 ? "That is too much. You win." : a > b ? "You win." : a < b ? "You lose." : "Nobody wins."));
  });
  const next = button("Next hand", deal), tell = button("How well did I choose?", judge);
  const again = button("Start again", () => { choices = []; results = []; verdict.textContent = ""; deal(); });
  function note(action) { const [total, soft] = sum(mine); choices.push([at(total, dealer[0], soft), action, `${total}${soft ? " with an ace as 11" : ""} against ${show(dealer[0])}`]); }
  function deal() { mine = []; while (sum(mine)[0] < 12) mine.push(draw()); dealer = [draw()]; over = false; render(); }
  function end(result, text) { results.push(result); over = true; render(text); }
  function judge() {
    const lost = choices.map(([i, a, name]) => [Math.max(page.stick[i], page.hit[i]) - page[a][i], a, name]), bad = lost.filter(x => x[0] > 0), worst = bad.reduce((a, b) => b[0] > a[0] ? b : a, [0]);
    verdict.textContent = `${count(choices.length, "choice")}, ${choices.length - bad.length} of them the best possible.` + (bad.length ? ` The most expensive one was to ${worst[1] === "hit" ? "take a card" : "stop"} with ${worst[2]}. It costs ${num(worst[0])} points on average.` : "")
      + ` The best rule brings ${num(page.best)} per hand, so the dealer wins in the long run whatever you do.`;
  }
  function render(text) {
    const [total, soft] = sum(mine);
    said.textContent = text ?? `Your sum is ${total}${soft ? ", with the ace counted as 11" : ""}. The dealer shows ${dealer[0] === 1 ? "an ace" : dealer[0]}.`;
    table.textContent = `Your cards: ${mine.map(show).join(", ")}.`;
    hit.disabled = stick.disabled = over; next.disabled = !over; tell.disabled = !choices.length;
    const wins = results.filter(r => r > 0).length, losses = results.filter(r => r < 0).length;
    score.textContent = `${count(results.length, "hand")} finished: ${wins} won, ${losses} lost, ${results.length - wins - losses} equal. Total ${signed(wins - losses)}.`;
  }
  deal();
  return frame("Game: closer to 21 than the dealer", said, table, el("div", {class: "cb-controls"}, hit, stick, next), score, el("div", {class: "cb-controls"}, tell, again), verdict);
}

// ------------------------------------------------------------------ 2. one number decides the rule
export function thresholds(page) {
  let soft = false;
  const said = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 330", role: "img", "aria-label": "Exact average result from every state under the chosen rule, own sum upwards, card of the dealer to the right"});
  const from = slider("Stop from a sum of", 12, 21, 1, 20, () => render());
  const tabs = [["Without an ace as 11", false], ["With an ace as 11", true]].map(([text, on]) => button(text, () => { soft = on; render(); }));
  function render() {
    const rule = page.rules[from.value];
    tabs.forEach((b, i) => b.setAttribute("aria-pressed", soft === (i === 1)));
    chart.replaceChildren(label(4, 14, "own sum", {"font-size": 13}), label(436, 326, "card of the dealer", {"text-anchor": "end", "font-size": 13}));
    for (let t = 12; t < 22; t++) {
      chart.append(label(34, 42 + (21 - t) * 27, t, {"text-anchor": "end", "font-size": 14}));
      for (let d = 1; d < 11; d++) {
        const v = rule.values[at(t, d, soft)], x = 40 + (d - 1) * 40, y = 24 + (21 - t) * 27;
        chart.append(svg("rect", {x, y, width: 39, height: 26, fill: v < 0 ? "#cc7a29" : "#2f7ab8", "fill-opacity": Math.min(0.75, Math.abs(v))}), label(x + 20, y + 18, num(v, 1), {"text-anchor": "middle", "font-size": 13}));
        if (t === 12) chart.append(label(x + 20, 309, d === 1 ? "A" : d, {"text-anchor": "middle", "font-size": 14}));
      }
    }
    said.textContent = `Stopping from ${from.value} on brings ${num(rule.worth, 3)} per hand. The best rule brings ${num(page.best, 3)}.`;
  }
  render();
  return frame("One number decides the rule", el("div", {class: "cb-controls"}, from.node, ...tabs), chart, said);
}

// ------------------------------------------------------------------ 3. weighted results that do not settle
export function loopRuns() {
  let n, total, counted, top, trace;
  const said = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 230", role: "img", "aria-label": "Average weighted result against the number of runs; the last value is given in the text"});
  const run = () => { let w = 1; while (Math.random() < 0.5) { w *= 2; if (Math.random() < 0.1) return w; } return 0; };
  const go = many => { for (let k = 0; k < many; k++) { const w = run(); n++; total += w; counted += w > 0; if (w > top) top = w; if (n < 200 || n % Math.ceil(n / 200) === 0) trace.push([n, total / n]); } render(); };
  const start = () => { n = total = counted = top = 0; trace = []; render(); };
  function render() {
    const X = v => 40 + 63 * Math.log10(v), Y = v => 190 - 55 * Math.min(v, 3.2);
    chart.replaceChildren(...[0, 1, 2, 3].flatMap(v => [line(40, Y(v), 430, Y(v), {"stroke-opacity": v === 1 ? 1 : .2, "stroke-dasharray": v === 1 ? "6 4" : ""}), label(32, Y(v) + 5, v, {"text-anchor": "end"})]),
      ...[1, 100, 10000, 1000000].map(v => label(X(v), 210, v.toLocaleString("en").replaceAll(",", " "), {"text-anchor": v === 1000000 ? "end" : "middle", "font-size": 14})), label(430, 226, "runs", {"text-anchor": "end", "font-size": 14}),
      svg("polyline", {fill: "none", stroke: "#cc7a29", "stroke-width": 2, points: trace.map(([k, v]) => `${X(k)},${Y(v)}`).join(" ")}));
    said.textContent = n ? `${count(n, "run")}, ${counted} with a weight above 0. The average is ${num(total / n)}. The largest single result is ${top}, and it alone adds ${num(top / n)} to the average.` : "The true value is 1, the dashed line.";
  }
  start();
  return frame("An average that does not settle", chart, said, el("div", {class: "cb-controls"}, button("10 runs", () => go(10)), button("1000 runs", () => go(1000)), button("100 000 runs", () => go(100000)), button("Start again", start)));
}
