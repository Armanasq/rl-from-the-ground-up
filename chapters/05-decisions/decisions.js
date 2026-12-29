// The interactive parts of chapter 05. data/decisions.json is written by scratch.py and checked by validate.py.
import {drawMap, el, frame, signed, svg} from "../00-the-problem/world.js"
import {button, count, label, num, slider} from "../02-descent/descent.js"

const ARROW = {up: "↑", down: "↓", left: "←", right: "→"}, ROOMS = [..."ABCDEFGH"], ENDS = [..."sxc"];
const AT = {s: "at the socket", x: "on the stairs", c: "at the charger"};

const pay = (o, from, to) => o[to] !== undefined && ENDS.includes(to) ? o[to] : o.move + (to === "C" && from !== "C" ? o.bonus : 0);
// The best action per room when `moves` moves are left, by counting backwards; the last entry is the longest plan.
export function plan(page, offer, moves) {
  let worth = Object.fromEntries([...ROOMS, ...ENDS].map(k => [k, 0]));
  const plans = [];
  for (let k = 0; k < moves; k++) {
    const next = {...worth}, best = {};
    for (const room of ROOMS) {
      let top = -Infinity;
      for (const [action, ways] of Object.entries(page.next[room])) {
        const v = ways.reduce((sum, [p, to]) => sum + p * (pay(offer, room, to) + worth[to]), 0);
        if (v > top + 1e-9) { top = v; best[room] = action; }
      }
      next[room] = top;
    }
    worth = next; plans.push({best, worth});
  }
  return plans;
}
export function outcome(page, best) {                             // where the runs from A end, and how long they take
  let where = {A: 1}, length = 0;
  const ends = {s: 0, x: 0, c: 0};
  for (let k = 0; k < 3000; k++) {
    const after = {};
    for (const [room, w] of Object.entries(where)) {
      length += w;
      for (const [p, to] of page.next[room][best[room]]) { if (to in ends) ends[to] += w * p; else after[to] = (after[to] ?? 0) + w * p; }
    }
    where = after;
  }
  const most = ENDS.reduce((a, b) => ends[b] > ends[a] ? b : a);
  return {ends, length, answer: length > 40 ? "o" : most};
}
export function arrows(page, offer, best, worth) {
  const map = drawMap(page, "The flat with the best action in every room, also given in the text");
  for (const [k, v] of Object.entries({s: offer.s, x: offer.x, c: offer.c})) map.cells[k].querySelectorAll("text")[1].textContent = signed(v);
  for (const room of ROOMS) {
    const [x, y] = map.centre[room];
    map.top.append(label(x, y + (worth ? 6 : 14), ARROW[best[room]] ?? best[room], {"text-anchor": "middle", "font-size": 42, class: "arrow"}));
    if (worth) map.top.append(label(x, y + 40, num(worth[room], 1), {"text-anchor": "middle", "font-size": 19}));
  }
  return map.root;
}
const describe = ({ends, length, answer}) => answer === "o" ? `It goes round and round, for ${length > 2000 ? "ever" : `${Math.round(length)} moves on average until it falls`}.`
  : `Its runs end ${ENDS.filter(k => ends[k] >= 0.005).sort((a, b) => ends[b] - ends[a]).map(k => `${AT[k]} (${Math.round(100 * ends[k])} %)`).join(", ")}.`;
const WHY = ["The way to the charger is two moves longer than the one to the socket and pays 7 more.",
  "Without slips the charger would still win, with 10 − 12 = −2 against 3 − 6 = −3. But every slip costs another 3, and the long way has more of them.",
  "Reaching an end stops the pay, so the robot stays away from all three.",
  "A fall still ends the run without the 10 points of the charger.",
  "Leaving C and coming back costs 2 and pays 3.",
  "Without slips both ways would bring 6, as 8 − 2 and 10 − 4. The long way has more slips."];

// ------------------------------------------------------------------ 1. what will it do?
export function rewardGame(page) {
  const choices = {c: "To the charger", s: "To the socket", x: "Down the stairs", o: "Round in circles"};
  let round = 0, right = 0, open = false;
  const note = el("p", {class: "big", "aria-live": "polite"}), numbers = el("p"), said = el("p", {"aria-live": "polite"}), score = el("p"), stage = el("div");
  const buttons = Object.entries(choices).map(([k, text]) => button(text, () => reveal(k)));
  const next = button("Next", () => { if (round === page.offers.length - 1) { round = 0; right = 0; } else round += 1; open = false; render(); });
  function reveal(choice) {
    const offer = page.offers[round], {best} = plan(page, offer, 300).at(-1), result = outcome(page, best);
    open = true; right += choice === result.answer;
    render();
    said.textContent = `${choice === result.answer ? "Right" : "Wrong"}. ${describe(result)} ${WHY[round]}`;
    stage.replaceChildren(arrows(page, offer, best));
    if (round === page.offers.length - 1) next.textContent = "Play again";
  }
  function render() {
    const o = page.offers[round];
    note.textContent = `${o.note}.`;
    numbers.textContent = `Every move ${signed(o.move) || 0}, charger ${signed(o.c)}, socket ${signed(o.s)}, stairs ${signed(o.x) || 0}${o.bonus ? `, and ${signed(o.bonus)} for entering room C` : ""}. Where does the robot go from A?`;
    said.textContent = ""; next.textContent = "Next"; next.disabled = !open; buttons.forEach(b => b.disabled = open);
    score.textContent = `Round ${round + 1} of ${page.offers.length}, ${right} right so far`;
    if (!open) stage.replaceChildren(drawMap(page, "The flat").root);
    if (!open) stage.querySelectorAll("text").forEach(t => { if (/^[+−]\d+$/.test(t.textContent)) t.textContent = ""; });
  }
  const node = frame("Game: what will the robot do", note, numbers, el("div", {class: "cb-controls"}, ...buttons), said, stage, el("div", {class: "cb-controls"}, next), score);
  render();
  return node;
}

// ------------------------------------------------------------------ 2. moves left
export function clock(page) {
  const offer = page.offers[0], plans = plan(page, offer, 12), said = el("p", {"aria-live": "polite"}), stage = el("div");
  const left = slider("Moves left", 1, 12, 1, 12, () => render());
  function render() {
    const {best, worth} = plans[left.value - 1];
    stage.replaceChildren(arrows(page, offer, best, worth));
    said.textContent = `With ${count(left.value, "move")} left, the best action in A is ${best.A} and brings ${num(worth.A)} on average.`;
  }
  render();
  return frame("The clock", el("div", {class: "cb-controls"}, left.node), stage, said);
}

// ------------------------------------------------------------------ 3. your own rewards
export function designer(page) {
  const said = el("p", {"aria-live": "polite"}), stage = el("div");
  const s = {move: slider("Every move", -10, 2, 0.5, -1, () => render()), c: slider("Charger", 0, 20, 1, 10, () => render()), s: slider("Socket", -5, 20, 1, 3, () => render()),
    x: slider("Stairs", -50, 20, 1, -10, () => render()), bonus: slider("Entering C", 0, 5, 0.5, 0, () => render())};
  function render() {
    const offer = Object.fromEntries(Object.entries(s).map(([k, v]) => [k, v.value])), {best} = plan(page, offer, 300).at(-1);
    stage.replaceChildren(arrows(page, offer, best)); said.textContent = describe(outcome(page, best));
  }
  render();
  return frame("Your own rewards", el("div", {class: "cb-panels"}, el("div", {class: "cb-controls"}, ...Object.values(s).map(v => v.node)), stage), said);
}
