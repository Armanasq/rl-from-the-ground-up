// The interactive parts of chapter 16. They compute everything here; validate.py computes the same numbers and tests/test_browser_16.py compares.
import {el, frame, svg} from "../00-the-problem/world.js"
import {button, count, label, line, num, slider} from "../02-descent/descent.js"

const BLUE = "#2f7ab8", ORANGE = "#cc7a29", best = row => row.indexOf(Math.max(...row)), mean = row => row.reduce((a, b) => a + b, 0) / row.length;

// ------------------------------------------------------------------ 1. a ring of rooms in which nothing can be earned
export function ringGame(random = Math.random) {
  const ROOMS = 12, ERROR = 0.1, GAMMA = 0.99;
  let q, sweeps, path;
  const said = el("p", {class: "big", "aria-live": "polite"}), more = el("p", {"aria-live": "polite"});
  const chart = svg("svg", {viewBox: "0 0 440 210", role: "img", "aria-label": "What the table promises for the 12 rooms, and the average promise after every sweep; the last average is given in the text"});
  const guess = slider("Your guess for the promise after 500 sweeps", 0, 10, 0.1, 0), actions = slider("Actions in every room", 1, 10, 1, 4, () => start()), second = el("input", {type: "checkbox"});
  second.addEventListener("change", () => start());
  const table = () => [...Array(ROOMS)].map(() => Array(actions.value).fill(0));
  const promise = r => second.checked ? q[1][r][best(q[0][r])] : Math.max(...q[0][r]);
  function sweep() {                                             // table t chooses the best action of the next room, table j says what it is worth
    q = [0, 1].map(t => q[t].map((_, r) => {
      const next = (r + 1) % ROOMS, j = second.checked ? 1 - t : t, value = GAMMA * q[j][next][best(q[t][next])];
      return q[t][r].map(() => value + ERROR * (2 * random() - 1));
    }));
    sweeps += 1;
    path.push(mean([...Array(ROOMS).keys()].map(promise)));
  }
  const go = n => () => { for (let i = 0; i < n; i++) sweep(); render(); };
  const start = () => { q = [table(), table()]; sweeps = 0; path = [0]; render(); };
  function render() {
    const top = 10, Y = v => 175 - 150 * Math.max(-0.1, Math.min(1.1, v / top)), X = i => 235 + 195 * i / Math.max(500, sweeps), every = Math.max(1, Math.floor(path.length / 200));
    chart.replaceChildren(line(20, Y(0), 200, Y(0)), line(235, Y(0), 432, Y(0)), label(20, 14, "promise per room"), label(235, 14, "average promise"),
      ...[5, 10].flatMap(v => [line(20, Y(v), 200, Y(v), {"stroke-opacity": .2}), line(235, Y(v), 432, Y(v), {"stroke-opacity": .2}), label(217, Y(v) + 5, v, {"text-anchor": "middle"})]), label(217, Y(0) + 5, "0", {"text-anchor": "middle"}),
      ...[...Array(ROOMS).keys()].map(r => { const v = promise(r); return svg("rect", {x: 22 + 15 * r, y: Math.min(Y(v), Y(0)), width: 11, height: Math.max(1, Math.abs(Y(v) - Y(0))), fill: ORANGE}); }),
      svg("path", {d: path.filter((_, i) => i % every === 0 || i === path.length - 1).map((v, i, all) => `${i ? "L" : "M"}${X(Math.min(i * every, sweeps)).toFixed(1)} ${Y(v).toFixed(1)}`).join(""), fill: "none", stroke: ORANGE, "stroke-width": 2.5}),
      label(20, 200, "12 rooms"), label(432, 200, `${Math.max(500, sweeps)} sweeps`, {"text-anchor": "end"}));
    guess.node.querySelector("input").disabled = sweeps > 0;
    said.textContent = sweeps === 0 ? "Nothing can be earned here. Set your guess, then start." : `After ${count(sweeps, "sweep")} the table promises ${num(path.at(-1))} points per room. The truth is 0.`;
    more.textContent = sweeps < 500 ? "" : `You had guessed ${num(guess.value, 1)}. No single error was larger than ${ERROR}.`;
  }
  start();
  const node = frame("Game: a ring where nothing can be earned", said, el("div", {class: "cb-controls"}, guess.node, actions.node, el("label", {}, second, " a second table judges the choice")), chart,
    el("div", {class: "cb-controls"}, button("1 sweep", go(1)), button("50 sweeps", go(50)), button("500 sweeps", go(500)), button("Start again", start)), more);
  return node;
}

// ------------------------------------------------------------------ 2. work out both targets
export function targetDrill(random = Math.random) {
  const GAMMA = 0.5, first = {net: [2, 6, 4], copy: [10, 4, 8], reward: 1, end: false};
  let task, right = 0, tried = 0, done;
  const said = el("p", {class: "big", "aria-live": "polite"}), stage = el("div"), score = el("p", {"aria-live": "polite"});
  const field = name => el("input", {type: "number", step: "any", "aria-label": name, style: "width: 6rem"});
  const one = field("DQN target"), two = field("Double DQN target");
  const answers = () => { const {net, copy, reward, end} = task; return end ? [reward, reward] : [reward + GAMMA * Math.max(...copy), reward + GAMMA * copy[best(net)]]; };
  const draw = () => { const pool = [0, 2, 4, 6, 8, 10, 12].map(v => [random(), v]).sort((a, b) => a[0] - b[0]).map(p => p[1]); return pool.slice(0, 3); };
  function check() {
    const want = answers(), got = [one.value, two.value].map(v => v === "" ? NaN : +v), ok = want.map((w, i) => Math.abs(w - got[i]) < 1e-6), {net, copy, reward, end} = task, a = best(net), b = best(copy);
    if (!done) { tried += 1; if (ok[0] && ok[1]) right += 1; }
    done = true;
    said.textContent = ok[0] && ok[1] ? "Both are right." : ok[0] ? "The DQN target is right, the other one is not." : ok[1] ? "The Double DQN target is right, the other one is not." : "Neither is right.";
    score.textContent = end ? `The run ended, so nothing follows. Both targets are the reward, ${num(reward)}. ${right} of ${tried} solved.`
      : `DQN takes the largest number of the copy, ${reward} + 0.5 × ${copy[b]} = ${num(want[0])}. Double DQN lets the network choose action ${a + 1} and reads its value in the copy, ${reward} + 0.5 × ${copy[a]} = ${num(want[1])}. ${right} of ${tried} solved.`;
    ask.disabled = true;
  }
  function start(next) {
    task = next; done = false; one.value = two.value = ""; ask.disabled = false;
    stage.replaceChildren(el("table", {class: "table"}, el("thead", {}, el("tr", {}, ...["in the next state", "action 1", "action 2", "action 3"].map(t => el("th", {}, t)))),
      el("tbody", {}, el("tr", {}, el("td", {}, "network"), ...task.net.map(v => el("td", {}, v))), el("tr", {}, el("td", {}, "copy"), ...task.copy.map(v => el("td", {}, v))))));
    said.textContent = `Reward ${task.reward}, γ = 0.5, and the run ${task.end ? "ended with this step" : "goes on"}.`;
    score.textContent = "";
    node.task = task;                                            // read by the browser test
  }
  const ask = button("Check", check), node = frame("Work out both targets", said, stage, el("div", {class: "cb-controls"}, el("label", {}, "DQN target ", one), el("label", {}, "Double DQN target ", two)),
    el("div", {class: "cb-controls"}, ask, button("Next one", () => start({net: draw(), copy: draw(), reward: Math.floor(4 * random()), end: random() < 0.2}))), score);
  start(first);
  return node;
}

// ------------------------------------------------------------------ 3. one lesson for every action
export function sharedLesson() {
  const M = 5, ALPHA = 0.3, STEP = ALPHA * (2 - 1 / M);
  let plain, V, A, lessons, solved;
  const said = el("p", {"aria-live": "polite"}), result = el("p", {"aria-live": "polite"}), stream = el("p");
  const chart = svg("svg", {viewBox: "0 0 440 220", role: "img", "aria-label": "Learned values of the five actions, one bar for each learner, and the right values as lines; the numbers are in the text"});
  const last = slider("Right value of action 5", 0, 10, 1, 10, () => start());
  const truth = () => [10, 10, 10, 10, last.value], dueling = () => A.map(a => V + a - mean(A));
  function lesson(a) {
    const t = truth(), before = dueling(), e = t[a] - before[a];
    plain[a] += STEP * (t[a] - plain[a]);
    V += ALPHA * e;
    A = A.map((v, b) => v + ALPHA * e * ((b === a ? 1 : 0) - 1 / M));
    lessons += 1;
    [plain, dueling()].forEach((q, i) => { if (solved[i] === null && q.every((v, b) => Math.abs(v - t[b]) < 1)) solved[i] = lessons; });
    const after = dueling();
    said.textContent = `Lesson ${lessons} was about action ${a + 1}. In the dueling learner this action moved by ${num(after[a] - before[a])} and each other one by ${num(after[(a + 1) % M] - before[(a + 1) % M])}.`;
    render();
  }
  function start() { plain = Array(M).fill(0); A = Array(M).fill(0); V = 0; lessons = 0; solved = [null, null]; said.textContent = "Both learners start at 0. Give a lesson about one action."; render(); }
  function render() {
    const t = truth(), d = dueling(), Y = v => 180 - 13 * v, X = b => 30 + 82 * b;
    chart.replaceChildren(line(20, Y(0), 432, Y(0)), label(20, 14, "plain", {style: `fill: ${BLUE}`}), label(80, 14, "dueling", {style: `fill: ${ORANGE}`}), label(160, 14, "right value: dashed"),
      ...t.flatMap((v, b) => [[plain[b], BLUE, 0], [d[b], ORANGE, 30]].map(([q, colour, dx]) => svg("rect", {x: X(b) + dx, y: Math.min(Y(q), Y(0)), width: 26, height: Math.max(1, Math.abs(Y(q) - Y(0))), fill: colour})).concat(
        [line(X(b) - 4, Y(v), X(b) + 62, Y(v), {"stroke-dasharray": "5 4"}), label(X(b) + 28, 212, `action ${b + 1}`, {"text-anchor": "middle"})])));
    stream.textContent = `Plain: ${plain.map(v => num(v, 1)).join(", ")}. Dueling: ${d.map(v => num(v, 1)).join(", ")}, made of V = ${num(V, 1)} and A = ${A.map(v => num(v, 1)).join(", ")}.`;
    const text = n => n === null ? "not yet" : `after ${count(n, "lesson")}`;
    result.textContent = `All five values within 1 of the right ones: plain ${text(solved[0])}, dueling ${text(solved[1])}.`;
  }
  start();
  return frame("One lesson for every action", el("div", {class: "cb-controls"}, last.node), chart, said, stream, el("div", {class: "cb-controls"}, ...[0, 1, 2, 3, 4].map(a => button(`Action ${a + 1}`, () => lesson(a)))),
    el("div", {class: "cb-controls"}, button("One lesson each", () => { for (let a = 0; a < M; a++) lesson(a); }), button("Start again", start)), result);
}
