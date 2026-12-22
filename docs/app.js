// The puzzles. All texts and numbers come from data/cases.json, which toogood/build.py writes.
const $ = (selector) => document.querySelector(selector);
const KEY = "too-good-to-be-true";

const cases = await (await fetch("data/cases.json")).json();
const progress = recall();
let current = 0;

function recall() {
  try { return JSON.parse(localStorage.getItem(KEY)) ?? {}; } catch { return {}; }
}
function remember() {
  try { localStorage.setItem(KEY, JSON.stringify(progress)); } catch { /* private window: play without saving */ }
}
/** What has happened in a puzzle: wrong lines so far, clue seen, and "found" or "shown" once it is over. */
const stateOf = (puzzle) => (progress[puzzle.id] ??= { wrong: [], clue: false, over: null });

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value !== false && value != null) node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.filter((child) => child != null));
  return node;
}

const pen = () => {
  const holder = document.createElement("template");
  holder.innerHTML = '<svg class="pen" aria-hidden="true"><path pathLength="1"/></svg>';
  return holder.content.firstChild;
};

/** Draw the red pen strokes to fit the text they belong to: a ring round code, a line through a number. */
function drawPen() {
  for (const svg of document.querySelectorAll(".pen")) {
    const text = document.createRange();
    text.selectNodeContents(svg.previousSibling);
    const box = text.getBoundingClientRect();
    const home = svg.parentElement.getBoundingClientRect();
    const ring = svg.closest(".code");
    const [padX, padY] = ring ? [14, 3] : [6, 0];
    const [w, h] = [box.width + 2 * padX, box.height + 2 * padY];
    svg.style.cssText = `left:${box.left - home.left - padX}px;top:${box.top - home.top - padY}px;width:${w}px;height:${h}px`;
    const points = ring
      ? [["M", .06, .12], ["C", .3, -.06, .75, -.08, .96, .14], ["C", 1.02, .35, 1.01, .85, .93, .94], ["C", .65, 1.08, .25, 1.06, .04, .95], ["C", -.02, .8, -.01, .2, .12, .02]]
      : [["M", 0, .68], ["C", .3, .56, .65, .5, 1, .34]];
    const path = points.map(([letter, ...n]) => letter + n.map((v, i) => (v * (i % 2 ? h : w)).toFixed(1)).join(" ")).join("");
    svg.firstChild.setAttribute("d", path);
  }
}

/** Text with [label](address) links. The address must be https. */
function withLinks(text) {
  return text.split(/(\[[^\]]+\]\(https:[^)]+\))/).map((part) => {
    const link = part.match(/^\[([^\]]+)\]\((https:[^)]+)\)$/);
    return link ? el("a", { href: link[2] }, link[1]) : part;
  });
}

function codeLine(tag, line, attributes = {}) {
  const indent = line.length - line.trimStart().length;
  const kind = /^(import|from) /.test(line) ? " import" : "";
  return el(tag, { ...attributes, class: `line${kind} ${attributes.class ?? ""}`, style: `--indent:${indent}` }, line.trim());
}

function drawIndex() {
  $("#index").replaceChildren(...cases.map((puzzle, n) => {
    const over = progress[puzzle.id]?.over;
    return el("li", {}, el("button", { "aria-current": n === current ? "page" : null, onclick: () => open(n) },
      el("span", {}, String(n + 1)), el("span", { class: "name" }, puzzle.title),
      el("span", { class: "mark" }, over === "found" ? "✓" : over === "shown" ? "–" : "",
        over ? el("span", { class: "sr" }, over === "found" ? "found" : "answer shown") : null)));
  }));
  $("#tally").textContent = summary();
}

function counts() {
  const states = cases.map((puzzle) => progress[puzzle.id]).filter((state) => state?.over);
  const found = states.filter((state) => state.over === "found");
  return { over: states.length, found: found.length, first: found.filter((state) => !state.wrong.length && !state.clue).length };
}
function summary() {
  const { over, found, first } = counts();
  if (!over) return "They get harder as you go.";
  return `${found} of ${cases.length} found, ${first} at the first try without a clue.`;
}

function open(n, focus = true) {
  current = n;
  history.replaceState(null, "", `#${cases[n].id}`);
  drawIndex();
  drawPuzzle();
  if (focus) {
    $("#puzzle").focus({ preventScroll: true });
    $(".sheet").scrollIntoView({ block: "start" });
  }
}

function accuse(line) {
  const puzzle = cases[current];
  const state = stateOf(puzzle);
  if (state.over) return;
  if (puzzle.culprit.includes(line)) state.over = "found";
  else if (!state.wrong.includes(line)) state.wrong.push(line);
  state.last = line;
  finishTurn();
  $(`[data-line="${line}"]`)?.focus({ preventScroll: true });
}

function finishTurn() {
  remember();
  drawIndex();
  drawPuzzle();
}

function drawPuzzle() {
  const puzzle = cases[current];
  const state = stateOf(puzzle);
  const over = Boolean(state.over);

  const claim = el("div", { class: "claim" }, el("span", { class: "number" }, el("span", {}, puzzle.claim_number), over ? pen() : null), el("p", {}, puzzle.claim_label));
  const truth = over && el("div", { class: "truth" }, el("span", { class: "number" }, puzzle.truth_number), el("p", {}, puzzle.truth_label));

  const lines = puzzle.lines.map((text, n) => {
    if (!puzzle.playable.includes(n) || over) {
      const item = el("li", {}, codeLine("div", text, { "data-line": n, tabindex: over ? "-1" : null }));
      if (over && puzzle.culprit.includes(n)) item.append(pen());
      return item;
    }
    const cleared = state.wrong.includes(n);
    return el("li", { class: cleared ? "sound" : null }, codeLine("button", text, { "data-line": n, type: "button", onclick: () => accuse(n) }));
  });
  if (!over && state.last != null) {
    const reply = puzzle.replies[state.last] ?? "This line does its job. Keep looking.";
    lines.splice(state.last + 1, 0, el("li", { class: "remark", role: "status" }, reply));
  }

  const parts = [
    el("div", { class: "top" },
      el("div", {}, el("h2", {}, puzzle.title), el("p", { class: "story" }, puzzle.story), el("p", { class: "data" }, puzzle.data)),
      el("div", { class: "grade", "aria-live": "polite" }, claim, truth || null)),
    el("p", { class: "task" }, over ? (state.over === "found" ? foundText(state) : "Here it is.") : "Which line makes the score worthless?"),
    el("ol", { class: "code" }, ...lines),
  ];
  if (!over) {
    parts.push(el("div", { class: "actions" },
      state.clue ? null : el("button", { class: "press", type: "button", onclick: () => { state.clue = true; finishTurn(); $(".clue").focus(); } }, "Show a clue"),
      el("button", { class: "quiet", type: "button", onclick: () => { state.over = "shown"; finishTurn(); $(".task").scrollIntoView({ block: "center" }); } }, "Show the answer")));
  }
  if (state.clue || over) parts.push(clueOf(puzzle));
  if (over) parts.push(...resultOf(puzzle));
  $("#puzzle").replaceChildren(...parts);
  drawPen();
}

function foundText(state) {
  const tries = state.wrong.length + 1;
  return tries === 1 ? "Found at the first try." : `Found after ${tries} tries.`;
}

function clueOf(puzzle) {
  const { columns, rows } = puzzle.clue;
  return el("section", { class: "clue", tabindex: "-1" }, el("h3", {}, "The clue"), el("p", {}, puzzle.hint),
    el("div", { class: "scroll", tabindex: "0", role: "group", "aria-label": "Clue table" }, el("table", {},
      el("thead", {}, el("tr", {}, ...columns.map((name) => el("th", { scope: "col" }, name)))),
      el("tbody", {}, ...rows.map((row) => el("tr", {}, ...row.map((cell) => el("td", {}, cell))))))));
}

function resultOf(puzzle) {
  const words = { "-": ["gone", "Removed: "], "+": ["new", "Added: "], " ": ["", ""] };
  const repair = puzzle.correction.map(([mark, text]) => {
    const [kind, spoken] = words[mark];
    const line = codeLine("div", text, { class: text ? kind : "" });
    if (spoken && text) line.prepend(el("span", { class: "sr" }, spoken));
    return el("li", {}, line);
  });
  const next = nextOpen();
  return [
    el("section", { class: "result" },
      el("h3", {}, "What went wrong"), el("p", { class: "answer" }, puzzle.answer),
      el("p", { class: "rule" }, puzzle.rule),
      el("h3", {}, "The repair"), el("p", {}, puzzle.fix),
      el("ol", { class: "code repair" }, ...repair),
      puzzle.seen ? el("h3", {}, "Seen in real life") : null, puzzle.seen ? el("p", {}, ...withLinks(puzzle.seen)) : null,
      el("h3", {}, "Try this next"), el("p", {}, puzzle.exercise)),
    next == null ? ending() : null,
    el("div", { class: "actions" },
      next == null ? null : el("button", { class: "press main", type: "button", onclick: () => open(next) }, `Next: ${cases[next].title}`),
      el("a", { class: "quiet", href: `https://github.com/Codervedu/To-good-to-be-true/blob/main/cases/${puzzle.id}/puzzle.ipynb` }, "Open the notebook"),
      el("button", { class: "quiet", type: "button", onclick: () => { delete progress[puzzle.id]; remember(); open(current); } }, "Play this one again")),
  ].filter(Boolean);
}

/** The next unfinished puzzle after this one, going round to the start, or null when all are done. */
function nextOpen() {
  for (let step = 1; step < cases.length; step++) {
    const n = (current + step) % cases.length;
    if (!progress[cases[n].id]?.over) return n;
  }
  return null;
}

function ending() {
  const { found, first } = counts();
  const text = `Too Good To Be True: I found the mistake in ${found} of ${cases.length} broken models, ${first} at the first try.`;
  const copy = el("button", { class: "press", type: "button", onclick: async () => {
    try { await navigator.clipboard.writeText(text); copy.textContent = "Copied"; } catch { copy.replaceWith(el("p", {}, `Copying is blocked here. Select this instead: ${text}`)); }
  } }, "Copy my result");
  return el("section", { class: "end" }, el("h3", {}, "That was the last one"),
    el("p", {}, `You found ${found} of ${cases.length}, ${first} of them at the first try without a clue.`), el("div", { class: "actions" }, copy));
}

const wanted = () => Math.max(0, cases.findIndex((puzzle) => `#${puzzle.id}` === location.hash));
addEventListener("hashchange", () => wanted() !== current && open(wanted()));
addEventListener("resize", drawPen);
document.fonts.ready.then(drawPen);
open(wanted(), false);
