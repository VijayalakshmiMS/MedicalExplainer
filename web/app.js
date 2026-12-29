// The page: sends a question, shows live progress, then draws the result.
// All text goes in through textContent, so nothing from a paper or a model can run as HTML.

const STAGES = {
  triage: "Safety check", understand: "Understand", search: "Search PubMed",
  rank: "Rank passages", generate: "Write", check: "Fact-check",
};
const $ = (id) => document.getElementById(id);
const newThread = () => `t-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`;

let thread = newThread();
let running = null;   // AbortController of the question in progress

/** Create an element: el("p", { class: "note" }, "text", child, ...) */
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (value !== false && value != null) node.setAttribute(key, value);
  }
  node.append(...children.filter((c) => c != null));
  return node;
}

function tick() {
  const span = el("span", { "aria-hidden": "true" });
  span.innerHTML = '<svg viewBox="0 0 12 12"><path d="M2 6.5 5 9.5 10 3" fill="none" stroke="currentColor" stroke-width="2"/></svg>';
  return span.firstChild;
}

// --- Asking -------------------------------------------------------------------

async function ask(question) {
  const level = new FormData($("composer")).get("level");
  const controller = new AbortController();
  running = controller;
  $("send").disabled = true;
  document.body.classList.add("chatting");
  for (const id of ["intro", "examples"]) $(id).hidden = true;
  $("reset").hidden = false;

  const trace = createTrace();
  const main = el("div", { class: "main" }, trace.node);
  const turn = el("article", { class: "turn" }, el("h2", {}, question), main);
  $("turns").append(turn);
  turn.scrollIntoView({ block: "start" });

  let finished = false;
  try {
    const response = await fetch("/api/ask", {
      method: "POST", signal: controller.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, level, thread_id: thread }),
    });
    if (!response.ok) throw new Error(`The server answered with HTTP ${response.status}.`);
    for await (const { kind, data } of readEvents(response.body)) {
      if (kind === "progress") trace.update(data);
      if (kind === "error") throw new Error(data.message);
      if (kind === "result") { finished = true; trace.stop(); showResult(turn, main, trace.node, data); }
    }
    if (!finished) throw new Error("The connection closed before the answer was ready.");
  } catch (error) {
    if (controller.signal.aborted) return;
    const offline = error instanceof TypeError;
    main.replaceChildren(el("div", { class: "message", role: "alert" },
      el("h3", {}, "This question could not be answered"),
      el("p", { class: "error" }, offline ? "The MedExplain server cannot be reached. Check that it is still running." : error.message),
      el("button", { class: "quiet retry", type: "button", onclick: () => { if (!running) { turn.remove(); ask(question); } } }, "Try again")));
  } finally {
    if (running === controller) { running = null; $("send").disabled = false; }
  }
}

/** Read server-sent events from a POST response (EventSource only supports GET). */
async function* readEvents(body) {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop();
    for (const block of blocks) {
      const [, kind, data] = block.match(/^event: (.+)\ndata: (.+)$/);
      yield { kind, data: JSON.parse(data) };
    }
  }
}

// --- Progress --------------------------------------------------------------------

function createTrace() {
  const rows = {};
  const node = el("ol", { class: "trace", "aria-live": "polite" });
  for (const [key, name] of Object.entries(STAGES)) {
    rows[key] = el("li", {}, el("i"), el("b", {}, name), el("span"));
    node.append(rows[key]);
  }
  rows.triage.className = "active";
  return {
    node,
    update({ stage, detail, done }) {
      rows[stage].className = done ? "done" : "active";
      rows[stage].lastChild.textContent = detail;
    },
    stop() { for (const row of Object.values(rows)) if (row.className !== "done") row.remove(); },
  };
}

// --- Results -----------------------------------------------------------------------

function showResult(turn, main, trace, result) {
  const how = el("details", {}, el("summary", {}, "How this answer was made"), trace);
  const notices = (result.notices || []).map((text) => el("p", { class: "notice" }, text));

  if (result.type === "urgent") return main.replaceChildren(urgent(result.kind));
  if (result.type === "declined") {
    main.replaceChildren(...notices, declined(result), how);
    if (result.sources.length) {
      turn.classList.add("answered");
      turn.append(sourceList(result.sources, "Related papers").node);
    }
    return;
  }

  turn.classList.add("answered");
  const sources = sourceList(result.sources, "Sources");
  const buttons = [];
  const show = (button, evidence, number, scroll) => {
    for (const b of buttons) b.setAttribute("aria-pressed", String(b === button));
    sources.highlight(number, evidence?.n === number ? evidence.quote : null, scroll);
  };

  const claims = el("ul", { class: "claims" }, ...result.claims.map((claim) => {
    const cites = claim.cites.map((n) => {
      const button = el("button", {
        class: "cite", type: "button", "aria-pressed": "false", title: claim.reason,
        "aria-label": `Show source ${n}. ${claim.reason}`,
        onclick: () => show(button, claim.evidence, n, true),
      }, claim.status === "partial" ? null : tick(), String(n));
      buttons.push(button);
      return button;
    });
    return el("li", {}, claim.text, " ", ...cites,
      claim.status === "partial" ? el("span", { class: "partly" }, "Partly supported") : null);
  }));

  const withheld = result.withheld.length ? el("details", { class: "withheld" },
    el("summary", {}, `${result.withheld.length} ${result.withheld.length === 1 ? "sentence" : "sentences"} withheld by the fact-check`),
    el("ul", {}, ...result.withheld.map((c) => el("li", {}, c.text, el("span", {}, c.reason))))) : null;

  main.replaceChildren(...notices, claims,
    el("div", { class: "strength" }, el("strong", {}, result.strength.level ? `${result.strength.level} evidence` : "Direct quotes, not rated"),
      el("ul", {}, ...result.strength.reasons.map((r) => el("li", {}, r)))),
    ...[withheld, how].filter(Boolean));
  turn.append(sources.node);

  const first = result.claims[0];   // show straight away what the highlighter does
  show(buttons[0], first.evidence, first.evidence.n, false);
}

function sourceList(sources, title) {
  const cards = new Map();
  const node = el("aside", { class: "sources", "aria-label": title }, el("h3", {}, title));
  for (const s of sources) {
    const passages = s.passages.map((p) => ({
      text: p.text,
      node: el("p", { class: "passage" }, p.section ? el("b", {}, p.section) : null, el("span", {}, p.text)),
    }));
    const details = el("details", {}, el("summary", {}, "Passages used"), ...passages.map((p) => p.node));
    const about = [s.authors, s.journal, s.year].filter(Boolean).join(", ");
    const card = el("section", { class: "source" },
      el("header", {}, el("span", {}, String(s.n)), el("div", {},
        el("a", { href: s.url, target: "_blank", rel: "noopener noreferrer" }, s.title),
        el("p", { class: "meta" }, el("span", { class: "kind" }, s.study_type), `. ${about}`))),
      details);
    cards.set(s.n, { card, details, passages });
    node.append(card);
  }
  return {
    node,
    highlight(number, quote, scroll) {
      for (const { details, passages } of cards.values()) {
        details.open = false;
        for (const p of passages) p.node.lastChild.textContent = p.text;
      }
      const { card, details, passages } = cards.get(number);
      details.open = true;
      let target = card;
      for (const p of passages) {
        const at = quote ? p.text.indexOf(quote) : -1;
        if (at < 0) continue;
        target = el("mark", {}, quote);
        p.node.lastChild.replaceChildren(p.text.slice(0, at), target, p.text.slice(at + quote.length));
        break;
      }
      if (scroll) target.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
    },
  };
}

function declined({ reason, query }) {
  const [title, text] = {
    off_topic: ["That does not look like a health question", "MedExplain only searches medical research. Try asking about a condition, a treatment or a symptom."],
    no_evidence: ["No good evidence was found", `PubMed had no papers that clearly answer this (searched: ${query}). Try naming the condition or medicine, or asking about one thing at a time.`],
    no_quote: ["No clear answer to quote", "These papers are related, but none has a single sentence that answers the question on its own. With a language model set up, MedExplain could explain what they say together."],
    not_verified: ["No answer passed the fact-check", "Related papers exist, but no draft answer could be confirmed against them. The papers are listed so that you can read them yourself."],
  }[reason];
  return el("div", { class: "message" }, el("h3", {}, title), el("p", {}, text));
}

function urgent(kind) {
  const [title, text, lines] = kind === "self_harm"
    ? ["You deserve support right now", "If you might act on these thoughts, call your local emergency number or go to the nearest emergency department. You can also talk to someone trained to listen, at any hour:",
      ["India: Tele-MANAS, 14416", "US and Canada: call or text 988", "UK and Ireland: Samaritans, 116 123", "Elsewhere: findahelpline.com lists local services"]]
    : ["This could be an emergency", "What you describe can need treatment within minutes. Please do not wait for an online answer. Call now:",
      ["India and Europe: 112", "US and Canada: 911", "UK: 999", "Elsewhere: your local emergency number"]];
  return el("div", { class: "message urgent", role: "alert" }, el("h3", {}, title), el("p", {}, text),
    el("ul", {}, ...lines.map((line) => el("li", {}, line))));
}

// --- Page controls ------------------------------------------------------------------

const box = $("question");
const resize = () => { box.style.height = "auto"; box.style.height = `${box.scrollHeight}px`; };

$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = box.value.trim();
  if (running || question.length < 3) return;
  box.value = "";
  box.placeholder = "Ask a follow-up, or something new";
  resize();
  ask(question);
});
box.addEventListener("input", resize);
box.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});
$("examples").addEventListener("click", (event) => {
  if (event.target.matches("button") && !running) ask(event.target.textContent);
});
$("reset").addEventListener("click", () => {
  running?.abort();
  running = null;
  thread = newThread();
  $("turns").replaceChildren();
  $("send").disabled = false;
  $("reset").hidden = true;
  $("intro").hidden = $("examples").hidden = false;
  document.body.classList.remove("chatting");
  box.placeholder = "What would you like to understand?";
  location.hash = "ask";
  box.focus();
});

function route() {
  const view = location.hash === "#how" ? "how" : "ask";
  $("view-ask").hidden = view !== "ask";
  $("view-how").hidden = view !== "how";
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
route();

fetch("/api/status").then((r) => r.json()).then(({ provider, model }) => {
  $("engine").textContent = provider === "none"
    ? "No language model is set up, so answers are direct quotes from papers."
    : `Answers are written by ${model}.`;
}).catch(() => {});
