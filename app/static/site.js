"use strict";
// Every value from the server goes into the page with textContent, never as HTML.

const ARM_NAMES = {
  G1: "Vigencia (dated graph in HydraDB)",
  G1sg: "Vigencia, read through SelfGraph's valid time",
  A4: "Whole Wikipedia page in the prompt",
  A3k10: "Hybrid search, top 10 passages",
  A1k10: "Vector search, top 10 passages",
  A2k10: "Keyword search, top 10 passages",
  A2k20: "Keyword search, top 20 passages",
  A0: "Model alone, no context",
  A5: "The correct page handed over (ceiling)",
  G0: "Graph, ignoring dates (control)",
  GR: "Graph with shuffled dates (control)",
};
const SHORT_NAMES = {
  A4: "whole page",
  A3k10: "hybrid search",
  A1k10: "vector search",
  A2k10: "keyword search",
  A0: "model alone",
};
const COMPARE_ARMS = ["G1", "A1k10", "A3k10", "A2k10", "A4", "A0"];

// A dev question from the benchmark run, picked because it shows a stale answer.
const SHOWCASE = { link: "/wiki/David_Howland", question: "Which team did David Howland play for in Jul 2010?", other: "A4" };
const TRY_QUESTIONS = [
  { text: "Which team did the player Rivaldo belong to in May 2004?" },
  { text: "Which position did Return J. Meigs Jr. hold between Dec 1813 and Mar 1814?" },
  { text: "who was david howland playing for at the start of 2008", live: true },
];

const state = { open: null, live: false };

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "onclick") node.addEventListener("click", value);
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({ error: "The server sent something unreadable." }));
  if (!response.ok) throw new Error(data.error || `The server answered ${response.status}.`);
  return data;
}

function span(fact) {
  const start = fact.start_text || "unknown start";
  const end = fact.ongoing ? "still holds" : (fact.end_text || "end not stated");
  return `${start} to ${end}`;
}

const yearOf = (month) => Math.floor(month / 12);
const sameFact = (a, b) => a && b && a.value === b.value && a.start === b.start && a.end === b.end;

// ---------- timelines ----------

function rangeOf(facts, window) {
  const points = [];
  for (const fact of facts) {
    if (fact.start !== null) points.push(fact.start);
    if (fact.end !== null) points.push(fact.end);
  }
  if (window) points.push(window.first, window.last);
  if (!points.length) return null;
  let low = Math.min(...points), high = Math.max(...points);
  if (high - low < 24) { low -= 12; high += 12; }
  const pad = Math.max(3, Math.round((high - low) * 0.04));
  return { low: low - pad, high: high + pad + 1 };
}

function pct(month, range) {
  return Math.min(100, Math.max(0, ((month - range.low) / (range.high - range.low)) * 100));
}

function track(fact, range, window) {
  const bar = el("div", { class: "track" });
  if (range && fact.start !== null) {
    const open = fact.end === null;
    const last = fact.end ?? (fact.ongoing ? range.high : fact.start + 12);
    const left = pct(fact.start, range);
    bar.append(el("span", {
      class: open && !fact.ongoing ? "bar open" : "bar",
      style: `left:${left}%;width:${Math.max(0.8, pct(last + 1, range) - left)}%`,
    }));
  }
  if (range && window) {
    const left = pct(window.first, range);
    bar.append(el("span", { class: "window", style: `left:${left}%;width:${Math.max(0.4, pct(window.last + 1, range) - left)}%` }));
  }
  return bar;
}

function factRow(fact, range, { window = null, hit = null, compact = false } = {}) {
  const row = el("div", { class: sameFact(fact, hit) ? "fact hit" : "fact" },
    el("div", { class: "when" }, span(fact)),
    el("div", {},
      el("div", { class: "value" }, fact.value),
      fact.sentence && !compact ? el("div", { class: "sentence" }, `"${fact.sentence}"`) : null,
      track(fact, range, window)));
  return row;
}

function relationBlock(relation, facts, range, options = {}) {
  // The graph can hold the same fact twice when two sentences state it; show it once.
  const seen = new Set();
  const sorted = [...facts].sort((a, b) => (a.start ?? 1e9) - (b.start ?? 1e9)).filter((fact) => {
    const key = `${fact.value}|${fact.start}|${fact.end}`;
    if (seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  if (options.limit && options.window && sorted.length > options.limit) {
    // Distance from the time asked: 0 when the fact covers any of it, else the gap in months.
    // The answer itself is always kept, however long it ran.
    const { first, last } = options.window;
    const distance = (fact) => {
      if (sameFact(fact, options.hit)) return -1;
      if (fact.start === null) return 1e9;
      const end = fact.end ?? fact.start;
      if (fact.start <= last && end >= first) return 0;
      return fact.start > last ? fact.start - last : first - end;
    };
    const kept = new Set([...sorted].sort((a, b) => distance(a) - distance(b)).slice(0, options.limit));
    sorted.splice(0, sorted.length, ...sorted.filter((fact) => kept.has(fact)));
  }
  const head = el("div", { class: "relation-head" },
    el("h3", {}, relation.replaceAll("_", " ")),
    range ? el("span", { class: "axis" }, `${yearOf(range.low)} to ${yearOf(range.high)}`) : null);
  return el("div", { class: "relation" }, head, ...sorted.map((fact) => factRow(fact, range, options)));
}

function personTimeline(facts) {
  const groups = new Map();
  for (const fact of facts) {
    if (!groups.has(fact.relation)) groups.set(fact.relation, []);
    groups.get(fact.relation).push(fact);
  }
  const range = rangeOf(facts, null);
  return el("div", {}, ...[...groups].map(([relation, rows]) => relationBlock(relation, rows, range)));
}

// ---------- people ----------

async function loadPeople(query) {
  const people = await api(`/api/people?q=${encodeURIComponent(query)}`);
  const list = document.getElementById("people");
  list.replaceChildren(...people.map((p) => {
    const item = el("li", { onclick: () => openPerson(p.link) },
      el("span", {}, p.title),
      el("span", { class: "count" }, p.added ? "added" : `${p.questions} q`));
    if (state.open === p.link) item.classList.add("on");
    item.dataset.link = p.link;
    return item;
  }));
  if (!people.length) list.replaceChildren(el("li", { class: "empty" }, "Nobody by that name is on record."));
}

async function openPerson(link) {
  state.open = link;
  document.querySelectorAll("#people li").forEach((li) => li.classList.toggle("on", li.dataset.link === link));
  const card = document.getElementById("person-card");
  card.replaceChildren(el("p", { class: "loading" }, "Reading their timeline from HydraDB"));
  try {
    const person = await api(`/api/person?link=${encodeURIComponent(link)}`);
    const parts = [
      el("p", { class: "mono-label" }, person.added ? "Added on this site" : "From the TimeQA benchmark"),
      el("h2", { class: "display person-title" }, person.title),
      el("p", { class: "hint" }, `${person.facts.length} dated facts, read back from HydraDB just now.`),
    ];
    if (person.benchmark.length) {
      const chips = el("div", { class: "chips" });
      for (const item of person.benchmark.slice(0, 6)) {
        chips.append(el("button", { type: "button", class: "chip", onclick: () => ask(item.question, item, { scroll: true }) }, item.question));
      }
      parts.push(el("p", { class: "mono-label sub-title" }, "Benchmark questions about them"), chips);
    }
    parts.push(person.facts.length ? personTimeline(person.facts) : el("p", { class: "empty sub-title" }, "Nothing dated on record."));
    if (person.facts.length) parts.push(changesBlock(link, person.facts));
    const box = el("div", { class: "answer-in" }, ...parts);
    card.replaceChildren(box);
  } catch (error) {
    card.replaceChildren(el("p", { class: "note" }, error.message));
  }
}

function yearsOf(facts) {
  const years = facts.flatMap((f) => [f.start, f.end]).filter(Number.isInteger).map((m) => Math.floor(m / 12));
  return { first: Math.min(...years), last: Math.max(...years) };
}

function factList(title, facts) {
  if (!facts.length) return null;
  return el("div", {}, el("p", { class: "mono-label" }, `${title} (${facts.length})`),
    el("ul", { class: "changes" }, ...facts.map((f) => el("li", {}, `${f.relation.replaceAll("_", " ")}: ${f.value}`,
      f.start_text ? el("span", { class: "when" }, ` ${span(f)}`) : null))));
}

function changesBlock(link, facts) {
  const { first, last } = yearsOf(facts);
  const since = el("input", { type: "number", min: "1", max: "9998", value: String(first), "aria-label": "From year" });
  const until = el("input", { type: "number", min: "1", max: "9998", value: String(Math.min(last, first + 5)), "aria-label": "To year" });
  const out = el("div", { class: "changes-out" });
  async function show() {
    out.replaceChildren(el("p", { class: "loading" }, "Asking SelfGraph"));
    try {
      const d = await api(`/api/changes?link=${encodeURIComponent(link)}&since=${since.value}&until=${until.value}`);
      const c = await api(`/api/connections?link=${encodeURIComponent(link)}&year=${since.value}`);
      out.replaceChildren(
        factList(`Started between ${d.since} and ${d.until}`, d.started),
        factList(`Ended between ${d.since} and ${d.until}`, d.ended),
        factList("Held throughout", d.held_throughout),
        d.came_and_went.length ? el("p", {}, el("b", {}, "Came and went in between: "),
          d.came_and_went.map((x) => `${x.relation.replaceAll("_", " ")}: ${x.value}`).join("; ")) : null,
        el("p", { class: "mono-label" }, `Connected in ${c.year}, SelfGraph's neighbours walk`),
        c.links.length ? el("p", {}, c.links.map((x) => `${x.relation.replaceAll("_", " ")}: ${x.value}`).join("; "))
          : el("p", { class: "empty" }, "Nothing on record that year."),
        (!d.started.length && !d.ended.length && !d.held_throughout.length && !d.came_and_went.length)
          ? el("p", { class: "empty" }, "Nothing on record in those years.") : null);
    } catch (error) {
      out.replaceChildren(el("p", { class: "note" }, error.message));
    }
  }
  return el("div", { class: "selfgraph" },
    el("p", { class: "mono-label sub-title" }, "What changed, from SelfGraph's point-in-time reads"),
    el("div", { class: "years" }, "From ", since, " to ", until, " ",
      el("button", { type: "button", class: "chip", onclick: show }, "Show what changed")),
    out);
}

// ---------- asking ----------

function readingPath(r) {
  return el("div", { class: "path" },
    el("span", {}, r.subject), el("i", {}, "→"),
    el("span", { title: r.relation_meaning }, r.relation.replaceAll("_", " ")), el("i", {}, "→"),
    el("span", {}, r.when),
    el("i", { class: "how" }, r.read_by === "template" ? "· read by fixed rules" : "· read by the model"));
}

function compareBlock(item) {
  const table = el("table", { class: "compare" });
  table.append(el("tr", {}, el("td", {}, "The benchmark's answer"),
    el("td", { class: "gold" }, item.gold.length ? item.gold.join(" or ") : "not on record")));
  for (const arm of COMPARE_ARMS) {
    if (!(arm in item.answers)) continue;
    const { said, exact } = item.answers[arm];
    table.append(el("tr", {},
      el("td", {}, ARM_NAMES[arm]),
      el("td", { class: exact ? "right" : "wrong" }, `${exact ? "✓" : "✗"} ${said || "not on record"}`)));
  }
  return el("div", {},
    el("p", { class: "mono-label sub-title" }, `In the benchmark run (${item.batch}, ${item.split})`),
    el("p", { class: "hint" }, "The same model behind every system. A tick means the official scorer counted it right."),
    table);
}

function answerView(result, benchmarkItem) {
  const parts = [];
  const r = result.reading;
  const window = r && Number.isInteger(r.window_first) ? { first: r.window_first, last: r.window_last } : null;
  if (r) parts.push(readingPath(r));
  if (result.status === "answered") {
    const fact = result.answer;
    parts.push(el("p", { class: "verdict" }, fact.value));
    parts.push(el("p", { class: "on-record" }, `On record ${span(fact)}`));
    if (fact.sentence) parts.push(el("blockquote", {}, fact.sentence));
    if (fact.ended_before_window) {
      parts.push(el("p", { class: "ended" }, "This ended before the time you asked about; it is the latest one that started before it."));
    }
    const shown = new Set([fact.value]);
    for (const other of result.also_in_window || []) {
      if (shown.has(other.value)) continue;
      shown.add(other.value);
      parts.push(el("p", { class: "also" }, `Also on record in that time: ${other.value} (${span(other)}).`));
    }
  } else {
    parts.push(el("p", { class: "verdict none" }, "Not on record"));
    parts.push(el("p", { class: "reason" }, result.reason));
  }
  if (result.timeline && result.timeline.length && r) {
    const range = rangeOf(result.timeline, window);
    const near = 6;
    parts.push(el("p", { class: "mono-label sub-title" }, result.timeline.length > near ? "On record around that time" : "Everything on record of this kind"));
    parts.push(relationBlock(r.relation, result.timeline, range, { window, hit: result.answer, limit: near }));
    parts.push(el("div", { class: "legend" },
      result.status === "answered" ? el("span", { class: "l-hit" }, "the answer") : null,
      el("span", { class: "l-other" }, "other facts"),
      window ? el("span", { class: "l-window" }, "the time you asked about") : null));
    if (result.timeline.length > near) {
      parts.push(el("details", { class: "everything" },
        el("summary", {}, `Show all ${result.timeline.length} facts of this kind`),
        relationBlock(r.relation, result.timeline, range, { window, hit: result.answer })));
    }
  }
  if (result.check || result.sources) parts.push(selfGraphBlock(result));
  if (benchmarkItem) parts.push(compareBlock(benchmarkItem));
  return el("div", { class: "answer-in" }, ...parts);
}

const VERDICTS = {
  answerable: "the graph holds everything the question names at that time",
  partial: "the graph holds some of what the question names at that time",
  not_answerable: "the graph holds nothing the question names at that time",
  uncertain: "the graph can't tell",
};

function recordText(text) {
  const cut = text.indexOf(" {");
  return cut > 0 ? text.slice(0, cut) : text;
}

function selfGraphBlock(result) {
  const box = el("div", { class: "selfgraph" }, el("p", { class: "mono-label sub-title" }, "How SelfGraph answered"));
  box.append(el("p", { class: "hint" },
    "The dates live in SelfGraph's own valid time. The answer is SelfGraph's read of what was true in that window; no model writes it."));
  if (result.check) {
    const c = result.check;
    box.append(el("p", {}, el("b", {}, "Answerable check: "), `${c.verdict.replaceAll("_", " ")}, ${VERDICTS[c.verdict] || ""}.`,
      c.covered.length ? ` Found: ${c.covered.join(", ")}.` : "",
      c.missing.length ? ` Not found: ${c.missing.join(", ")}.` : ""));
  }
  const s = result.sources;
  if (s && s.records.length) {
    const list = el("ol", { class: "records" });
    for (const record of s.records) {
      list.append(el("li", { class: record.n === s.cited ? "cited" : "", value: String(record.n) },
        el("span", { class: "kind" }, record.kind), " ", recordText(record.text)));
    }
    box.append(el("p", {}, el("b", {}, "Retrieved for that time, numbered: ")), list);
    box.append(el("p", { class: s.citation_ok ? "right" : "wrong" },
      s.cited ? `The answer cites record [${s.cited}], and SelfGraph's citation check ${s.citation_ok ? "passed" : "did not pass"}.`
        : "No retrieved record carries this answer."));
  }
  return box;
}

async function ask(question, benchmarkItem = null, { scroll = false, aboutOpen = true } = {}) {
  const input = document.getElementById("question");
  input.value = question;
  const box = document.getElementById("answer");
  const button = document.querySelector("#ask-form button");
  box.hidden = false;
  box.replaceChildren(el("p", { class: "loading" }, "Reading the question and the timeline"));
  if (scroll) document.getElementById("ask").scrollIntoView({ behavior: "smooth" });
  button.disabled = true;
  try {
    const result = await api("/api/ask", { question, person: aboutOpen ? state.open : null });
    box.replaceChildren(answerView(result, benchmarkItem));
    if (result.person && result.person !== state.open) openPerson(result.person);
  } catch (error) {
    box.replaceChildren(el("p", { class: "note" }, error.message));
  } finally {
    button.disabled = false;
  }
}

// ---------- the example in the hero ----------

async function showcase() {
  const card = document.getElementById("showcase");
  try {
    const [person, result] = await Promise.all([
      api(`/api/person?link=${encodeURIComponent(SHOWCASE.link)}`),
      api("/api/ask", { question: SHOWCASE.question }),
    ]);
    const item = person.benchmark.find((one) => one.question === SHOWCASE.question);
    if (!item || result.status !== "answered" || !(SHOWCASE.other in item.answers) || !item.answers.G1) return;
    const theirs = item.answers[SHOWCASE.other];
    const ours = item.answers.G1;
    const r = result.reading;
    const window = { first: r.window_first, last: r.window_last };
    const range = rangeOf(result.timeline, window);
    card.replaceChildren(
      el("p", { class: "mono-label" }, "From the benchmark run · development questions"),
      el("p", { class: "q" }, SHOWCASE.question),
      el("div", { class: "versus" },
        el("div", { class: `side ${theirs.exact ? "mend" : "bad"}` },
          el("p", { class: `mono-label ${theirs.exact ? "mend" : "bad"}` }, `${SHORT_NAMES[SHOWCASE.other]} in the prompt`),
          el("p", { class: theirs.exact ? "said good" : "said strike" }, theirs.said || "not on record"),
          el("p", { class: "small" }, theirs.exact ? "marked right by the official scorer" : "marked wrong by the official scorer")),
        el("div", { class: `side ${ours.exact ? "mend" : "bad"}` },
          el("p", { class: `mono-label ${ours.exact ? "mend" : "bad"}` }, "Vigencia · dated graph"),
          el("p", { class: ours.exact ? "said good" : "said strike" }, ours.said || "not on record"),
          el("p", { class: "small" }, `on record ${span(result.answer)} · ${ours.exact ? "marked right" : "marked wrong"}`))),
      relationBlock(r.relation, result.timeline, range, { window, hit: result.answer, compact: true, limit: 4 }),
      el("div", { class: "badges" },
        el("span", { class: "badge mend" }, `benchmark answer: ${item.gold.join(" or ")}`),
        el("span", { class: "badge bad" }, "the time asked about")),
      el("p", { class: "foot" }, "One development question, picked to show the difference. Over all questions the whole page still scores higher on exact match; the full scores are below."),
      el("div", { class: "buttons" },
        el("button", { type: "button", class: "button ghost", onclick: () => ask(SHOWCASE.question, item, { scroll: true, aboutOpen: false }) }, "Ask it yourself →")));
    card.hidden = false;
  } catch (error) {
    card.hidden = true;
  }
}

function heroLines() {
  const host = document.getElementById("hero-lines");
  let seed = 7;
  const random = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  const tones = ["ink", "ink", "mend", "bad", "ink"];
  for (let row = 0; row < 11; row += 1) {
    const line = el("div", { class: "track", style: `top:${8 + row * 8.4}%` });
    let x = random() * 18;
    while (x < 96) {
      const width = 5 + random() * 20;
      const tone = tones[Math.floor(random() * tones.length)];
      line.append(el("span", { class: `seg ${tone}`, style: `left:${x}%;width:${Math.min(width, 98 - x)}%;animation-delay:${(0.9 + random() * 1.4).toFixed(2)}s` }));
      x += width + 2 + random() * 14;
    }
    host.append(line);
  }
}

// ---------- adding ----------

async function addPerson(event) {
  event.preventDefault();
  const status = document.getElementById("add-status");
  const button = event.target.querySelector("button");
  status.textContent = "Reading the page with the model and checking every fact against its sentence. A long page takes a few minutes on the free model...";
  button.disabled = true;
  try {
    const result = await api("/api/add", {
      wikipedia: document.getElementById("wiki").value,
      title: document.getElementById("add-title").value,
      text: document.getElementById("add-text").value,
    });
    if (!result.added) {
      status.textContent = result.reason;
    } else {
      status.textContent = `Added ${result.facts} dated facts.`;
      await loadPeople("");
      openPerson(result.link);
      refreshCount();
    }
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

// ---------- results ----------

function figure(title, ours, others, unit, text, digits = 1) {
  const rest = others.map(([arm, value]) => `${SHORT_NAMES[arm] || arm}: ${value.toFixed(digits)}${unit}`).join(" · ");
  return el("div", { class: "panel figure mend" },
    el("p", { class: "big" }, ours.toFixed(digits), el("small", {}, unit)),
    el("p", { class: "mono-label label" }, `Vigencia · ${title}`),
    el("p", { class: "text" }, text),
    rest ? el("p", { class: "hint" }, rest) : null);
}

function showResults(results) {
  const pairs = Object.keys(results);
  if (!pairs.length) return;
  const pair = pairs.find((p) => p.endsWith(":test")) || pairs[0];
  const devPair = pair.endsWith(":test") ? pairs.find((p) => p.endsWith(":dev")) : undefined;
  const arms = results[pair].arms;
  const devArms = devPair ? results[devPair].arms : {};
  const rows = Object.keys(ARM_NAMES).filter((arm) => arm in arms && arms[arm].missing_replies < arms[arm].questions);
  const label = pair.endsWith(":test") ? "test" : "dev";
  const heads = ["System", `Exact match, ${results[pair].split || label}`, ...(devPair ? ["Exact match, dev"] : []), "Wrong answers", "Stale answers"];
  const table = document.getElementById("results-table");
  table.replaceChildren(el("tr", {}, ...heads.map((h) => el("th", {}, h))));
  for (const arm of rows) {
    const s = arms[arm];
    const dev = devArms[arm];
    table.append(el("tr", { class: arm.startsWith("G1") ? "ours" : "" }, el("td", {}, ARM_NAMES[arm]),
      el("td", { class: "num" }, `${s.em.toFixed(1)}%`),
      devPair ? el("td", { class: "num" }, dev ? `${dev.em.toFixed(1)}%` : "not run") : null,
      el("td", { class: "num" }, `${s.wrong_answer_rate.toFixed(1)}%`),
      el("td", { class: "num" }, `${s.stale_answer_rate.toFixed(1)}%`)));
  }
  if (arms.G1) {
    const shown = ["A1k10", "A4", "A2k10"];
    const others = (key) => shown.filter((arm) => arm in arms).map((arm) => [arm, arms[arm][key]]);
    const figures = [figure("exact match", arms.G1.em, others("em"), "%", "Answers the official scorer counts right, not on record included.")];
    const changed = results[pair].changed_answers;
    if (changed && changed.arms.G1) {
      const vector = changed.arms.A1k10;
      const rest = shown.filter((arm) => arm in changed.arms).map((arm) => [arm, changed.arms[arm].em]);
      figures.push(figure("answers that changed", changed.arms.G1.em, rest, "%",
        `The ${changed.questions} questions whose answer was different at another time.` +
        (vector ? ` Right on ${vector.vigencia_right_only} that vector search missed, wrong on ${vector.vigencia_wrong_only} it got (p = ${vector.mcnemar_p.toFixed(3)}).` : "")));
    }
    const cost = results[pair].cost_latency;
    if (cost && cost.vigencia_tokens_per_question) {
      const tokens = (kind) => kind.input_tokens_mean + kind.output_tokens_mean;
      const ours = cost.vigencia_tokens_per_question.input + cost.vigencia_tokens_per_question.output;
      const rest = shown.filter((arm) => arm in cost.by_request_kind).map((arm) => [arm, tokens(cost.by_request_kind[arm])]);
      figures.push(figure("model tokens per question", ours, rest, "", "Most questions are read by fixed rules and answered by a SelfGraph read in about 6 ms, with no model call.", 0));
    }
    document.getElementById("figures").replaceChildren(...figures);
  }
  const scope = results[pair].split ? `${results[pair].split}, ${results[pair].questions}` : `${results[pair].questions}`;
  document.getElementById("results-note").textContent = pair.endsWith(":test")
    ? `TimeQA ${scope} test questions scored once${devPair ? `, and ${results[devPair].questions} development questions` : ""}, the same model behind every system. Vigencia beats vector search where the answer changed over time and costs a fifth of the tokens; reading the whole page still scores higher overall.`
    : `TimeQA hard, ${results[pair].questions} development questions, the same model behind every system. Test results are still being scored.`;
  document.getElementById("results").hidden = false;
}

// ---------- start ----------

async function refreshCount() {
  try {
    const status = await api("/api/status");
    document.getElementById("ask-hint").textContent = status.live_model
      ? `${status.people} people on record. Questions in other wordings are read by a model, then answered from HydraDB.`
      : `${status.people} people on record. Questions must follow the benchmark's wording here, because the live model is off.`;
    return status;
  } catch (error) {
    document.getElementById("ask-hint").textContent = error.message;
    return null;
  }
}

function trackSections() {
  const links = [...document.querySelectorAll(".navlink")];
  const sections = links.map((link) => document.querySelector(link.getAttribute("href"))).filter(Boolean);
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (!entry.isIntersecting) continue;
      for (const link of links) link.classList.toggle("on", link.getAttribute("href") === `#${entry.target.id}`);
    }
  }, { rootMargin: "-45% 0px -50% 0px" });
  sections.forEach((section) => observer.observe(section));
}

async function start() {
  heroLines();
  trackSections();
  document.getElementById("ask-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const question = document.getElementById("question").value.trim();
    if (question.length >= 3) ask(question);
  });
  document.getElementById("add-form").addEventListener("submit", addPerson);
  let timer = null;
  document.getElementById("search").addEventListener("input", (event) => {
    clearTimeout(timer);
    timer = setTimeout(() => loadPeople(event.target.value), 150);
  });
  const status = await refreshCount();
  if (!status) return;
  state.live = status.live_model;
  if (!status.live_model) document.querySelector(".add").hidden = true;
  const chips = document.getElementById("try-chips");
  for (const item of TRY_QUESTIONS) {
    if (item.live && !status.live_model) continue;
    chips.append(el("button", { type: "button", class: "chip", onclick: () => ask(item.text, null, { aboutOpen: false }) }, item.text));
  }
  showResults(status.results);
  showcase();
  await loadPeople("");
}

start();
