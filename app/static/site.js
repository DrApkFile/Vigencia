"use strict";
// Every value from the server goes into the page with textContent, never as HTML.

const ARM_NAMES = {
  G1: "Vigencia (dated graph in HydraDB)",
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
const COMPARE_ARMS = ["G1", "A1k10", "A3k10", "A2k10", "A4", "A0"];

const state = { open: null, examples: [] };

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "class") node.className = value;
    else if (key === "onclick") node.addEventListener("click", value);
    else node.setAttribute(key, value);
  }
  for (const child of children) {
    if (child === null || child === undefined) continue;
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

// ---------- people ----------

async function loadPeople(query) {
  const people = await api(`/api/people?q=${encodeURIComponent(query)}`);
  const list = document.getElementById("people");
  list.replaceChildren(...people.map((p) => {
    const item = el("li", { onclick: () => openPerson(p.link) },
      el("span", {}, p.title),
      el("span", { class: "count" }, p.added ? "added" : `${p.questions} questions`));
    if (state.open === p.link) item.classList.add("on");
    item.dataset.link = p.link;
    return item;
  }));
}

function timelineBlock(facts) {
  const groups = new Map();
  for (const fact of facts) {
    if (!groups.has(fact.relation)) groups.set(fact.relation, []);
    groups.get(fact.relation).push(fact);
  }
  const starts = facts.map((f) => f.start).filter((v) => v !== null);
  const ends = facts.map((f) => f.end ?? f.start).filter((v) => v !== null);
  const low = Math.min(...starts), high = Math.max(...ends, low + 12);
  const block = el("div");
  for (const [relation, rows] of groups) {
    block.append(el("h3", {}, relation.replaceAll("_", " ")));
    for (const fact of rows.sort((a, b) => (a.start ?? 0) - (b.start ?? 0))) {
      const bar = el("div", { class: "bars" });
      if (fact.start !== null && Number.isFinite(low)) {
        const left = ((fact.start - low) / (high - low)) * 100;
        const right = (((fact.end ?? (fact.ongoing ? high : fact.start + 1)) - low) / (high - low)) * 100;
        bar.append(el("span", { style: `left:${left}%;width:${Math.max(1, right - left)}%` }));
      }
      block.append(el("div", { class: "fact" },
        el("div", { class: "when" }, span(fact)),
        el("div", {}, el("div", { class: "value" }, fact.value), el("div", { class: "sentence" }, `"${fact.sentence}"`), bar)));
    }
  }
  return block;
}

async function openPerson(link) {
  state.open = link;
  document.querySelectorAll("#people li").forEach((li) => li.classList.toggle("on", li.dataset.link === link));
  const card = document.getElementById("person-card");
  card.replaceChildren(el("p", { class: "empty" }, "Reading their timeline from HydraDB..."));
  try {
    const person = await api(`/api/person?link=${encodeURIComponent(link)}`);
    const parts = [el("h2", {}, person.title)];
    parts.push(el("p", { class: "hint" }, `${person.facts.length} dated facts, read back from HydraDB just now.`));
    if (person.benchmark.length) {
      const examples = el("div", { class: "examples" }, el("p", { class: "hint" }, "Benchmark questions about them (tap one to ask it):"));
      for (const item of person.benchmark.slice(0, 6)) {
        examples.append(el("button", { type: "button", onclick: () => ask(item.question, item) }, item.question));
      }
      parts.push(examples);
    }
    parts.push(person.facts.length ? timelineBlock(person.facts) : el("p", { class: "empty" }, "Nothing dated on record."));
    card.replaceChildren(...parts);
  } catch (error) {
    card.replaceChildren(el("p", { class: "note" }, error.message));
  }
}

// ---------- asking ----------

function factCard(fact, label) {
  const box = el("div");
  box.append(el("p", { class: "verdict" }, fact.value));
  box.append(el("p", { class: "hint" }, `${label} ${span(fact)}`));
  box.append(el("blockquote", {}, fact.sentence));
  if (fact.ended_before_window) {
    box.append(el("p", { class: "note" }, "This ended before the time you asked about; it is the latest one that started before it."));
  }
  return box;
}

function compareBlock(item) {
  const table = el("table", { class: "compare" });
  table.append(el("tr", {}, el("td", {}, "The benchmark's answer"), el("td", { class: "value" }, item.gold.length ? item.gold.join(" or ") : "not on record")));
  for (const arm of COMPARE_ARMS) {
    if (!(arm in item.answers)) continue;
    const { said, exact } = item.answers[arm];
    table.append(el("tr", {},
      el("td", {}, ARM_NAMES[arm]),
      el("td", { class: exact ? "right" : "wrong" }, said || "not on record")));
  }
  return el("div", {}, el("p", { class: "hint" }, `In the benchmark run (${item.batch}, ${item.split}), with the same model, each system answered (green means the official scorer counted it right):`), table);
}

async function ask(question, benchmarkItem) {
  const input = document.getElementById("question");
  input.value = question;
  const box = document.getElementById("answer");
  const button = document.querySelector("#ask-form button");
  box.hidden = false;
  box.replaceChildren(el("p", { class: "empty" }, "Reading the question and the timeline..."));
  button.disabled = true;
  try {
    const result = await api("/api/ask", { question, person: state.open });
    const parts = [];
    if (result.reading) {
      const r = result.reading;
      parts.push(el("div", { class: "path" },
        el("span", {}, r.subject), el("i", {}, "→"),
        el("span", { title: r.relation_meaning }, r.relation.replaceAll("_", " ")), el("i", {}, "→"),
        el("span", {}, r.when),
        el("i", {}, r.read_by === "template" ? "question read by fixed rules" : "question read by the model")));
    }
    if (result.status === "answered") {
      parts.push(factCard(result.answer, "On record"));
      const shown = new Set([result.answer.value]);
      for (const other of result.also_in_window || []) {
        if (shown.has(other.value)) continue;
        shown.add(other.value);
        parts.push(el("p", { class: "hint" }, `Also on record in that time: ${other.value} (${span(other)}).`));
      }
    } else {
      parts.push(el("p", { class: "verdict none" }, "Not on record"));
      parts.push(el("p", {}, result.reason));
    }
    if (result.timeline && result.timeline.length) {
      parts.push(el("details", {}, el("summary", {}, "Everything on record of this kind"), timelineBlock(result.timeline)));
    }
    if (benchmarkItem) parts.push(compareBlock(benchmarkItem));
    box.replaceChildren(...parts);
    if (result.person && result.person !== state.open) openPerson(result.person);
  } catch (error) {
    box.replaceChildren(el("p", { class: "note" }, error.message));
  } finally {
    button.disabled = false;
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
    }
  } catch (error) {
    status.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

// ---------- results ----------

function showResults(results) {
  const pairs = Object.keys(results);
  if (!pairs.length) return;
  const pair = pairs.find((p) => p.endsWith(":test")) || pairs[0];
  const arms = results[pair].arms;
  const rows = Object.keys(ARM_NAMES).filter((arm) => arm in arms);
  const table = document.getElementById("results");
  table.replaceChildren(el("tr", {}, ...["System", "Exact match", "Wrong answers", "Stale answers"].map((h) => el("th", {}, h))));
  for (const arm of rows) {
    const s = arms[arm];
    table.append(el("tr", {}, el("td", {}, ARM_NAMES[arm]), el("td", {}, `${s.em.toFixed(1)}%`),
      el("td", {}, `${s.wrong_answer_rate.toFixed(1)}%`), el("td", {}, `${s.stale_answer_rate.toFixed(1)}%`)));
  }
  document.getElementById("results-note").textContent = pair.endsWith(":test")
    ? `TimeQA hard, ${results[pair].questions} test questions, the same model behind every system.`
    : `TimeQA hard, ${results[pair].questions} development questions (test results are still being scored), the same model behind every system.`;
  document.getElementById("results-card").hidden = false;
}

// ---------- start ----------

async function start() {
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
  try {
    const status = await api("/api/status");
    document.getElementById("ask-hint").textContent = status.live_model
      ? `${status.people} people on record. Questions in other wordings are read by a model, then answered from HydraDB.`
      : `${status.people} people on record. Questions must follow the benchmark's wording here, because the live model is off.`;
    if (!status.live_model) document.querySelector(".add").hidden = true;
    showResults(status.results);
    await loadPeople("");
  } catch (error) {
    document.getElementById("ask-hint").textContent = error.message;
  }
}

start();
