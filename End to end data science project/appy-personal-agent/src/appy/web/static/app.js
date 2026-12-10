// Appy web app. Plain JavaScript, no build step.
//
// Everything that comes from mail, chat, documents or the model is shown with
// textContent (through `h`), never as HTML, so a message cannot run code in the app.

"use strict";

const TOKEN = document.querySelector('meta[name="appy-token"]').content;
const main = document.getElementById("main");

/* --- small helpers ------------------------------------------------------------------- */

function h(tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style") node.style.cssText = value; // CSSOM, which the CSP allows
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on") && typeof value === "function") {
      node.addEventListener(key.slice(2), value);
    } else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, String(value));
  }
  append(node, children);
  return node;
}

function append(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const SVG = "http://www.w3.org/2000/svg";

function icon(name, extra) {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("class", "icon" + (extra ? " " + extra : ""));
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVG, "use");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}

function plural(n, one, many) {
  return `${n} ${n === 1 ? one : many || one + "s"}`;
}

/* --- dates ----------------------------------------------------------------------------- */

// The API sends local wall times without a zone ("2026-11-29T10:00"), read as local time.
function parse(value) {
  if (!value) return null;
  const text = value.length === 10 ? value + "T00:00" : value;
  const date = new Date(text);
  return Number.isNaN(date.getTime()) ? null : date;
}

const fmt = {
  time: new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }),
  day: new Intl.DateTimeFormat(undefined, { weekday: "short", month: "short", day: "numeric" }),
  long: new Intl.DateTimeFormat(undefined, { weekday: "long", month: "long", day: "numeric" }),
  dow: new Intl.DateTimeFormat(undefined, { weekday: "short" }),
  month: new Intl.DateTimeFormat(undefined, { month: "long", year: "numeric" }),
};

function sameDay(a, b) {
  return a.getFullYear() === b.getFullYear() && a.getMonth() === b.getMonth() && a.getDate() === b.getDate();
}

function dayName(value) {
  const date = parse(value);
  if (!date) return "";
  const today = new Date();
  const tomorrow = new Date(today);
  tomorrow.setDate(today.getDate() + 1);
  const yesterday = new Date(today);
  yesterday.setDate(today.getDate() - 1);
  if (sameDay(date, today)) return "Today";
  if (sameDay(date, tomorrow)) return "Tomorrow";
  if (sameDay(date, yesterday)) return "Yesterday";
  return fmt.day.format(date);
}

function when(value) {
  const date = parse(value);
  if (!date) return "";
  if (value.length === 10) return dayName(value);
  return `${dayName(value)}, ${fmt.time.format(date)}`;
}

function timeOf(value) {
  const date = parse(value);
  return date ? fmt.time.format(date) : "";
}

function ago(value) {
  const date = parse(value);
  if (!date) return "";
  const minutes = Math.round((Date.now() - date.getTime()) / 60000);
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return dayName(value);
}

function isPast(value) {
  const date = parse(value);
  return date ? date.getTime() < Date.now() : false;
}

/* --- API ------------------------------------------------------------------------------- */

class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function api(path, body) {
  const options = { headers: { Accept: "application/json" }, credentials: "same-origin" };
  if (body !== undefined) {
    options.method = "POST";
    options.headers["Content-Type"] = "application/json";
    options.headers["X-Appy-Token"] = TOKEN;
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError(0, "Appy isn't answering. Is `appy web` still running?");
  }
  let data = null;
  try {
    data = await response.json();
  } catch {
    /* an empty or non-JSON answer */
  }
  if (!response.ok) {
    throw new ApiError(response.status, (data && data.error) || `Something went wrong (${response.status}).`);
  }
  return data;
}

/* --- toasts and dialogs ---------------------------------------------------------------- */

function toast(message, kind) {
  const box = document.getElementById("toasts");
  const node = h("div", { class: "toast" + (kind === "error" ? " error" : "") },
    icon(kind === "error" ? "alert" : "check"), h("span", { text: message }));
  box.append(node);
  setTimeout(() => node.remove(), kind === "error" ? 7000 : 4000);
}

const dialog = document.getElementById("confirm");

function confirmAction({ title, body, ok = "Confirm", danger = false }) {
  document.getElementById("confirm-title").textContent = title;
  const content = document.getElementById("confirm-body");
  content.replaceChildren(...[].concat(body).map((part) => (part instanceof Node ? part : h("p", { text: part }))));
  const okButton = document.getElementById("confirm-ok");
  okButton.textContent = ok;
  okButton.className = "btn " + (danger ? "danger" : "primary");
  const opener = document.activeElement;
  return new Promise((resolve) => {
    dialog.addEventListener(
      "close",
      () => {
        resolve(dialog.returnValue === "ok");
        if (opener && opener.isConnected) opener.focus();
      },
      { once: true },
    );
    dialog.returnValue = "cancel";
    dialog.showModal();
    dialog.querySelector('button[value="cancel"]').focus();
  });
}

async function withBusy(button, work) {
  if (button) {
    button.disabled = true;
    button.classList.add("busy");
    button.setAttribute("aria-busy", "true");
  }
  try {
    return await work();
  } catch (error) {
    toast(error.message, "error");
    return undefined;
  } finally {
    if (button && button.isConnected) {
      button.disabled = false;
      button.classList.remove("busy");
      button.removeAttribute("aria-busy");
    }
  }
}

/* --- shared pieces --------------------------------------------------------------------- */

function pageHead(title, { eyebrow, lede, actions } = {}) {
  return h("header", { class: "page-head" },
    h("div", {},
      eyebrow ? h("p", { class: "eyebrow", text: eyebrow }) : null,
      h("h1", { tabindex: "-1", text: title }),
      lede ? h("p", { class: "lede", text: lede }) : null),
    actions ? h("div", { class: "actions" }, actions) : null);
}

function card(title, iconName, children, { sub, flush, extra } = {}) {
  return h("section", { class: "card" + (flush ? " flush" : ""), "aria-label": title },
    h("div", { class: "card-head" },
      h("div", {}, h("h2", {}, iconName ? icon(iconName) : null, title), sub ? h("p", { class: "card-sub", text: sub }) : null),
      extra || null),
    children);
}

function empty(iconName, title, text, action) {
  return h("div", { class: "empty" },
    h("div", { class: "empty-icon" }, icon(iconName)),
    h("h3", { text: title }),
    text ? h("p", { text }) : null,
    action || null);
}

function chip(text, tone) {
  return h("span", { class: "chip" + (tone ? " " + tone : ""), text });
}

function skeleton() {
  return h("div", { class: "view skeleton", "aria-busy": "true", "aria-label": "Loading" },
    h("div", { class: "sk title" }),
    h("div", { class: "sk line", style: "width: 62%" }),
    h("div", { class: "sk block" }),
    h("div", { class: "sk block" }));
}

function failure(error, retry) {
  const offline = error.status === 0;
  return h("div", { class: "view" },
    h("div", { class: "card" },
      empty(offline ? "refresh" : "alert", offline ? "Can't reach Appy" : "This page didn't load",
        error.message,
        h("button", { class: "btn primary", type: "button", onclick: retry }, icon("refresh"), "Try again"))));
}

/* --- routes ---------------------------------------------------------------------------- */

const ROUTES = [
  { id: "today", title: "Today", icon: "today", group: "main" },
  { id: "chat", title: "Chat", icon: "chat", group: "main" },
  { id: "approvals", title: "Approvals", icon: "approvals", group: "main" },
  { id: "inbox", title: "Inbox", icon: "inbox", group: "main" },
  { id: "todos", title: "To-dos", icon: "todos", group: "main" },
  { id: "calendar", title: "Calendar", icon: "calendar", group: "plan" },
  { id: "week", title: "Weekly review", icon: "week", group: "plan" },
  { id: "money", title: "Money", icon: "money", group: "plan" },
  { id: "trips", title: "Trips", icon: "trips", group: "plan" },
  { id: "docs", title: "Notes & docs", icon: "docs", group: "plan" },
  { id: "settings", title: "Settings", icon: "settings", group: "app" },
  { id: "more", title: "More", icon: "more", group: "hidden" },
];
const TABS = ["today", "inbox", "approvals", "chat", "more"];
const VIEWS = {};
const badges = { approvals: 0, inbox: 0 };

function buildNav() {
  const side = document.getElementById("side-nav");
  const groups = { main: null, plan: "Plan", app: "Appy" };
  for (const [group, label] of Object.entries(groups)) {
    if (label) side.append(h("li", { class: "nav-group", "aria-hidden": "true", text: label }));
    for (const route of ROUTES.filter((r) => r.group === group)) {
      side.append(h("li", {}, h("a", { href: "#/" + route.id, "data-route": route.id },
        icon(route.icon), h("span", { text: route.title }), h("span", { class: "badge", hidden: true }))));
    }
  }
  const tabs = document.getElementById("tab-nav");
  for (const id of TABS) {
    const route = ROUTES.find((r) => r.id === id);
    tabs.append(h("li", {}, h("a", { href: "#/" + id, "data-route": id },
      icon(route.icon), h("span", { text: route.title }), h("span", { class: "badge", hidden: true }))));
  }
}

function setBadges(overview) {
  badges.approvals = overview.approvals || 0;
  badges.inbox = (overview.inbox && overview.inbox.urgent) || 0;
  for (const link of document.querySelectorAll("a[data-route]")) {
    const badge = link.querySelector(".badge");
    const count = badges[link.dataset.route] || 0;
    badge.hidden = count === 0;
    badge.textContent = count > 99 ? "99+" : String(count);
    badge.className = "badge" + (link.dataset.route === "inbox" ? " red" : "");
    const label = link.querySelector("span:not(.badge)").textContent;
    link.setAttribute("aria-label", count ? `${label}, ${count} waiting` : label);
  }
}

async function refreshBadges() {
  try {
    setBadges(await api("/api/overview"));
  } catch {
    /* badges are a nicety */
  }
}

function currentRoute() {
  const [, id, ...rest] = location.hash.replace(/^#/, "").split("/");
  const route = ROUTES.find((r) => r.id === id) || ROUTES[0];
  return { route, params: rest };
}

let renderCount = 0;

async function render({ focus = true } = {}) {
  const { route, params } = currentRoute();
  const mine = ++renderCount;
  document.title = `${route.title} · Appy`;
  document.getElementById("topbar-title").textContent = route.title;
  for (const link of document.querySelectorAll("a[data-route]")) {
    const active = link.dataset.route === route.id ||
      (link.dataset.route === "more" && !TABS.includes(route.id));
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  const slow = setTimeout(() => mine === renderCount && main.replaceChildren(skeleton()), 120);
  let node;
  try {
    node = await VIEWS[route.id](params);
  } catch (error) {
    node = failure(error, () => render());
  }
  clearTimeout(slow);
  if (mine !== renderCount) return; // the user moved on while this loaded
  main.replaceChildren(node);
  if (focus) {
    const heading = main.querySelector("h1");
    (heading || main).focus({ preventScroll: true });
    window.scrollTo({ top: 0 });
  }
}

const rerender = () => render({ focus: false });

/* --- Today ----------------------------------------------------------------------------- */

const NUDGE_TONE = { overdue: "red", due_soon: "amber", reminder: "accent", follow_up: "blue" };
const NUDGE_LABEL = { overdue: "Overdue", due_soon: "Due soon", reminder: "Reminder", follow_up: "Follow up" };

VIEWS.today = async () => {
  const data = await api("/api/overview");
  setBadges(data);
  const now = parse(data.now) || new Date();
  const view = h("div", { class: "view" });
  const busy = data.approvals || data.inbox.urgent || data.overdue.length || data.due_today.length;
  const lede = busy
    ? [
        data.approvals ? plural(data.approvals, "thing waits", "things wait") + " for your OK" : null,
        data.inbox.urgent ? plural(data.inbox.urgent, "urgent email") : null,
        data.overdue.length ? plural(data.overdue.length, "overdue task") : null,
      ].filter(Boolean).join(", ") || "Here's your day."
    : "Nothing pressing. A good day to get ahead.";

  view.append(h("section", { class: "hero" },
    h("p", { class: "eyebrow", text: fmt.long.format(now) }),
    h("h1", { tabindex: "-1", text: data.greeting }),
    h("p", { class: "lede", text: lede.charAt(0).toUpperCase() + lede.slice(1) + (busy ? "." : "") })));

  view.append(h("div", { class: "stats" },
    stat("#/approvals", data.approvals, "Waiting for approval", data.approvals ? "accent" : null),
    stat("#/inbox", data.inbox.urgent + data.inbox.needs_you, "Emails that need you", data.inbox.urgent ? "red" : null),
    stat("#/todos", data.overdue.length, "Overdue", data.overdue.length ? "red" : null),
    stat("#/todos", data.due_today.length, "Due today", data.due_today.length ? "amber" : null)));

  if (data.empty) {
    view.append(h("div", { class: "card" }, empty("spark", "Appy is ready when you are",
      "Connect your mail and calendar in Settings, or run `appy demo` to look around with a made-up week.",
      h("a", { class: "btn primary", href: "#/settings" }, "Open settings"))));
    return view;
  }

  for (const [a, b] of data.conflicts) {
    view.append(h("div", { class: "notice amber", role: "note" }, icon("alert"),
      h("div", {}, h("strong", { text: "Calendar clash: " }), `${a} overlaps ${b}.`)));
  }

  const schedule = data.events.length
    ? h("ul", { class: "list" }, data.events.map((e) => {
        const past = isPast(e.end);
        const live = !past && isPast(e.start);
        return h("li", {}, h("div", { class: "event" + (past ? " past" : "") + (live ? " now" : "") },
          h("div", { class: "row-time", text: timeOf(e.start) }),
          h("div", { class: "event-bar", "aria-hidden": "true" }),
          h("div", { class: "row-main" },
            h("div", { class: "row-title", text: e.title }),
            h("div", { class: "row-meta" },
              h("span", { text: `${timeOf(e.start)} – ${timeOf(e.end)}` }),
              e.location ? h("span", { text: e.location }) : null,
              live ? chip("Now", "green") : null))));
      }))
    : empty("calendar", "A clear calendar", "Nothing scheduled today.");
  view.append(h("div", { class: "grid-2" },
    card("Today's schedule", "calendar", schedule, { extra: h("a", { class: "small", href: "#/calendar" }, "Week") }),
    card("People and promises", "user", nudgeList(data.nudges), {
      extra: h("a", { class: "small", href: "#/todos" }, "All"),
    })));

  const tasks = [...data.overdue.map((t) => ({ ...t, late: true })), ...data.due_today];
  const goals = [];
  for (const m of data.milestones) {
    goals.push(h("li", { class: "row" }, icon("spark"),
      h("div", { class: "row-main" }, h("div", { class: "row-title", text: m.title }),
        h("div", { class: "row-meta" }, h("span", { text: m.goal }), h("span", { text: "due " + dayName(m.due) })))));
  }
  for (const g of data.stale_goals) {
    goals.push(h("li", { class: "row" }, icon("clock"),
      h("div", { class: "row-main" }, h("div", { class: "row-title", text: g.title }),
        h("div", { class: "row-meta" }, h("span", { text: "No progress logged lately. A small step today?" })))));
  }
  view.append(h("div", { class: "grid-2" },
    card("Tasks", "todos", tasks.length
      ? h("ul", { class: "list" }, tasks.map((t) => taskRow(t, rerender)))
      : empty("check", "All caught up", "No tasks due today.")),
    card("Goals", "spark", goals.length ? h("ul", { class: "list" }, goals) : empty("spark", "On track", "No milestones due this week."))));

  view.append(h("p", { class: "footer-note" }, icon("approvals", "sm"),
    "Nothing leaves Appy until you approve it."));
  return view;
};

function stat(href, value, label, tone) {
  return h("a", { class: "stat" + (tone ? " tone-" + tone : ""), href },
    h("span", { class: "stat-value", text: String(value) }),
    h("span", { class: "stat-label", text: label }));
}

function nudgeList(nudges) {
  if (!nudges.length) return empty("user", "No loose ends", "Promises you make and asks you're waiting on show up here.");
  return h("ul", { class: "list" }, nudges.slice(0, 6).map((n) => h("li", { class: "row" },
    h("div", { class: "row-main" },
      h("div", { class: "row-meta" }, chip(NUDGE_LABEL[n.kind] || n.kind, NUDGE_TONE[n.kind]),
        n.due ? h("span", { text: when(n.due) }) : null),
      h("div", { class: "row-title", style: "margin-top: 4px", text: n.text })),
    n.commitment_id || n.reminder_id
      ? h("button", {
          class: "check", type: "button", "aria-label": "Mark done: " + n.text,
          onclick: (event) => withBusy(event.currentTarget, async () => {
            if (n.reminder_id) await api(`/api/reminders/${n.reminder_id}/done`, {});
            else await api(`/api/commitments/${n.commitment_id}/done`, {});
            toast("Marked done.");
            rerender();
          }),
        }, icon("check"))
      : null)));
}

function taskRow(task, after) {
  const late = task.late || (task.due && isPast(task.due));
  const check = h("button", {
    class: "check", type: "button", "aria-label": "Mark done: " + task.title,
    onclick: () => withBusy(check, async () => {
      check.classList.add("done");
      await api(`/api/tasks/${task.id}/done`, {});
      toast(`Done: ${task.title}`);
      after();
    }),
  }, icon("check"));
  return h("li", { class: "row" },
    check,
    h("div", { class: "row-main" },
      h("div", { class: "row-title", text: task.title }),
      h("div", { class: "row-meta" },
        task.due ? h("span", { text: (late ? "was due " : "due ") + when(task.due) }) : h("span", { text: "no date" }),
        late ? chip("Overdue", "red") : null,
        task.priority === 1 ? chip("High", "amber") : null)));
}

/* --- Chat ------------------------------------------------------------------------------ */

const chatState = loadChat();

// getRandomValues works on plain http too (phones on the same Wi-Fi), randomUUID doesn't.
function newSession() {
  const bytes = crypto.getRandomValues(new Uint8Array(6));
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

/* On the test server each tester chats with their own free Groq key. It is kept in this
   browser only and sent with each chat message, never saved on the server. */
const KEY_STORE = "appy-groq-key";

function groqKey() {
  try {
    return localStorage.getItem(KEY_STORE) || "";
  } catch {
    return "";
  }
}

function setGroqKey(key) {
  try {
    if (key) localStorage.setItem(KEY_STORE, key);
    else localStorage.removeItem(KEY_STORE);
  } catch {
    /* storage can be off */
  }
}

function keyForm(onSaved) {
  const input = h("input", {
    type: "password", id: "groq-key", autocomplete: "off", spellcheck: "false",
    placeholder: "gsk_...", "aria-describedby": "groq-key-hint",
  });
  const save = h("button", { class: "btn primary", type: "submit" }, "Save key");
  return h("form", {
    class: "stack",
    onsubmit: (event) => {
      event.preventDefault();
      const key = input.value.trim();
      if (!/^[A-Za-z0-9_-]{20,200}$/.test(key)) {
        toast("That doesn't look like a Groq key. Copy it again from Groq.", "error");
        return;
      }
      setGroqKey(key);
      toast("Key saved in this browser.");
      onSaved();
    },
  },
  h("div", { class: "field" },
    h("label", { for: "groq-key", text: "Your Groq key" }),
    input,
    h("p", { class: "hint", id: "groq-key-hint" },
      "Free, no card needed: sign up at ",
      h("a", { href: "https://console.groq.com/keys", target: "_blank", rel: "noopener noreferrer" }, "console.groq.com/keys"),
      ", choose Create API Key and paste it here. It stays in this browser and is sent only with your chat messages.")),
  h("div", { class: "actions" }, save));
}

function loadChat() {
  try {
    return JSON.parse(sessionStorage.getItem("appy-chat") || "null") || { session: newSession(), log: [] };
  } catch {
    return { session: newSession(), log: [] };
  }
}

function saveChat() {
  try {
    sessionStorage.setItem("appy-chat", JSON.stringify(chatState));
  } catch {
    /* private mode */
  }
}

// A safe, tiny reading of the model's markdown: paragraphs, bullet lists, **bold**, `code`.
function richText(text) {
  const out = [];
  let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trimEnd();
    const bullet = line.match(/^\s*(?:[-*•]|\d+\.)\s+(.*)$/);
    if (bullet) {
      if (!list) out.push((list = h("ul")));
      list.append(h("li", {}, inline(bullet[1])));
      continue;
    }
    list = null;
    if (line.trim()) out.push(h("p", {}, inline(line.replace(/^#+\s*/, ""))));
  }
  return out;
}

function inline(text) {
  const parts = [];
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    parts.push(text.slice(last, match.index));
    const token = match[0];
    parts.push(token.startsWith("**") ? h("strong", { text: token.slice(2, -2) }) : h("code", { text: token.slice(1, -1) }));
    last = match.index + token.length;
  }
  parts.push(text.slice(last));
  return parts;
}

function chatBubble(entry) {
  if (entry.role === "you") {
    return h("li", { class: "msg you" }, h("div", { class: "bubble", text: entry.text }));
  }
  const extra = [];
  for (const id of entry.approvals || []) {
    extra.push(h("a", { class: "chip accent", href: "#/approvals" }, icon("approvals", "sm"), `Approval #${id} is waiting for you`));
  }
  return h("li", { class: "msg appy" + (entry.error ? " error" : "") },
    h("div", { class: "avatar" }, h("img", { src: "/icon.svg", alt: "", width: 30, height: 30 })),
    h("div", { class: "bubble" }, h("span", { class: "visually-hidden", text: "Appy: " }),
      entry.error ? h("p", { text: entry.text }) : richText(entry.text),
      extra.length ? h("div", { class: "bubble-extra" }, extra) : null));
}

VIEWS.chat = async () => {
  const settings = await api("/api/settings");
  const view = h("div", { class: "view chat" });
  view.append(pageHead("Chat", { lede: "Ask Appy anything about your day. Anything it wants to send waits in Approvals." }));
  if (settings.own_key && !groqKey()) {
    view.append(card("Add your Groq key to chat", "chat", keyForm(rerender),
      { sub: "Everything else in Appy works without one." }));
    return view;
  }
  if (!settings.chat_ready) {
    view.append(h("div", { class: "card" },
      empty("chat", "Chat needs a model",
        "Everything else in Appy works without one. Start Appy with a Claude key, or with a free open model on Groq or on this computer:",
        h("pre", { class: "code-block", text: "export ANTHROPIC_API_KEY=sk-ant-...\nappy web\n\n# or free, on Groq's servers\nexport GROQ_API_KEY=gsk_...\nappy web --provider groq\n\n# or free, on this computer\nollama pull qwen3:4b-instruct\nappy web --provider ollama" }))));
    return view;
  }
  const log = h("ol", { class: "chat-log", "aria-live": "polite", "aria-label": "Conversation" });
  for (const entry of chatState.log) log.append(chatBubble(entry));
  const suggestions = h("div", { class: "suggestions", "aria-label": "Suggestions" },
    ["What's on my plate today?", "What do I owe people?", "Plan my week", "Draft a reply to my most urgent email"]
      .map((text) => h("button", { class: "suggestion", type: "button", text, onclick: () => send(text) })));
  const input = h("textarea", { rows: 1, placeholder: "Message Appy", "aria-label": "Message Appy", maxlength: 8000 });
  const button = h("button", { class: "btn primary icon-only", type: "submit", "aria-label": "Send" }, icon("send"));
  const form = h("form", { class: "composer", onsubmit: (event) => { event.preventDefault(); send(input.value); } }, input, button);

  const grow = () => {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 180) + "px";
  };
  input.addEventListener("input", grow);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  async function send(text) {
    const message = text.trim();
    if (!message || button.disabled) return;
    suggestions.remove();
    input.value = "";
    grow();
    const mine = { role: "you", text: message };
    chatState.log.push(mine);
    log.append(chatBubble(mine));
    const typing = h("li", { class: "msg appy" },
      h("div", { class: "avatar" }, h("img", { src: "/icon.svg", alt: "", width: 30, height: 30 })),
      h("div", { class: "bubble" }, h("span", { class: "visually-hidden", text: "Appy is thinking" }),
        h("span", { class: "typing", "aria-hidden": "true" }, h("span"), h("span"), h("span"))));
    log.append(typing);
    typing.scrollIntoView({ block: "end", behavior: "smooth" });
    button.disabled = true;
    let entry;
    try {
      const body = { message, session: chatState.session };
      if (settings.own_key) body.groq_key = groqKey();
      const reply = await api("/api/chat", body);
      entry = { role: "appy", text: reply.text || "(no reply)", approvals: reply.approvals };
      if (reply.approvals.length) refreshBadges();
    } catch (error) {
      entry = { role: "appy", text: error.message, error: true };
    }
    typing.remove();
    chatState.log.push(entry);
    saveChat();
    const node = chatBubble(entry);
    log.append(node);
    node.scrollIntoView({ block: "end", behavior: "smooth" });
    button.disabled = false;
    input.focus();
  }

  view.append(log);
  if (!chatState.log.length) view.append(suggestions);
  view.append(form);
  if (chatState.log.length) {
    view.append(h("div", { class: "actions" }, h("button", {
      class: "btn ghost small", type: "button",
      onclick: () => {
        chatState.log = [];
        chatState.session = newSession();
        saveChat();
        rerender();
      },
    }, "Start a new conversation")));
  }
  requestAnimationFrame(() => log.lastElementChild && log.lastElementChild.scrollIntoView({ block: "end" }));
  return view;
};

/* --- Approvals ------------------------------------------------------------------------- */

const SEND_MODE = {
  outbox: "written to Appy's outbox on this computer (nothing is sent)",
  local: "added to Appy's own calendar",
  gmail: "sent from your Gmail",
  smtp: "sent by email",
  slack: "posted to Slack",
  whatsapp: "sent on WhatsApp",
  google: "added to Google Calendar",
};

function approvedText(result) {
  if (!result) return "Approved.";
  const saved = result.match(/[\\/]outbox[\\/](.+)$/);
  if (saved) return `Approved. Saved in Appy's outbox as ${saved[1]}; nothing was sent.`;
  return `Approved: ${result}`;
}

function where(mode) {
  return SEND_MODE[mode] || `handled by ${mode}`;
}

VIEWS.approvals = async () => {
  const data = await api("/api/approvals");
  badges.approvals = data.pending.length;
  const view = h("div", { class: "view" });
  view.append(pageHead("Approvals", {
    lede: "Anything Appy wants to send or change outside the app waits here. Read it, edit it, then decide.",
  }));
  if (!data.pending.length) {
    view.append(h("div", { class: "card" }, empty("approvals", "Nothing waiting",
      "When Appy drafts an email, a message or an invite, it shows up here first. Nothing goes out until you approve it.")));
  }
  for (const item of data.pending) view.append(approvalCard(item, data.sending));
  if (data.recent.length) {
    view.append(card("Recently decided", "clock", h("ul", { class: "list" }, data.recent.map((a) => h("li", { class: "row" },
      h("div", { class: "row-main" },
        h("div", { class: "row-title", text: a.summary }),
        h("div", { class: "row-meta" },
          chip(a.status, a.status === "approved" || a.status === "executed" ? "green" : a.status === "rejected" ? null : "red"),
          a.result ? h("span", { text: a.result }) : null,
          h("span", { text: ago(a.created_at) })))))), { flush: true }));
  }
  return view;
};

function approvalCard(item, sending) {
  const kind = item.email ? "email" : item.chat ? "chat" : item.invite ? "invite" : "other";
  const mode = kind === "email" ? sending.email : kind === "chat" ? sending[item.chat.platform] : kind === "invite" ? sending.calendar : null;
  const body = h("div", { class: "stack" });
  const node = h("article", { class: "card approval", "aria-labelledby": `approval-${item.id}` },
    h("div", { class: "approval-head" },
      h("div", { class: "approval-icon" }, icon(kind === "email" ? "mail" : kind === "chat" ? "hash" : kind === "invite" ? "calendar" : "approvals")),
      h("div", { class: "row-main" },
        h("h2", { id: `approval-${item.id}`, text: item.summary }),
        h("div", { class: "row-meta" }, h("span", { text: `#${item.id}` }), h("span", { text: ago(item.created_at) }),
          item.email && item.email.edited ? chip("Edited by you", "accent") : null))),
    body);

  if (kind === "email") showEmail();
  else if (kind === "chat") {
    body.append(h("dl", { class: "kv" },
      h("dt", { text: "Where" }), h("dd", { text: item.chat.platform === "whatsapp" ? "WhatsApp" : "Slack" }),
      h("dt", { text: "To" }), h("dd", { text: item.chat.to }),
      item.chat.thread ? [h("dt", { text: "Thread" }), h("dd", { text: item.chat.thread })] : null),
    h("pre", { class: "letter", text: item.chat.text }));
  } else if (kind === "invite") {
    const inv = item.invite;
    body.append(h("dl", { class: "kv" },
      h("dt", { text: "What" }), h("dd", { text: inv.title }),
      h("dt", { text: "When" }), h("dd", { text: `${when(inv.start)} – ${timeOf(inv.end)}` }),
      inv.location ? [h("dt", { text: "Where" }), h("dd", { text: inv.location })] : null,
      h("dt", { text: "Guests" }), h("dd", { text: (inv.attendees || []).join(", ") || "none" })),
    inv.notes ? h("pre", { class: "letter", text: inv.notes }) : null);
  }

  if (mode) body.append(h("p", { class: "where" }, icon("send", "sm"), `If you approve, it is ${where(mode)}.`));

  const approve = h("button", {
    class: "btn primary", type: "button",
    onclick: async () => {
      const target = item.email ? item.email.to : item.chat ? item.chat.to : null;
      const ok = await confirmAction({
        title: kind === "email" ? "Send this email?" : kind === "chat" ? "Send this message?" : "Approve this?",
        body: [item.summary, target ? `To: ${target}` : null, mode ? `It will be ${where(mode)}.` : null].filter(Boolean),
        ok: kind === "invite" ? "Approve" : "Approve and send",
      });
      if (!ok) return;
      await withBusy(approve, async () => {
        const done = await api(`/api/approvals/${item.id}/approve`, {});
        toast(approvedText(done.result));
        refreshBadges();
        rerender();
      });
    },
  }, icon("check"), "Approve");
  const reject = h("button", {
    class: "btn danger", type: "button",
    onclick: async () => {
      const ok = await confirmAction({ title: "Reject this?", body: [item.summary, "Nothing will be sent."], ok: "Reject", danger: true });
      if (!ok) return;
      await withBusy(reject, async () => {
        await api(`/api/approvals/${item.id}/reject`, {});
        toast("Rejected. Nothing was sent.");
        refreshBadges();
        rerender();
      });
    },
  }, icon("x"), "Reject");
  const edit = item.email && item.email.editable
    ? h("button", { class: "btn secondary", type: "button", onclick: () => editEmail() }, icon("edit"), "Edit")
    : null;
  const actions = h("div", { class: "actions" }, approve, edit, reject);
  node.append(actions);
  return node;

  function showEmail() {
    const e = item.email;
    body.replaceChildren(
      h("dl", { class: "kv" },
        h("dt", { text: "To" }), h("dd", { text: e.to }),
        h("dt", { text: "Subject" }), h("dd", { text: e.subject }),
        e.in_reply_to ? [h("dt", { text: "Replying to" }), h("dd", { text: `${e.in_reply_to.sender}: ${e.in_reply_to.subject}` })] : null),
      h("pre", { class: "letter", tabindex: "0", "aria-label": "Email body", text: e.body }));
  }

  function editEmail() {
    const e = item.email;
    const subject = h("input", { type: "text", id: `subject-${item.id}`, value: e.subject, maxlength: 300 });
    const text = h("textarea", { id: `body-${item.id}`, rows: 10, maxlength: 20000 });
    text.value = e.body;
    const save = h("button", { class: "btn primary", type: "submit" }, "Save changes");
    const form = h("form", {
      class: "stack",
      onsubmit: (event) => {
        event.preventDefault();
        withBusy(save, async () => {
          const result = await api(`/api/drafts/${e.draft_id}`, { subject: subject.value, body: text.value });
          toast(result.changed ? "Draft updated. Appy will learn from your edit." : "No changes.");
          rerender();
        });
      },
    },
    h("div", { class: "field" }, h("label", { for: subject.id, text: "Subject" }), subject),
    h("div", { class: "field" }, h("label", { for: text.id, text: "Message" }), text),
    h("div", { class: "actions" }, save, h("button", { class: "btn ghost", type: "button", onclick: () => rerender() }, "Cancel")));
    body.replaceChildren(h("dl", { class: "kv" }, h("dt", { text: "To" }), h("dd", { text: e.to })), form);
    actions.hidden = true;
    text.focus();
  }
}

/* --- Inbox ----------------------------------------------------------------------------- */

const LABELS = [
  { id: "urgent", title: "Urgent", tone: "red" },
  { id: "needs_you", title: "Needs you", tone: "amber" },
  { id: "fyi", title: "FYI", tone: "blue" },
  { id: "ignore", title: "Ignore", tone: null },
];
let inboxFilter = "attention";
let openMessage = null;

VIEWS.inbox = async () => {
  const [data, chats] = await Promise.all([api("/api/inbox?days=14"), api("/api/chats")]);
  const view = h("div", { class: "view" });
  view.append(pageHead("Inbox", { lede: "Appy sorts your mail by what needs you. Change a label and it remembers." }));
  if (!data.connected) {
    view.append(h("div", { class: "notice", role: "note" }, icon("mail"),
      h("p", {}, "Showing mail already in Appy. ", h("a", { href: "#/settings" }, "Connect Gmail"), " to sort your real inbox.")));
  }
  const filters = [
    { id: "attention", title: "Needs attention", count: data.counts.urgent + data.counts.needs_you },
    ...LABELS.map((l) => ({ ...l, count: data.counts[l.id] || 0 })),
    { id: "chat", title: "Slack", count: chats.messages.length },
  ];
  const seg = h("div", { class: "scroll-x" }, h("div", { class: "seg", role: "group", "aria-label": "Show" },
    filters.map((f) => h("button", {
      type: "button", "aria-pressed": String(inboxFilter === f.id),
      onclick: () => { inboxFilter = f.id; rerender(); },
    }, f.title, h("span", { class: "count", text: String(f.count) })))));
  view.append(seg);

  if (inboxFilter === "chat") {
    view.append(chats.messages.length
      ? h("div", { class: "card flush" }, h("ul", { class: "list" }, chats.messages.map((m) => h("li", { class: "row" },
          h("div", { class: "row-main" },
            h("div", { class: "row-meta" }, h("strong", { style: "color: var(--text)", text: m.sender }),
              h("span", { text: m.channel_name === "direct message" ? "Direct message" : "#" + m.channel_name }),
              h("span", { text: ago(m.sent_at) })),
            h("div", { style: "margin-top: 2px; overflow-wrap: anywhere", text: m.text }))))))
      : h("div", { class: "card" }, empty("hash", "No Slack messages yet",
          chats.connected ? "Press Sync to read the last two days." : "Connect Slack in Settings to see messages here.")));
    return view;
  }

  const shown = data.messages.filter((m) => inboxFilter === "attention" ? m.label === "urgent" || m.label === "needs_you" : m.label === inboxFilter);
  if (!shown.length) {
    view.append(h("div", { class: "card" }, inboxFilter === "attention"
      ? empty("check", "Inbox zero, in spirit", "Nothing urgent or waiting on you right now.")
      : empty("inbox", "Nothing here", "No messages with this label in the last two weeks.")));
    return view;
  }
  const list = h("ul", { class: "list" });
  for (const m of shown) list.append(mailRow(m));
  view.append(h("div", { class: "card flush" }, list));
  return view;
};

function senderName(sender) {
  const match = sender.match(/^\s*"?([^"<]+?)"?\s*<[^>]+>\s*$/);
  return match ? match[1] : sender;
}

function mailRow(m) {
  const label = LABELS.find((l) => l.id === m.label);
  const detail = h("div", { class: "stack", hidden: openMessage !== m.id, style: "margin-top: 12px" });
  const toggle = h("button", {
    class: "btn ghost small", type: "button", "aria-expanded": String(openMessage === m.id), "aria-controls": `mail-${m.id}`,
    onclick: async () => {
      const open = toggle.getAttribute("aria-expanded") !== "true";
      toggle.setAttribute("aria-expanded", String(open));
      toggle.lastChild.textContent = open ? "Hide" : "Open";
      detail.hidden = !open;
      openMessage = open ? m.id : null;
      if (open && !detail.childElementCount) await fillDetail();
    },
  }, icon("chevron", "sm"), h("span", { text: openMessage === m.id ? "Hide" : "Open" }));
  detail.id = `mail-${m.id}`;
  if (openMessage === m.id) fillDetail();

  async function fillDetail() {
    detail.replaceChildren(h("div", { class: "sk line" }), h("div", { class: "sk line", style: "width: 70%" }));
    try {
      const full = await api(`/api/messages/${encodeURIComponent(m.id)}`);
      const forSender = h("input", { type: "checkbox", id: `sender-${m.id}` });
      detail.replaceChildren(
        h("dl", { class: "kv small" },
          h("dt", { text: "From" }), h("dd", { text: full.sender }),
          h("dt", { text: "To" }), h("dd", { text: full.to.join(", ") }),
          full.cc.length ? [h("dt", { text: "Cc" }), h("dd", { text: full.cc.join(", ") })] : null,
          h("dt", { text: "When" }), h("dd", { text: when(full.received_at) })),
        h("pre", { class: "letter", tabindex: "0", "aria-label": "Message", text: full.body }),
        h("div", { class: "stack" },
          h("p", { class: "label", text: "Move to" }),
          h("div", { class: "actions" }, LABELS.filter((l) => l.id !== m.label).map((l) => h("button", {
            class: "btn secondary small", type: "button",
            onclick: (event) => withBusy(event.currentTarget, async () => {
              const result = await api(`/api/messages/${encodeURIComponent(m.id)}/label`, { label: l.id, sender: forSender.checked });
              toast(forSender.checked ? `${l.title} from now on for ${result.applied_to}.` : `Moved to ${l.title}.`);
              rerender();
            }),
          }, l.title))),
          h("label", { class: "small", for: forSender.id, style: "display: flex; gap: 8px; align-items: center" }, forSender,
            "Always use this label for this sender")));
    } catch (error) {
      detail.replaceChildren(h("p", { class: "muted", text: error.message }));
    }
  }

  return h("li", {},
    h("div", { class: "row" },
      h("div", { class: "row-main" },
        h("div", { class: "row-meta" },
          h("strong", { style: "color: var(--text); font-weight: 620", text: senderName(m.sender) }),
          h("span", { text: ago(m.received_at) }),
          label ? chip(label.title, label.tone) : null),
        h("div", { class: "row-title", style: "margin-top: 2px", text: m.subject || "(no subject)" }),
        h("div", { class: "muted small", style: "overflow-wrap: anywhere", text: m.snippet.replace(/\s+/g, " ").slice(0, 160) }),
        m.reason ? h("div", { class: "row-meta" }, icon("spark", "sm"), h("span", { text: m.reason })) : null),
      h("div", { class: "row-side" }, toggle)),
    detail);
}

/* --- To-dos ---------------------------------------------------------------------------- */

let addKind = "task";

VIEWS.todos = async () => {
  const data = await api("/api/followups");
  const view = h("div", { class: "view" });
  view.append(pageHead("To-dos", { lede: "Tasks, reminders, and the promises between you and other people." }));
  view.append(addForm());

  view.append(h("div", { class: "grid-2" },
    card("Tasks", "todos", data.tasks.length
      ? h("ul", { class: "list" }, data.tasks.map((t) => taskRow(t, rerender)))
      : empty("check", "No open tasks", "Add one above, or ask Appy in Chat.")),
    card("Reminders", "clock", data.reminders.length
      ? h("ul", { class: "list" }, data.reminders.map((r) => h("li", { class: "row" },
          h("button", {
            class: "check", type: "button", "aria-label": "Mark done: " + r.text,
            onclick: (event) => withBusy(event.currentTarget, async () => {
              await api(`/api/reminders/${r.id}/done`, {});
              toast("Reminder cleared.");
              rerender();
            }),
          }, icon("check")),
          h("div", { class: "row-main" }, h("div", { class: "row-title", text: r.text }),
            h("div", { class: "row-meta" }, h("span", { text: when(r.at) }), r.due ? chip("Now", "accent") : null)))))
      : empty("clock", "No reminders", "Try “Renew passport” for “next friday 9am”."))));

  view.append(h("div", { class: "grid-2" },
    card("You owe", "send", promiseList(data.i_owe, "Nothing you've promised is open."), { sub: "Asks people sent you, and things you said you'd do" }),
    card("Waiting on", "user", promiseList(data.waiting_on, "Nobody owes you an answer right now."), { sub: "Asks you sent that haven't been answered" })));
  return view;
};

function promiseList(items, none) {
  if (!items.length) return empty("check", "All clear", none);
  return h("ul", { class: "list" }, items.map((c) => {
    const late = c.due && isPast(c.due);
    return h("li", { class: "row" },
      h("div", { class: "row-main" },
        h("div", { class: "row-meta" }, h("strong", { style: "color: var(--text)", text: c.person }),
          c.due ? h("span", { text: (late ? "was due " : "due ") + when(c.due) }) : null, late ? chip("Overdue", "red") : null),
        h("div", { style: "margin-top: 2px; overflow-wrap: anywhere", text: c.what })),
      h("div", { class: "row-side" },
        h("button", {
          class: "btn ghost small icon-only", type: "button", "aria-label": `Drop: ${c.what}`, title: "Drop",
          onclick: (event) => withBusy(event.currentTarget, async () => {
            await api(`/api/commitments/${c.id}/dropped`, {});
            toast("Dropped.");
            rerender();
          }),
        }, icon("x")),
        h("button", {
          class: "check", type: "button", "aria-label": `Done: ${c.what}`,
          onclick: (event) => withBusy(event.currentTarget, async () => {
            await api(`/api/commitments/${c.id}/done`, {});
            toast(`Closed the loop with ${c.person}.`);
            rerender();
          }),
        }, icon("check"))));
  }));
}

function addForm() {
  const kinds = [
    { id: "task", title: "Task", placeholder: "Book the dentist", whenLabel: "Due (optional)" },
    { id: "reminder", title: "Reminder", placeholder: "Call Mom", whenLabel: "Remind me" },
    { id: "promise", title: "Promise", placeholder: "Send Priya the slides", whenLabel: "Due (optional)" },
  ];
  const kind = kinds.find((k) => k.id === addKind);
  const what = h("input", { type: "text", id: "add-what", placeholder: kind.placeholder, required: true, maxlength: 300, autocomplete: "off" });
  const person = h("input", { type: "text", id: "add-person", placeholder: "Who to", maxlength: 120, autocomplete: "off" });
  const due = h("input", { type: "text", id: "add-when", placeholder: "friday 3pm", required: addKind === "reminder", maxlength: 60, autocomplete: "off" });
  const save = h("button", { class: "btn primary", type: "submit" }, icon("plus"), "Add");
  const form = h("form", {
    class: "card stack", "aria-label": "Add",
    onsubmit: (event) => {
      event.preventDefault();
      withBusy(save, async () => {
        if (addKind === "task") await api("/api/tasks", { title: what.value, due: due.value });
        else if (addKind === "reminder") await api("/api/reminders", { text: what.value, at: due.value });
        else {
          const added = await api("/api/commitments", { direction: "i_owe", person: person.value, what: what.value, due: due.value });
          if (added.id === null) {
            toast("That promise is already on the list.");
            return;
          }
        }
        toast(`${kind.title} added.`);
        rerender();
      });
    },
  },
  h("div", { class: "seg", role: "radiogroup", "aria-label": "Add a" }, kinds.map((k) => h("button", {
    type: "button", role: "radio", "aria-checked": String(k.id === addKind),
    onclick: () => { addKind = k.id; rerender(); },
  }, k.title))),
  addKind === "promise" ? h("div", { class: "field" }, h("label", { for: person.id, text: "To" }), person) : null,
  h("div", { class: "form-row inline" },
    h("div", { class: "field" }, h("label", { for: what.id, text: addKind === "task" ? "What" : addKind === "reminder" ? "Remind me to" : "What you promised" }), what),
    h("div", { class: "field" }, h("label", { for: due.id, text: kind.whenLabel }), due),
    save),
  h("p", { class: "hint", text: "Write dates the way you'd say them: “tomorrow 9am”, “friday”, “2026-12-03 14:00”." }));
  if (addKind === "promise") person.required = true;
  return form;
}

/* --- Calendar -------------------------------------------------------------------------- */

let slotMinutes = 30;

VIEWS.calendar = async () => {
  const data = await api(`/api/calendar?days=7&minutes=${slotMinutes}`);
  const view = h("div", { class: "view" });
  view.append(pageHead("Calendar", {
    lede: data.connected ? `The next seven days, synced from ${data.connected === "google" ? "Google Calendar" : data.connected}.` : "The next seven days in Appy's calendar.",
  }));
  const today = new Date();
  const days = h("div", { class: "card flush", role: "list", "aria-label": "Next seven days" }, data.days.map((d) => {
    const date = parse(d.date);
    return h("section", { class: "day" + (sameDay(date, today) ? " today" : ""), role: "listitem", "aria-label": fmt.long.format(date) },
      h("div", { class: "day-label", "aria-hidden": "true" },
        h("span", { class: "dow", text: sameDay(date, today) ? "Today" : fmt.dow.format(date) }),
        h("span", { class: "num", text: String(date.getDate()) })),
      d.events.length
        ? h("ul", { class: "list" }, d.events.map((e) => h("li", { class: "event" + (isPast(e.end) ? " past" : "") },
            h("div", { class: "event-bar", "aria-hidden": "true" }),
            h("div", { class: "row-main" },
              h("div", { class: "row-title", text: e.title }),
              h("div", { class: "row-meta" }, h("span", { text: `${timeOf(e.start)} – ${timeOf(e.end)}` }), e.location ? h("span", { text: e.location }) : null)))))
        : h("p", { class: "free", text: "Free" }));
  }));
  view.append(days);
  const seg = h("div", { class: "seg", role: "group", "aria-label": "Meeting length" }, [30, 60].map((m) => h("button", {
    type: "button", "aria-pressed": String(slotMinutes === m), onclick: () => { slotMinutes = m; rerender(); },
  }, `${m} min`)));
  view.append(card("Good times to meet", "spark", data.slots.length
    ? h("ul", { class: "list" }, data.slots.map((s) => h("li", { class: "row" },
        icon("clock"),
        h("div", { class: "row-main" }, h("div", { class: "row-title", text: `${when(s.start)} – ${timeOf(s.end)}` }),
          h("div", { class: "row-meta" }, h("span", { text: s.why }))))))
    : empty("calendar", "No free slots", "Your working hours look full this week."), {
    sub: "Inside your working hours, with a buffer around meetings", extra: seg,
  }));
  return view;
};

/* --- Weekly review --------------------------------------------------------------------- */

VIEWS.week = async () => {
  const w = await api("/api/week");
  const view = h("div", { class: "view" });
  const range = `${fmt.day.format(parse(w.start))} – ${fmt.day.format(parse(w.end))}`;
  view.append(pageHead("Weekly review", { eyebrow: range, lede: "What got done, what slipped, and where to put your energy next." }));
  const doneCount = w.tasks_done.length + w.promises_kept.length + w.milestones_done.length;
  view.append(h("div", { class: "stats" },
    stat("#/todos", doneCount, "Things finished", doneCount ? "accent" : null),
    stat("#/todos", w.slipped.length, "Slipped", w.slipped.length ? "red" : null),
    stat("#/approvals", w.sent.length, "Sent with approval"),
    stat("#/week", w.checkins, "Goal check-ins")));
  view.append(card("Focus for next week", "spark", w.focus.length
    ? h("ol", { class: "ordered" }, w.focus.map((f) => h("li", {}, h("span", { text: f }))))
    : empty("spark", "A blank slate", "Nothing is pulling at you. Pick one goal to move forward."), { sub: "Appy's pick of the three that matter most" }));

  const list = (items, none) => items.length
    ? h("ul", { class: "list" }, items.map((t) => h("li", { class: "row" }, h("span", { class: "row-main", text: t }))))
    : h("p", { class: "muted small", text: none });
  view.append(h("div", { class: "grid-2" },
    card("Done", "check", list([...w.tasks_done, ...w.promises_kept, ...w.milestones_done, ...w.sent], "Nothing logged as done this week.")),
    card("Slipped", "alert", list(w.slipped, "Nothing slipped. Nice."))));
  view.append(h("div", { class: "grid-2" },
    card("Goals", "spark", w.goals.length
      ? h("div", { class: "bars" }, w.goals.map((g) => {
          const pct = g.milestones ? Math.round((100 * g.milestones_done) / g.milestones) : 0;
          return h("div", { class: "bar-row" },
            h("div", { class: "bar-label" }, h("span", { text: g.title }), h("span", { text: `${g.milestones_done}/${g.milestones}` })),
            h("div", { class: "bar green", role: "progressbar", "aria-valuemin": 0, "aria-valuemax": 100, "aria-valuenow": pct, "aria-label": g.title },
              h("span", { style: `width: ${pct}%` })),
            g.days_quiet >= 7 ? h("p", { class: "hint", text: `Quiet for ${g.days_quiet} days` }) : null);
        }))
      : h("p", { class: "muted small", text: "No goals yet. Tell Appy one in Chat." })),
    card("Waiting on others", "user", list(w.waiting_on, "Nobody owes you anything."))));
  view.append(h("div", { class: "grid-2" },
    card("Coming up", "calendar", w.next_week.length
      ? h("ul", { class: "list" }, w.next_week.slice(0, 8).map((e) => h("li", { class: "row" },
          h("div", { class: "row-time", style: "width: 92px", text: dayName(e.start) }),
          h("div", { class: "row-main" }, h("div", { class: "row-title", text: e.title }), h("div", { class: "row-meta", text: timeOf(e.start) })))))
      : h("p", { class: "muted small", text: "A quiet week ahead." }),
    { sub: w.busy_days.length ? `Heavy days: ${w.busy_days.join(", ")}` : null }),
    card("Due next week", "clock", list(w.due_next_week, "Nothing due."))));
  return view;
};

/* --- Money ----------------------------------------------------------------------------- */

let moneyMonth = null;

function money(value, currency) {
  try {
    return new Intl.NumberFormat(undefined, { style: "currency", currency }).format(Number(value));
  } catch {
    return `${value} ${currency}`;
  }
}

VIEWS.money = async () => {
  const data = await api("/api/expenses" + (moneyMonth ? `?month=${moneyMonth}` : ""));
  const month = data.summary.month;
  const today = new Date();
  const thisMonth = `${today.getFullYear()}-${String(today.getMonth() + 1).padStart(2, "0")}`;
  const shift = (n) => {
    const [y, m] = month.split("-").map(Number);
    const d = new Date(y, m - 1 + n, 1);
    moneyMonth = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}`;
    rerender();
  };
  const view = h("div", { class: "view" });
  const label = fmt.month.format(parse(month + "-01"));
  view.append(pageHead("Money", {
    eyebrow: label,
    lede: "Spending Appy found in your receipt emails.",
    actions: [
      h("button", { class: "btn secondary small", type: "button", onclick: () => shift(-1) }, "Previous month"),
      h("button", { class: "btn secondary small", type: "button", onclick: () => shift(1), disabled: month >= thisMonth }, "Next month"),
    ],
  }));
  const currencies = Object.entries(data.summary.currencies || {});
  if (!currencies.length) {
    view.append(h("div", { class: "card" }, empty("money", "No receipts this month",
      "Press Sync and Appy reads receipts from your mail. You can also tell Appy about a purchase in Chat.")));
    return view;
  }
  for (const [currency, c] of currencies) {
    const before = data.previous.currencies && data.previous.currencies[currency];
    const total = Number(c.total);
    const diff = before ? total - Number(before.total) : null;
    const categories = Object.entries(c.by_category).sort((a, b) => Number(b[1]) - Number(a[1]));
    const top = Math.max(...categories.map(([, v]) => Math.abs(Number(v))), 1);
    view.append(h("div", { class: "grid-2" },
      h("section", { class: "card stack", "aria-label": `${currency} total` },
        h("p", { class: "label", text: `Spent in ${label}` }),
        h("p", { class: "big-number", text: money(c.total, currency) }),
        diff !== null
          ? h("p", { class: "delta " + (diff > 0 ? "up" : "down"), text: `${diff > 0 ? "▲" : "▼"} ${money(Math.abs(diff), currency)} vs last month` })
          : h("p", { class: "muted small", text: "Nothing to compare with last month." }),
        h("div", { class: "bars" }, categories.map(([name, value]) => h("div", { class: "bar-row" },
          h("div", { class: "bar-label" }, h("span", { text: name.charAt(0).toUpperCase() + name.slice(1) }), h("span", { text: money(value, currency) })),
          h("div", { class: "bar", "aria-hidden": "true" }, h("span", { style: `width: ${Math.round((100 * Math.abs(Number(value))) / top)}%` })))))),
      card("Top merchants", "money", h("ul", { class: "list" }, c.top_merchants.map((m) => h("li", { class: "row" },
        h("span", { class: "row-main row-title", text: m.merchant }), h("span", { class: "amount", text: money(m.total, currency) })))))));
  }
  view.append(card("Every purchase", "todos", h("ul", { class: "list" }, data.items.map((item) => h("li", { class: "row" },
    h("div", { class: "row-main" }, h("div", { class: "row-title", text: item.merchant }),
      h("div", { class: "row-meta" }, h("span", { text: dayName(item.spent_on) }), chip(item.category))),
    h("span", { class: "amount" + (Number(item.amount) < 0 ? " refund" : ""), text: money(item.amount, item.currency) })))), { flush: true }));
  return view;
};

/* --- Trips ----------------------------------------------------------------------------- */

const BOOKING_ICON = { flight: "trips", hotel: "today", train: "trips", car: "trips", event: "calendar" };

VIEWS.trips = async () => {
  const data = await api("/api/trips");
  const view = h("div", { class: "view" });
  view.append(pageHead("Trips", { lede: "Built from your confirmation emails: flights, hotels, trains and tickets." }));
  if (!data.trips.length) {
    view.append(h("div", { class: "card" }, empty("trips", "No trips coming up",
      "When a booking confirmation lands in your mail, Appy turns it into a plan here.")));
    return view;
  }
  for (const trip of data.trips) {
    const flights = trip.bookings.filter((b) => b.kind === "flight");
    const origin = flights.length ? flights[0].origin : null;
    view.append(h("article", { class: "card stack", "aria-label": `Trip to ${trip.destination}` },
      h("div", { class: "card-head" },
        h("div", {},
          h("p", { class: "eyebrow", text: `${dayName(trip.start)} – ${dayName(trip.end)}` }),
          h("h2", { class: "trip-route" }, origin ? [h("span", { text: origin }), icon("trips")] : icon("trips"), h("span", { text: trip.destination }))),
        h("span", { class: "chip accent", text: plural(trip.bookings.length, "booking") })),
      trip.warnings.map((w) => h("div", { class: "notice amber", role: "note" }, icon("alert"), h("p", { text: w }))),
      h("ol", { class: "itinerary" }, trip.days.map((d) => h("li", {},
        h("h3", { text: fmt.long.format(parse(d.date)) }),
        d.items.map((item) => h("div", { class: "stop" }, h("span", { class: "row-time", text: timeOf(`${d.date}T${item.time}`) }), h("span", { text: item.what })))))),
      h("details", {},
        h("summary", { class: "small", text: "Bookings and confirmation codes" }),
        h("ul", { class: "list", style: "margin-top: 8px" }, trip.bookings.map((b) => h("li", { class: "row" },
          icon(BOOKING_ICON[b.kind] || "trips"),
          h("div", { class: "row-main" }, h("div", { class: "row-title", text: b.title }),
            h("div", { class: "row-meta" }, h("span", { text: when(b.start) }), b.provider ? h("span", { text: b.provider }) : null)),
          b.confirmation ? h("span", { class: "chip mono", text: b.confirmation }) : null))))));
  }
  return view;
};

/* --- Notes and documents --------------------------------------------------------------- */

let lastSearch = "";

VIEWS.docs = async () => {
  const view = h("div", { class: "view" });
  view.append(pageHead("Notes & docs", { lede: "Search what Appy has read: your notes, and any folder, Notion or Drive you connect." }));
  const input = h("input", { type: "search", id: "doc-q", value: lastSearch, placeholder: "When does the lease renew?", autocomplete: "off", maxlength: 300 });
  const button = h("button", { class: "btn primary", type: "submit" }, icon("search"), "Search");
  const results = h("div", { class: "stack", "aria-live": "polite" });
  const run = () => withBusy(button, async () => {
    lastSearch = input.value.trim();
    if (!lastSearch) return results.replaceChildren();
    const data = await api(`/api/search?q=${encodeURIComponent(lastSearch)}`);
    results.replaceChildren(data.passages.length
      ? h("ul", { class: "list card flush" }, data.passages.map((p) => h("li", { class: "row" }, icon("docs"),
          h("div", { class: "row-main" }, h("div", { class: "row-title", text: p.title }),
            h("p", { class: "small", style: "margin-top: 4px; color: var(--text-2)", text: p.text.slice(0, 500) }),
            h("div", { class: "row-meta" }, chip(p.source))))))
      : h("div", { class: "card" }, empty("search", "Nothing matched", "Try other words, or press Sync to read your documents again.")));
  });
  view.append(h("form", { class: "card form-row", role: "search", onsubmit: (e) => { e.preventDefault(); run(); } },
    h("label", { class: "visually-hidden", for: input.id, text: "Search notes and documents" }),
    h("div", { style: "display: flex; gap: 8px" }, input, button)));
  view.append(results);
  if (lastSearch) run();
  return view;
};

/* --- Settings -------------------------------------------------------------------------- */

const PREFS = [
  { key: "my_email", label: "Your email address", hint: "So Appy knows which mail is yours.", type: "email" },
  { key: "work_start_hour", label: "Workday starts (hour)", hint: "0 to 24", type: "number" },
  { key: "work_end_hour", label: "Workday ends (hour)", hint: "0 to 24", type: "number" },
  { key: "meeting_buffer_minutes", label: "Buffer between meetings (minutes)", hint: "Kept free around meetings", type: "number" },
  { key: "vip_senders", label: "People who always come first", hint: "Addresses or @domains, separated by commas", type: "text" },
];

VIEWS.settings = async () => {
  const data = await api("/api/settings");
  const view = h("div", { class: "view" });
  view.append(pageHead("Settings", {
    lede: data.own_key
      ? "This is a test copy of Appy with a made-up user, just for you. Nothing is connected and nothing is sent. The test server may wipe it when it restarts."
      : "Appy runs on this computer. Your data stays in one file here.",
  }));

  const theme = currentTheme();
  view.append(card("Appearance", "sun", h("div", { class: "radio-cards", role: "radiogroup", "aria-label": "Theme" },
    [["system", "System", "system"], ["light", "Light", "sun"], ["dark", "Dark", "moon"]].map(([id, title, ic]) => h("label", {},
      h("input", { type: "radio", name: "theme", value: id, checked: theme === id, onchange: () => setTheme(id) }), icon(ic), title)))));

  if (data.own_key) {
    const saved = groqKey();
    view.append(card("Chat", "chat", saved
      ? h("div", { class: "stack" },
          h("p", { class: "muted small", text: `Your Groq key ending in ${saved.slice(-4)} is saved in this browser.` }),
          h("div", { class: "actions" }, h("button", {
            class: "btn ghost small", type: "button",
            onclick: () => { setGroqKey(""); toast("Key removed from this browser."); rerender(); },
          }, "Remove key")))
      : keyForm(rerender),
    { sub: "Chat runs on Groq's free plan, with your own key." }));
    view.append(card("Start over", "refresh", h("div", { class: "stack" },
      h("p", { class: "muted small", text: "Throw away your changes and get a fresh copy of the made-up user." }),
      h("div", { class: "actions" }, h("button", {
        class: "btn ghost small", type: "button",
        onclick: async (event) => {
          const button = event.currentTarget;
          const ok = await confirmAction({ title: "Start over?", body: ["Your tasks, approvals, memories and chats in this copy are deleted."], ok: "Start over", danger: true });
          if (ok) await withBusy(button, async () => {
            await api("/api/reset", {});
            chatState.log = [];
            chatState.session = newSession();
            saveChat();
            toast("Fresh copy ready.");
            refreshBadges();
            rerender();
          });
        },
      }, "Start over")))));
  }

  if (!data.own_key) view.append(card("Connections", "refresh", h("ul", { class: "list" }, [
    ...data.connections.map((c) => h("li", { class: "row" },
      h("span", { class: "dot" + (c.status === "on" ? " on" : ""), style: "margin-top: 8px", "aria-hidden": "true" }),
      h("div", { class: "row-main" }, h("div", { class: "row-title", text: c.name }), h("div", { class: "row-meta", text: c.detail })),
      chip(c.status === "on" ? "On" : "Off", c.status === "on" ? "green" : null))),
    h("li", { class: "row" },
      h("span", { class: "dot" + (data.chat_ready ? " on" : ""), style: "margin-top: 8px", "aria-hidden": "true" }),
      h("div", { class: "row-main" }, h("div", { class: "row-title", text: "Chat with Claude" }),
        h("div", { class: "row-meta", text: data.chat_ready ? "Ready" : "Set ANTHROPIC_API_KEY, or use `--provider groq` or `--provider ollama`" })),
      chip(data.chat_ready ? "On" : "Off", data.chat_ready ? "green" : null)),
  ]), { sub: "Turned on with environment variables; see docs/CONNECTORS.md" }));

  const fields = PREFS.map((p) => {
    const input = h("input", { type: p.type, id: "pref-" + p.key, value: data.prefs[p.key] || "", autocomplete: "off" });
    if (p.type === "number") input.min = 0;
    return { ...p, input };
  });
  const save = h("button", { class: "btn primary", type: "submit" }, "Save preferences");
  view.append(card("Preferences", "settings", h("form", {
    class: "stack",
    onsubmit: (event) => {
      event.preventDefault();
      withBusy(save, async () => {
        let changed = 0;
        for (const f of fields) {
          if ((data.prefs[f.key] || "") === f.input.value.trim()) continue;
          await api("/api/settings", { key: f.key, value: f.input.value });
          changed += 1;
        }
        toast(changed ? "Preferences saved." : "Nothing changed.");
        if (changed) rerender();
      });
    },
  }, fields.map((f) => h("div", { class: "field" }, h("label", { for: f.input.id, text: f.label }), f.input, h("p", { class: "hint", text: f.hint }))),
  h("div", { class: "actions" }, save))));

  const s = data.style;
  view.append(h("div", { class: "grid-2" },
    card("How you write", "edit", s.examples >= 2
      ? h("dl", { class: "kv" },
          s.greeting ? [h("dt", { text: "Opens with" }), h("dd", { text: s.greeting })] : null,
          s.signoff ? [h("dt", { text: "Signs off" }), h("dd", { text: s.signoff })] : null,
          s.median_words ? [h("dt", { text: "Usual length" }), h("dd", { text: `about ${s.median_words} words` })] : null,
          s.notes.length ? [h("dt", { text: "Notes" }), h("dd", {}, h("ul", { style: "margin: 0; padding-left: 18px" }, s.notes.map((n) => h("li", { text: n }))))] : null)
      : h("p", { class: "muted small", text: `Appy learns your style when you edit its drafts in Approvals. ${plural(s.examples, "edit")} so far; it needs two.` })),
    card("What Appy knows", "docs", h("dl", { class: "kv" },
      h("dt", { text: "Memories" }), h("dd", { text: String(data.memories) }),
      ...Object.entries(data.documents).map(([source, n]) => [h("dt", { text: source }), h("dd", { text: plural(n, "document") })])))));

  const memories = await api("/api/memories");
  view.append(card("Memories", "spark", memories.memories.length
    ? h("ul", { class: "list" }, memories.memories.map((m) => h("li", { class: "row" },
        h("div", { class: "row-main" }, h("div", { class: "row-title", style: "font-weight: 500", text: m.text }),
          h("div", { class: "row-meta" }, chip(m.kind), h("span", { text: ago(m.created_at) }))),
        h("button", {
          class: "btn ghost small", type: "button", "aria-label": `Forget: ${m.text}`,
          onclick: async (event) => {
            const button = event.currentTarget;
            const ok = await confirmAction({ title: "Forget this?", body: [m.text, "Appy won't use it again."], ok: "Forget", danger: true });
            if (ok) await withBusy(button, async () => { await api(`/api/memories/${m.id}/forget`, {}); toast("Forgotten."); rerender(); });
          },
        }, "Forget"))))
    : empty("spark", "No memories yet", "Appy remembers what you tell it in Chat: people, preferences, plans."),
  { flush: true, sub: "Everything Appy remembers about you. Forget anything, any time." }));
  return view;
};

/* --- More (phones) --------------------------------------------------------------------- */

VIEWS.more = async () => {
  const view = h("div", { class: "view" });
  view.append(pageHead("More"));
  const notes = {
    todos: "Tasks, reminders, promises", calendar: "Your week and free time", week: "Done, slipped, next",
    money: "Spending from receipts", trips: "Plans from bookings", docs: "Search your notes", settings: "Connections and theme",
  };
  view.append(h("div", { class: "more-grid" }, ROUTES.filter((r) => notes[r.id]).map((r) => h("a", { class: "tile", href: "#/" + r.id },
    icon(r.icon), h("div", {}, r.title, h("br"), h("span", { text: notes[r.id] }))))));
  return view;
};

/* --- theme, sync and start ------------------------------------------------------------- */

function currentTheme() {
  return document.documentElement.dataset.theme || "system";
}

function setTheme(theme) {
  if (theme === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = theme;
  try {
    if (theme === "system") localStorage.removeItem("appy-theme");
    else localStorage.setItem("appy-theme", theme);
  } catch {
    /* storage can be off */
  }
  paintThemeButtons();
}

function paintThemeButtons() {
  const theme = currentTheme();
  const next = { system: "light", light: "dark", dark: "system" }[theme];
  for (const button of document.querySelectorAll('[data-action="theme"]')) {
    button.querySelector("use").setAttribute("href", "#i-" + (theme === "system" ? "system" : theme === "light" ? "sun" : "moon"));
    button.setAttribute("aria-label", `Theme: ${theme}. Switch to ${next}`);
    button.title = `Theme: ${theme}`;
  }
}

async function sync(button) {
  if (button.classList.contains("spinning")) return;
  button.classList.add("spinning");
  button.disabled = true;
  try {
    const result = await api("/api/refresh", {});
    const found = [];
    const d = result.done;
    if (d.mail) found.push(plural(d.mail, "new email"));
    if (d.commitments) found.push(plural(d.commitments, "promise"));
    if (d.receipts) found.push(plural(d.receipts, "receipt"));
    if (d.trips) found.push(plural(d.trips, "booking"));
    if (d.chat) found.push(plural(d.chat, "Slack message"));
    toast(found.length ? `Synced: ${found.join(", ")}.` : "Up to date.");
    for (const problem of result.problems) toast(problem, "error");
    await rerender();
  } catch (error) {
    toast(error.message, "error");
  } finally {
    button.classList.remove("spinning");
    button.disabled = false;
  }
}

document.addEventListener("click", (event) => {
  const button = event.target.closest("[data-action]");
  if (!button) return;
  if (button.dataset.action === "theme") {
    setTheme({ system: "light", light: "dark", dark: "system" }[currentTheme()]);
    if (currentRoute().route.id === "settings") rerender();
  }
  if (button.dataset.action === "refresh") sync(button);
});

window.addEventListener("hashchange", () => render());
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") refreshBadges();
});

buildNav();
paintThemeButtons();
if (!location.hash) history.replaceState(null, "", "#/today");
render({ focus: false });
refreshBadges();
