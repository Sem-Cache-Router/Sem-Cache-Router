// Chat: a conversation with the gateway. Each answer says where it came from and carries a
// receipt of the tokens it cost, and the tokens the cache kept out of the provider's bill.
import {
  $, LABELS, addToLog, chooseModel, chosenModel, el, footer, loadModels, mountHeader, number, ms, textOnly,
  readLog, receipt, send, toast, upload,
} from "/static/js/common.js";

mountHeader("try");

const MAX_FILES = 5;
const files = [];            // {state: "busy" | "ok" | "failed", name, data, message}
const history = [];          // {role, content}, for "remember this chat"
let busy = false;
let burned = 0, saved = 0;

// --- the model picker --------------------------------------------------------

loadModels().then((ids) => {
  $("model").replaceChildren(...ids.map((id) => {
    const option = el("option", "", textOnly.has(id) ? `${id} (text only)` : id);
    option.value = id;
    return option;
  }));
  $("model").value = chosenModel();
});
$("model").addEventListener("change", (event) => { chooseModel(event.target.value); renderFiles(); });

// --- attachments -------------------------------------------------------------

function describe(file) {
  if (file.kind === "pdf") {
    const pages = `${file.pages} ${file.pages === 1 ? "page" : "pages"}`;
    return `PDF, ${pages}, ${number(file.tokens)} tokens${file.estimated ? " (estimated)" : ""}. ${file.note || ""}`;
  }
  return `Image ${file.width} by ${file.height}, about ${number(file.tokens)} tokens (an estimate).`;
}

function renderFiles() {
  $("files").replaceChildren(...files.map((entry, index) => {
    const card = el("div", `file${entry.state === "failed" ? " failed" : ""}`);
    const row = el("div", "file-row");
    row.append(el("span", "name", entry.name));
    row.append(el("span", "meta", entry.state === "busy" ? "Reading..." : entry.state === "failed"
      ? entry.message : describe(entry.data)));
    if (entry.state === "ok" && entry.data.preview) {
      const peek = el("button", "small", entry.open ? "Hide text" : "Show text");
      peek.type = "button";
      peek.addEventListener("click", () => { entry.open = !entry.open; renderFiles(); });
      row.append(peek);
    }
    const remove = el("button", "small", "Remove");
    remove.type = "button";
    remove.addEventListener("click", () => { files.splice(index, 1); renderFiles(); });
    row.append(remove);
    card.append(row);
    if (entry.open) {
      const more = entry.data.pages > 1 ? ` (first of ${entry.data.pages} pages)` : "";
      card.append(el("pre", "excerpt", `${entry.data.preview}...${more}`));
    }
    return card;
  }));
  const showsPictures = files.some((f) => f.state === "ok"
    && (f.data.kind === "image" || /scanned/i.test(f.data.note || "")));
  if (showsPictures && textOnly.has(chosenModel())) {
    $("files").append(el("div", "caption",
      `${chosenModel()} cannot look at pictures. Pick a model without "(text only)", or remove the picture.`));
  }
}

async function addFiles(list) {
  for (const file of list) {
    if (files.filter((f) => f.state !== "failed").length >= MAX_FILES) {
      files.push({ state: "failed", name: file.name, message: `At most ${MAX_FILES} files per message.` });
      renderFiles();
      continue;
    }
    const entry = { state: "busy", name: file.name };
    files.push(entry);
    renderFiles();
    const outcome = await upload(file);
    if (outcome.ok) Object.assign(entry, { state: "ok", data: outcome.file });
    else Object.assign(entry, { state: "failed", message: outcome.message });
    renderFiles();
  }
}

$("attach").addEventListener("click", () => $("picker").click());
$("picker").addEventListener("change", (event) => { addFiles([...event.target.files]); event.target.value = ""; });
const box = $("box");
for (const name of ["dragenter", "dragover"]) {
  box.addEventListener(name, (event) => { event.preventDefault(); box.classList.add("drop-over"); });
}
for (const name of ["dragleave", "drop"]) {
  box.addEventListener(name, (event) => { event.preventDefault(); box.classList.remove("drop-over"); });
}
box.addEventListener("drop", (event) => addFiles([...event.dataTransfer.files]));

// --- the thread --------------------------------------------------------------

const WHERE = {
  exact_hit: () => "Redis had this exact message. The model was not called.",
  semantic_hit: (r) => `Close enough to an earlier message (similarity ${r.similarity.toFixed(3)}), so its stored answer was served. The model was not called.`,
  miss: () => "Nothing stored matched, so the model answered and the answer is now stored.",
  bypass: () => "You skipped the cache, so the model answered and nothing was stored.",
};

function showEmpty() {
  const empty = el("div", "empty-thread");
  empty.append(el("b", "", "Ask anything."),
               el("span", "", "Then ask it again, and again in different words, and watch what the cache does."));
  $("thread").replaceChildren(empty);
}

function userBubble(text, fileNames) {
  const msg = el("div", "msg user");
  msg.append(el("div", "who", "You"), el("div", "bubble", text));
  if (fileNames.length) msg.append(el("div", "meta", `Attached: ${fileNames.join(", ")}`));
  return msg;
}

function waiting() {
  const msg = el("div", "msg bot");
  const dots = el("div", "typing");
  dots.append(el("i"), el("i"), el("i"));
  const bubble = el("div", "bubble");
  bubble.append(dots);
  msg.append(el("div", "who", chosenModel()), bubble);
  return msg;
}

function rewordButton(question) {
  const button = el("button", "small", "Reword it");
  button.type = "button";
  button.title = "Ask the model to rephrase this question, then send it yourself";
  button.addEventListener("click", async () => {
    button.disabled = true;
    const ask = "Rewrite this question in different words, keeping exactly the same meaning. " +
                `Reply with only the rewritten question.\n\n${question}`;
    const result = await send(ask, { bypass: true });
    button.disabled = false;
    const text = result.answer.split("\n").find((line) => line.trim()) || "";
    if (!text || result.status === "error" || /^Stub answer/.test(text)) {
      toast("Rewording needs a real model, and this gateway is answering with the stub.");
      return;
    }
    $("prompt").value = text.replace(/^["'\s]+|["'\s]+$/g, "");
    $("prompt").focus();
    fit();
    toast("Reworded. Press Send to see whether the cache notices.");
  });
  return button;
}

function botMessage(result, question) {
  const msg = el("div", `msg bot ${result.status}`);
  msg.append(el("div", "who", result.model));
  msg.append(el("div", "bubble", result.answer));
  const meta = el("div", "meta");
  meta.append(el("span", `tag ${result.status}`, LABELS[result.status] || result.status),
              el("span", "", ms(result.ms)));
  if (result.similarity) meta.append(el("span", "", `similarity ${result.similarity.toFixed(3)}`));
  msg.append(meta);
  const where = WHERE[result.status];
  if (where) msg.append(el("div", "caption", where(result)));
  if (result.check === "confirmed") {
    msg.append(el("div", "caption",
      "A similar question was stored, and a check confirmed it has the same answer, so the stored answer was served."));
  } else if (result.check === "rejected") {
    msg.append(el("div", "caption",
      "A similar question was stored, but a check said the answers differ, so the model answered afresh."));
  }
  if (result.answeredBy && result.answeredBy !== result.model && result.status !== "bypass") {
    msg.append(el("div", "caption",
      `Answered earlier by ${result.answeredBy}, so asking ${result.model} cost nothing.`));
  }
  if (result.status === "error" || result.status === "throttled") msg.append(retryRow(question, result));
  if (result.tokens) {
    const row = el("div", "receipt-row");
    row.append(receipt(result.tokens, result.status));
    const actions = el("div", "row");
    actions.style.flexDirection = "column";
    actions.style.alignItems = "flex-start";
    actions.append(rewordButton(question));
    const copy = el("button", "small", "Copy answer");
    copy.type = "button";
    copy.addEventListener("click", () => {
      navigator.clipboard.writeText(result.answer).then(() => toast("Copied"), () => toast("Copy was blocked"));
    });
    actions.append(copy);
    row.append(actions);
    msg.append(row);
  }
  return msg;
}

function retryRow(question, result) {
  const row = el("div", "row");
  const retry = el("button", "small", "Retry");
  retry.type = "button";
  retry.addEventListener("click", () => {
    $("prompt").value = question;
    fit();
    $("ask-form").requestSubmit();
  });
  row.append(retry, el("span", "caption", result.status === "throttled"
    ? "The token budget refills over time."
    : "Nothing was stored, so a retry asks the model again. A small model can be slow right after you switch to it."));
  return row;
}

function renderTotals() {
  $("chat-totals").textContent = burned || saved
    ? `Burned ${number(burned)}, saved ${number(saved)} tokens this chat.` : "";
}

// --- sending -----------------------------------------------------------------

function fit() {
  const area = $("prompt");
  area.style.height = "auto";
  area.style.height = `${Math.min(area.scrollHeight, 220)}px`;
}

async function submit(event) {
  if (event) event.preventDefault();
  const question = $("prompt").value.trim();
  if (!question || busy || files.some((f) => f.state === "busy")) return;
  busy = true;
  $("send").disabled = true;
  $("model").disabled = true;
  const attached = files.filter((f) => f.state === "ok");
  const thread = $("thread");
  if (!history.length && !thread.querySelector(".msg")) thread.replaceChildren();
  thread.append(userBubble(question, attached.map((f) => f.name)));
  const pending = waiting();
  thread.append(pending);
  $("prompt").value = "";
  fit();
  pending.scrollIntoView({ block: "center", behavior: "smooth" });
  const slow = setTimeout(() => {
    pending.append(el("div", "caption",
      "Still working. The first answer after switching models is slower while the model loads."));
  }, 8000);

  const result = await send(question, {
    bypass: $("skip").checked,
    attachments: attached.map((f) => f.data.id),
    history: $("remember").checked ? history.slice(-6) : [],
  });
  clearTimeout(slow);
  addToLog(result);
  pending.replaceWith(botMessage(result, question));
  if (result.status !== "error" && result.status !== "throttled") {
    history.push({ role: "user", content: question }, { role: "assistant", content: result.answer });
  }
  if (result.tokens) { burned += result.tokens.billed; saved += result.tokens.saved; }
  renderTotals();
  files.length = 0;
  renderFiles();
  busy = false;
  $("send").disabled = false;
  $("model").disabled = false;
  $("prompt").focus();
  thread.lastElementChild.scrollIntoView({ block: "end", behavior: "smooth" });
}

$("ask-form").addEventListener("submit", submit);
$("prompt").addEventListener("input", fit);
$("prompt").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); $("ask-form").requestSubmit(); }
});
$("new-chat").addEventListener("click", () => {
  history.length = 0; burned = 0; saved = 0; files.length = 0;
  renderFiles(); renderTotals(); showEmpty();
});

showEmpty();
footer("Enter sends, Shift+Enter adds a line. Answers come from the model you pick; the cache sits in front of it.");
