const form = document.getElementById("form");
const problem = document.getElementById("problem");
const photo = document.getElementById("photo");
const result = document.getElementById("result");

const URGENCY = {
  low: "Low urgency: get it checked when convenient",
  medium: "Medium urgency: get it checked soon",
  high: "High urgency: act on this now",
};
const LONGEST_SIDE = 1024; // the model looks at a tiny copy, so a bigger upload only wastes data

function add(tag, text, className) {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  result.append(element);
  return element;
}

function addOptions(options) {
  const list = add("ul", "", "options");
  for (const option of options) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = option.label;
    button.addEventListener("click", () => ask({ issue: option.issue }));
    const item = document.createElement("li");
    item.append(button);
    list.append(item);
  }
}

function show(reply) {
  result.replaceChildren();
  result.className = reply.type || "error";
  if (reply.type === "answer" || reply.type === "emergency") {
    add("p", reply.type === "emergency" ? "Stop: this could be dangerous" : URGENCY[reply.urgency], `urgency ${reply.urgency}`);
    add("h2", reply.title);
    add("h3", reply.type === "emergency" ? "Why it matters" : "Likely cause");
    add("p", reply.diagnosis);
    add("h3", "What to do");
    add("p", reply.actions);
    if (reply.options.length) {
      add("h3", "Not it? It could also be");
      addOptions(reply.options);
    }
  } else if (reply.type === "choose") {
    add("h2", "Which of these is it?");
    addOptions(reply.options);
    add("p", "None of them? Describe the problem in other words.", "hint");
  } else if (reply.type === "unknown") {
    add("h2", "I don't recognise that problem");
    add("p", "Try naming the part and what it does, such as “wipers not working” or “white smoke from exhaust”. If the car doesn't feel safe, don't drive it.");
  } else {
    add("p", reply.error);
  }
  result.hidden = false;
  result.focus({ preventScroll: true });
  result.scrollIntoView({ block: "nearest" });
}

let latest = 0;

async function send(url, makeOptions) {
  const request = ++latest; // a slow earlier reply must not replace a newer one
  form.classList.add("busy");
  let reply;
  try {
    const response = await fetch(url, { method: "POST", ...(await makeOptions()) });
    reply = await response.json();
  } catch {
    reply = { type: "error", error: "Couldn't reach the server. Check your connection and try again." };
  }
  if (request !== latest) return;
  form.classList.remove("busy");
  show(reply);
}

function ask(body) {
  send("/api/diagnose", () => ({ headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }));
}

async function shrink(file) {
  let image;
  try {
    image = await createImageBitmap(file);
  } catch {
    return file; // not a picture: the server explains what it accepts
  }
  const scale = LONGEST_SIDE / Math.max(image.width, image.height);
  if (scale >= 1) return file;
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(image.width * scale));
  canvas.height = Math.max(1, Math.round(image.height * scale));
  canvas.getContext("2d").drawImage(image, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob((blob) => resolve(blob || file), "image/jpeg", 0.92));
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (problem.value.trim()) ask({ problem: problem.value });
});

problem.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

photo.addEventListener("change", () => {
  const file = photo.files[0];
  photo.value = ""; // so the same photo can be chosen again
  if (file) send("/api/photo", async () => ({ body: await shrink(file) }));
});

fetch("/health").then((response) => response.json()).then((health) => {
  document.getElementById("photo-button").hidden = !health.photos;
  document.getElementById("photo-hint").hidden = !health.photos;
}).catch(() => {});
