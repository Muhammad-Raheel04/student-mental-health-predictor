const API_URL = "http://127.0.0.1:2200/predict";
const NUMBERS = ["age", "avg_daily_usage_hours", "daily_unlocks", "study_hours", "physical_activity_hours", "sleep_hours_per_night"];
const RANGE = { min: 3.6, max: 9.4 }; // lowest and highest outputs of the current model

const $ = (id) => document.getElementById(id);
const form = $("form");
const steps = [...document.querySelectorAll(".step")];
const smooth = !matchMedia("(prefers-reduced-motion: reduce)").matches;
let current = 0;

document.querySelectorAll("select[data-options]").forEach((select) => {
  select.add(new Option("Choose one", ""));
  select.dataset.options.split(",").forEach((value) => select.add(new Option(value)));
});

function showError(message) {
  $("formError").textContent = message;
  $("formError").hidden = !message;
}

function showStep(index, focus = true) {
  current = index;
  steps.forEach((step, i) => (step.hidden = i !== index));
  $("progress").value = index + 1;
  $("stepText").textContent = `Step ${index + 1} of ${steps.length}`;
  $("prev").hidden = index === 0;
  $("next").textContent = index === steps.length - 1 ? "See my result" : "Next";
  showError("");
  if (focus) steps[index].querySelector("legend").focus();
}

function validate(step) {
  for (const field of step.querySelectorAll("input, select")) {
    field.removeAttribute("aria-invalid");
    if (field.checkValidity()) continue;
    const name = field.type === "radio"
      ? field.closest("[role=radiogroup]").getAttribute("aria-label")
      : field.closest("label").firstChild.textContent.trim();
    const v = field.validity;
    let message = `${name}: please fill this in.`;
    if (v.rangeUnderflow || v.rangeOverflow) {
      message = field.max ? `${name}: enter a value from ${field.min} to ${field.max}.` : `${name}: enter ${field.min} or more.`;
    } else if (v.stepMismatch) message = `${name}: enter a whole number.`;
    field.setAttribute("aria-invalid", "true");
    showError(message);
    field.focus();
    return false;
  }
  showError("");
  return true;
}

async function predict(data) {
  let response;
  try {
    response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
      signal: AbortSignal.timeout(15000),
    });
  } catch {
    throw new Error("We couldn't get a reply from the server. Check that the backend is running and look at its terminal for errors, then try again.");
  }
  if (response.status === 422) {
    const body = await response.json().catch(() => null);
    const fields = Array.isArray(body?.detail) ? body.detail.map((d) => String(d.loc?.at(-1)).replaceAll("_", " ")) : [];
    throw new Error(`Please check these answers: ${fields.join(", ") || "one or more fields"}.`);
  }
  if (!response.ok) throw new Error(`The server had a problem (error ${response.status}). Please try again.`);
  const body = await response.json().catch(() => null);
  const score = body?.predicted_mental_health_score;
  if (!Number.isFinite(score)) throw new Error("The server replied, but without a score. Please check the backend.");
  return score;
}

function showResult(score) {
  $("assessment").hidden = true;
  $("result").hidden = false;
  const fill = Math.min(1, Math.max(0, (score - RANGE.min) / (RANGE.max - RANGE.min))) * 100;
  const start = performance.now();
  (function tick(now) {
    const t = smooth ? Math.min(1, Math.max(0, (now - start) / 1000)) : 1;
    $("score").textContent = (score * t).toFixed(2);
    $("gauge").style.setProperty("--fill", `${fill * t}%`);
    if (t < 1) requestAnimationFrame(tick);
  })(start);
  $("result").querySelector("h2").focus();
  $("result").scrollIntoView();
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!validate(steps[current])) return;
  if (current < steps.length - 1) return showStep(current + 1);

  const data = Object.fromEntries(new FormData(form));
  NUMBERS.forEach((key) => (data[key] = Number(data[key])));

  const button = $("next");
  button.disabled = $("prev").disabled = true;
  button.classList.add("loading");
  button.textContent = "Calculating";
  try {
    showResult(await predict(data));
  } catch (error) {
    showError(error.message);
  } finally {
    button.disabled = $("prev").disabled = false;
    button.classList.remove("loading");
    button.textContent = "See my result";
  }
});

$("prev").addEventListener("click", () => showStep(current - 1));
$("start").addEventListener("click", () => {
  if (!$("result").hidden) $("again").click();
  $("assessment").scrollIntoView();
  steps[current].querySelector("legend").focus({ preventScroll: true });
});
$("again").addEventListener("click", () => {
  form.reset();
  $("result").hidden = true;
  $("assessment").hidden = false;
  showStep(0);
  $("assessment").scrollIntoView();
});

showStep(0, false);
