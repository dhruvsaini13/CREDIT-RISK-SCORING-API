// Change this when you deploy the backend (e.g. https://your-app.onrender.com)
const API_BASE = "http://127.0.0.1:8000";

const form = document.getElementById("scoreForm");
const submitBtn = document.getElementById("submitBtn");
const resultBox = document.getElementById("result");
const errorBox = document.getElementById("error");
const statusEl = document.getElementById("apiStatus");

async function checkApi() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error();
    statusEl.textContent = "API online";
    statusEl.className = "status ok";
  } catch {
    statusEl.textContent = "API offline – start the backend";
    statusEl.className = "status down";
  }
}

function buildPayload() {
  const f = new FormData(form);
  const checked = (name) => form.elements[name].checked;
  return {
    gender: f.get("gender"),
    owns_car: checked("owns_car"),
    owns_realty: checked("owns_realty"),
    children: Number(f.get("children")),
    family_members: Number(f.get("family_members")),
    annual_income: Number(f.get("annual_income")),
    income_type: f.get("income_type"),
    education: f.get("education"),
    family_status: f.get("family_status"),
    housing_type: f.get("housing_type"),
    age: Number(f.get("age")),
    years_employed: Number(f.get("years_employed")),
    has_work_phone: checked("has_work_phone"),
    has_phone: checked("has_phone"),
    has_email: checked("has_email"),
    occupation: f.get("occupation") || null,
  };
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
  resultBox.classList.add("hidden");
}

function showResult(data) {
  errorBox.classList.add("hidden");
  const badge = document.getElementById("badge");
  const fill = document.getElementById("meterFill");
  const pct = (data.risk_score * 100).toFixed(1);

  badge.textContent = `${data.risk_band} risk`;
  badge.className = `badge ${data.risk_band}`;
  fill.className = `meter-fill ${data.risk_band}`;
  fill.style.width = `${Math.max(2, Math.min(100, data.risk_score * 100))}%`;
  document.getElementById("probability").textContent = `Risk score: ${pct} / 100 (relative score, not a true default probability)`;
  document.getElementById("message").textContent = data.message;
  resultBox.classList.remove("hidden");
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  submitBtn.disabled = true;
  submitBtn.textContent = "Calculating…";

  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildPayload()),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      const detail = Array.isArray(err.detail)
        ? err.detail.map((d) => `${d.loc.slice(-1)[0]}: ${d.msg}`).join("; ")
        : err.detail || res.statusText;
      throw new Error(detail);
    }
    showResult(await res.json());
  } catch (e) {
    showError(`Request failed: ${e.message}`);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Calculate risk";
  }
});

checkApi();
