const featureGrid = document.getElementById("featureGrid");
for (let i = 1; i <= 28; i++) { const label = document.createElement("label"); label.textContent = "V" + i; const input = document.createElement("input"); input.type = "number"; input.step = "any"; input.id = "V" + i; input.value = "0"; label.appendChild(input); featureGrid.appendChild(label); }
const result = document.getElementById("result");
document.getElementById("predictForm").addEventListener("submit", async e => {
    e.preventDefault(); const data = { Time: Number(document.getElementById("Time").value || 0), Amount: Number(document.getElementById("Amount").value || 0) };
    for (let i = 1; i <= 28; i++)data["V" + i] = Number(document.getElementById("V" + i).value || 0);
    result.className = "result"; result.textContent = "Analyzing transaction…";
    try { const r = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) }); const j = await r.json(); if (!r.ok) throw Error(j.error); const fraud = j.prediction === "FRAUDULENT"; result.className = "result " + (fraud ? "fraud" : "genuine"); result.innerHTML = `<b>${j.prediction}</b><br>Model score: ${j.probability}%<br><small>Model: ${j.mode}. This is an academic demonstration, not a banking decision.</small>`; loadHistory(); }
    catch (err) { result.className = "result fraud"; result.textContent = err.message; }
});
document.getElementById("trainForm").addEventListener("submit", async e => {
    e.preventDefault(); const out = document.getElementById("trainResult"); out.textContent = "Training model…"; const fd = new FormData(e.target);
    try { const r = await fetch("/api/train", { method: "POST", body: fd }); const j = await r.json(); if (!r.ok) throw Error(j.error); const m = j.metrics; out.innerHTML = `<b>${j.message}</b><br>Rows: ${j.rows_used} (genuine: ${j.genuine_rows}, fraud: ${j.fraud_rows})<br>Accuracy: ${m.accuracy}% · Precision: ${m.precision}% · Recall: ${m.recall}% · F1: ${m.f1}%<br>Confusion matrix [ [TN, FP], [FN, TP] ]: ${JSON.stringify(m.confusion_matrix)}<br><b>Model now uses your uploaded CSV.</b>`; }
    catch (err) { out.textContent = err.message; }
});
async function loadHistory() { try { const r = await fetch("/api/history"); const rows = await r.json(); const body = document.getElementById("history"); body.innerHTML = rows.length ? rows.map(x => `<tr><td>${x.time.slice(11, 19)}</td><td>₹${Number(x.amount).toFixed(2)}</td><td><span class="badge ${x.prediction === "FRAUDULENT" ? "f" : "g"}">${x.prediction}</span></td></tr>`).join("") : '<tr><td colspan="3">No predictions yet.</td></tr>'; } catch (e) { } }
loadHistory();
