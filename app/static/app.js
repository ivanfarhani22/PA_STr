const form = document.querySelector("#predictionForm");
const resultBox = document.querySelector("#result");
const actualBox = document.querySelector("#actualBox");
const raceType = document.querySelector("#raceType");
const elevationField = document.querySelector("#elevationField");
const raceElev = document.querySelector("#raceElev");
const totalDistance28 = document.querySelector("#totalDistance28");
const kmPerWeek = document.querySelector("#kmPerWeek");
const totalHours = document.querySelector("#totalHours");
const totalMinutes = document.querySelector("#totalMinutes");
const paceDisplay = document.querySelector("#paceDisplay");
const paceValue = document.querySelector("#paceValue");

function formatPace(paceMinutes) {
  if (!Number.isFinite(paceMinutes) || paceMinutes <= 0) return "";
  const roundedSeconds = Math.round(paceMinutes * 60);
  const minutes = Math.floor(roundedSeconds / 60);
  const seconds = roundedSeconds % 60;
  return `${minutes}:${String(seconds).padStart(2, "0")} menit/km`;
}

function updateTrainingCalculations() {
  const distance = Number(totalDistance28.value);
  const hours = Number(totalHours.value) || 0;
  const minutes = Number(totalMinutes.value) || 0;
  const totalMinutesRun = (hours * 60) + minutes;

  kmPerWeek.value = distance > 0 ? (distance / 4).toFixed(1) : "";

  if (distance > 0 && totalMinutesRun > 0) {
    const pace = totalMinutesRun / distance;
    paceValue.value = pace.toFixed(4);
    paceDisplay.value = formatPace(pace);
  } else {
    paceValue.value = "";
    paceDisplay.value = "";
  }
}

[totalDistance28, totalHours, totalMinutes].forEach((input) => {
  input.addEventListener("input", updateTrainingCalculations);
});

function updateRaceFields() {
  const isTrail = raceType.value === "trail";
  elevationField.style.display = isTrail ? "grid" : "none";
  raceElev.required = isTrail;
  if (!isTrail) raceElev.value = "0";
}

raceType.addEventListener("change", updateRaceFields);
updateRaceFields();

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  updateTrainingCalculations();
  if (!paceValue.value || !kmPerWeek.value) {
    resultBox.innerHTML = '<span class="warning">Lengkapi jarak dan waktu latihan 28 hari agar pace dan km/minggu dapat dihitung.</span>';
    return;
  }
  const data = Object.fromEntries(new FormData(form).entries());
  if (!data.race_type) data.race_type = "road";
  for (const key in data) {
    if (key !== "race_type") data[key] = Number(data[key]);
  }
  if (data.race_type === "road") delete data.race_elev_m;

  resultBox.textContent = "Menghitung...";
  actualBox.textContent = "";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    if (!response.ok) throw new Error(await response.text());
    const result = await response.json();

    resultBox.innerHTML = `
      <strong>Waktu finis perkiraan:</strong> ${result.estimated_finish_time}<br>
      <strong>Estimasi kesiapan:</strong> ${result.readiness_pct}% (${result.readiness_category})<br>
      <small>Hasil kesiapan bersifat estimasi model awal dan belum tervalidasi lapangan.</small><br>
      <strong>Cut-Off:</strong> ${result.cot_minutes} menit
      ${result.warning_message ? `<p class="warning">${result.warning_message}</p>` : ""}
    `;
    actualBox.innerHTML = `
      <label>Waktu finis aktual (menit)
        <input id="actualFinish" type="number" min="1" step="0.1">
      </label>
      <button id="saveActual" type="button">Simpan Hasil Aktual</button>
    `;
    document.querySelector("#saveActual").addEventListener("click", async () => {
      const actualFinish = Number(document.querySelector("#actualFinish").value);
      if (!actualFinish) return;
      await fetch(`/api/predictions/${result.id}/actual`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ actual_finish_minutes: actualFinish }),
      });
      actualBox.insertAdjacentHTML("beforeend", "<p>Hasil aktual tersimpan.</p>");
    });
  } catch (error) {
    resultBox.innerHTML = `<span class="warning">${error.message}</span>`;
  }
});
