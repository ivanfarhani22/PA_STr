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

  const validDistance = Number.isFinite(distance) && distance > 0;
  kmPerWeek.value = validDistance ? (distance / 4).toFixed(1) : "";

  if (validDistance && totalMinutesRun > 0) {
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
  if (
    !Number.isFinite(Number(kmPerWeek.value))
    || Number(kmPerWeek.value) <= 0
    || !Number.isFinite(Number(paceValue.value))
    || Number(paceValue.value) <= 0
  ) {
    resultBox.innerHTML = '<span class="warning">Isi total jarak dan total waktu berlari 28 hari. Rata-rata km/minggu dan pace akan terhitung otomatis.</span>';
    return;
  }

  const data = Object.fromEntries(new FormData(form).entries());
  if (!["road", "trail"].includes(data.race_type)) {
    resultBox.innerHTML = '<span class="warning">Pilih jenis lomba Road atau Trail.</span>';
    return;
  }

  const requiredPositiveFields = [
    "km_wk_4w",
    "pace_4w",
    "n_4w",
    "longest_4w",
    "race_distance_km",
    "cot_minutes",
  ];
  const invalidField = requiredPositiveFields.find((key) => (
    typeof data[key] !== "string"
    || data[key].trim() === ""
    || !Number.isFinite(Number(data[key]))
    || Number(data[key]) <= 0
  ));
  if (invalidField) {
    resultBox.innerHTML = '<span class="warning">Lengkapi semua angka wajib dengan nilai lebih dari 0 sebelum menghitung.</span>';
    return;
  }

  if (
    typeof data.elev_4w !== "string"
    || data.elev_4w.trim() === ""
    || !Number.isFinite(Number(data.elev_4w))
    || Number(data.elev_4w) < 0
  ) {
    resultBox.innerHTML = '<span class="warning">Masukkan total elevasi latihan 28 hari (boleh 0 jika memang tidak ada data elevasi).</span>';
    return;
  }

  if (data.race_type === "trail" && (
    typeof data.race_elev_m !== "string"
    || data.race_elev_m.trim() === ""
    || !Number.isFinite(Number(data.race_elev_m))
    || Number(data.race_elev_m) < 0
  )) {
    resultBox.innerHTML = '<span class="warning">Masukkan elevasi lomba Trail (boleh 0 jika belum diketahui).</span>';
    return;
  }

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
