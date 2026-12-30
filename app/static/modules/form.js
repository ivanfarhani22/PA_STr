// Tanggung jawab: input mingguan, agregasi fitur, contoh, dan unggah CSV.

import { escapeHtml } from "./utils.js";

const EXAMPLE_WEEKS = [
  [25, 170, 150, 3],
  [28, 185, 180, 3],
  [32, 210, 220, 4],
  [30, 195, 160, 3],
];

export function initializeForm(onSubmit, onError) {
  const form = document.querySelector("#predictionForm");
  const rows = document.querySelector("#weekRows");
  const result = document.querySelector("#predictionResult");
  const addButton = document.querySelector("#addWeek");
  const exampleButton = document.querySelector("#fillExample");
  const trainingError = document.querySelector("#trainingError");
  const cotFields = [
    document.querySelector("#cotHours"),
    document.querySelector("#cotMinutes"),
    document.querySelector("#cotSeconds"),
  ];
  const cotError = document.querySelector("#cotError");
  const formSteps = [...document.querySelectorAll("[data-form-step]")];
  const targetErrors = new Map([
    [form.elements.race_distance_km, document.querySelector("#raceDistanceError")],
    [form.elements.race_elev_m, document.querySelector("#raceElevationError")],
  ]);

  for (let week = 1; week <= 4; week += 1) addWeekRow(rows, week);
  document.querySelector("#nextToTarget").addEventListener("click", () => showStep(2));
  document.querySelector("#backToTraining").addEventListener("click", () => showStep(1));
  document.querySelector("#backToTarget").addEventListener("click", () => showStep(2));
  addButton.addEventListener("click", () => {
    if (rows.children.length < 12) addWeekRow(rows, rows.children.length + 1);
  });
  rows.addEventListener("input", () => {
    trainingError.hidden = true;
    rows.querySelectorAll("[aria-invalid=true]").forEach((input) => input.removeAttribute("aria-invalid"));
  });
  targetErrors.forEach((error, field) => {
    field.addEventListener("input", () => {
      if (field.checkValidity()) {
        error.hidden = true;
        field.removeAttribute("aria-invalid");
      }
    });
  });
  cotFields.forEach((field) => {
    field.addEventListener("input", () => {
      const allEmpty = cotFields.every((input) => !input.value.trim());
      const allValid = cotFields.every((input) => input.value.trim() && input.checkValidity());
      if (allEmpty || allValid) {
        cotError.hidden = true;
        cotFields.forEach((input) => input.removeAttribute("aria-invalid"));
      }
    });
  });
  form.addEventListener("invalid", (event) => {
    const error = targetErrors.get(event.target);
    if (!error) return;
    error.hidden = false;
    event.target.setAttribute("aria-invalid", "true");
  }, true);

  exampleButton.addEventListener("click", () => {
    const hasTrainingData = [...rows.querySelectorAll("input")].some((input) => input.value);
    const hasTargetData = Boolean(
      form.elements.race_distance_km.value
      || Number(form.elements.race_elev_m.value) > 0
      || cotFields.some((input) => input.value),
    );
    const hasNonDefaultChoice = form.elements.race_type.value !== "road";
    const alreadyFilled = hasTrainingData || hasTargetData || hasNonDefaultChoice;
    if (alreadyFilled && exampleButton.dataset.confirm !== "yes") {
      exampleButton.dataset.confirm = "yes";
      exampleButton.textContent = "Tekan lagi untuk mengganti isian";
      window.setTimeout(() => {
        exampleButton.dataset.confirm = "";
        exampleButton.textContent = "Isi data contoh";
      }, 4000);
      return;
    }
    exampleButton.dataset.confirm = "";
    exampleButton.textContent = "Isi data contoh";
    rows.replaceChildren();
    EXAMPLE_WEEKS.forEach(([distance, duration, elevation, sessions], index) => {
      addWeekRow(rows, index + 1, { distance, duration, elevation, sessions });
    });
    form.elements.race_type.value = "road";
    form.elements.race_distance_km.value = 21.1;
    form.elements.race_elev_m.value = 100;
    [3, 30, 0].forEach((value, index) => {
      cotFields[index].value = value;
    });
    trainingError.hidden = true;
    clearValidation(form);
  });

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    clearValidation(form);
    const invalidTrainingInput = [...rows.querySelectorAll("input")].find((input) => !input.checkValidity());
    if (invalidTrainingInput) {
      trainingError.textContent = "Periksa kembali angka latihan. Jarak, durasi, elevasi, dan sesi tidak boleh negatif.";
      trainingError.hidden = false;
      invalidTrainingInput.setAttribute("aria-invalid", "true");
      showStep(1);
      invalidTrainingInput.focus();
      return;
    }
    const cotHasValues = cotFields.some((input) => input.value.trim());
    if (cotHasValues) {
      const invalidCotField = cotFields.find((input) => !input.value.trim() || !input.checkValidity());
      if (invalidCotField) {
        cotError.textContent = cotFields.some((input) => input.value.trim())
          && cotFields.some((input) => !input.value.trim())
          ? "Isi ketiga bagian waktu, atau kosongkan semuanya."
          : "Jam tidak boleh negatif; menit dan detik harus bernilai 0 sampai 59.";
        cotError.hidden = false;
        invalidCotField.setAttribute("aria-invalid", "true");
        invalidCotField.focus();
        return;
      }
    }
    if (!form.reportValidity()) return;
    try {
      onSubmit(collectPayload(form, rows));
    } catch (error) {
      if (error.message === "Isi jarak dan durasi lari untuk sedikitnya satu minggu.") {
        trainingError.textContent = error.message;
        trainingError.hidden = false;
        showStep(1);
        const distanceInput = rows.querySelector('[data-field="distance"]');
        distanceInput.setAttribute("aria-invalid", "true");
        distanceInput.focus();
      } else {
        onError(error);
      }
    }
  });

  document.querySelector("#activityCsv").addEventListener("change", (event) => {
    const file = event.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        importActivityCsv(String(reader.result || ""), rows, result);
      } catch (error) {
        result.innerHTML = `<div class="panel warning-box" role="alert">${escapeHtml(error.message)}</div>`;
      }
    };
    reader.onerror = () => {
      result.innerHTML = '<div class="panel warning-box" role="alert">Berkas CSV gagal dibaca.</div>';
    };
    reader.readAsText(file);
  });

  return {
    fillFromDataset(features) {
      rows.replaceChildren();
      for (let week = 1; week <= 4; week += 1) {
        addWeekRow(rows, week, {
          distance: features.km_wk_4w,
          duration: features.km_wk_4w * features.pace_4w,
          elevation: features.elev_4w / 4,
          sessions: features.n_4w / 4,
        });
      }
      trainingError.hidden = true;
      form.elements.race_distance_km.value = features.race_distance_km;
      form.elements.race_elev_m.value = features.race_elev_m;
      cotFields.forEach((input) => { input.value = ""; });
      clearValidation(form);
    },
    showStep,
  };

  function showStep(step) {
    formSteps.forEach((section) => {
      section.hidden = Number(section.dataset.formStep) !== step;
    });
    document.querySelectorAll("[data-step-indicator]").forEach((indicator) => {
      const current = Number(indicator.dataset.stepIndicator) === step;
      indicator.classList.toggle("current", current);
      if (current) indicator.setAttribute("aria-current", "step");
      else indicator.removeAttribute("aria-current");
    });
    const labels = { 1: "Latihan", 2: "Target", 3: "Hasil" };
    document.querySelector("#stepAnnouncement").textContent = `Tahap ${step}: ${labels[step]}.`;
    const section = formSteps.find((item) => Number(item.dataset.formStep) === step);
    section.scrollIntoView({ behavior: "smooth", block: "start" });
    section.querySelector("button, a[href], input:not([type=file]), select")?.focus({ preventScroll: true });
  }
}

function addWeekRow(container, index, values = {}) {
  const row = document.createElement("div");
  row.className = "week-row";
  row.innerHTML = `
    <span class="week-index">Minggu ${index}</span>
    ${weekInput("distance", `Jarak (km), minggu ${index}`, values.distance)}
    ${weekInput("duration", `Durasi (menit), minggu ${index}`, values.duration)}
    ${weekInput("elevation", `Elevasi naik (m), minggu ${index}`, values.elevation)}
    ${weekInput("sessions", `Jumlah sesi, minggu ${index}`, values.sessions, "opsional")}
    <button class="remove-week" type="button" aria-label="Hapus minggu ${index}">×</button>`;
  row.querySelector(".remove-week").addEventListener("click", () => {
    if (container.children.length <= 4) return;
    row.remove();
    renumberWeeks(container);
  });
  container.append(row);
  renumberWeeks(container);
}

function weekInput(name, label, value = "", placeholder = "0") {
  const escapedLabel = escapeHtml(label);
  const escapedValue = escapeHtml(value ?? "");
  return `<label class="week-cell">${escapedLabel}
    <input data-field="${name}" type="number" min="0" step="any" value="${escapedValue}" placeholder="${placeholder}"></label>`;
}

function renumberWeeks(container) {
  [...container.children].forEach((row, index) => {
    const week = index + 1;
    row.querySelector(".week-index").textContent = `Minggu ${week}`;
    row.querySelectorAll(".week-cell").forEach((label) => {
      const field = label.querySelector("input").dataset.field;
      const captions = {
        distance: "Jarak (km)",
        duration: "Durasi (menit)",
        elevation: "Elevasi naik (m)",
        sessions: "Jumlah sesi",
      };
      label.firstChild.textContent = `${captions[field]}, minggu ${week}`;
    });
    const remove = row.querySelector(".remove-week");
    remove.disabled = index < 4;
    remove.setAttribute("aria-label", `Hapus minggu ${week}`);
  });
  document.querySelector("#addWeek").disabled = container.children.length >= 12;
}

function collectPayload(form, rows) {
  const weeks = [...rows.children].map((row) => {
    const value = (name) => Number(row.querySelector(`[data-field="${name}"]`).value) || 0;
    return {
      distance: value("distance"),
      duration: value("duration"),
      elevation: value("elevation"),
      sessions: value("sessions"),
    };
  });
  const totalDistance = weeks.reduce((sum, week) => sum + week.distance, 0);
  const totalDuration = weeks.reduce((sum, week) => sum + week.duration, 0);
  if (totalDistance <= 0 || totalDuration <= 0) {
    throw new Error("Isi jarak dan durasi lari untuk sedikitnya satu minggu.");
  }
  const weeklySessions = weeks.reduce(
    (sum, week) => sum + (week.sessions || (week.distance > 0 ? 1 : 0)),
    0,
  );
  const cot = parseCotMinutes(
    document.querySelector("#cotHours").value,
    document.querySelector("#cotMinutes").value,
    document.querySelector("#cotSeconds").value,
  );
  const payload = {
    km_wk_4w: totalDistance / weeks.length,
    pace_4w: totalDuration / totalDistance,
    elev_4w: (weeks.reduce((sum, week) => sum + week.elevation, 0) / weeks.length) * 4,
    n_4w: (weeklySessions / weeks.length) * 4,
    longest_4w: Math.max(...weeks.map((week) => week.distance)),
    race_type: form.elements.race_type.value,
    race_distance_km: Number(form.elements.race_distance_km.value),
    race_elev_m: Number(form.elements.race_elev_m.value) || 0,
  };
  if (cot != null) payload.cot_minutes = cot;
  return payload;
}

function parseCotMinutes(hours, minutes, seconds) {
  if ([hours, minutes, seconds].every((part) => !part)) return null;
  return (Number(hours) * 60) + Number(minutes) + (Number(seconds) / 60);
}

function clearValidation(form) {
  form.querySelectorAll("[aria-invalid=true]").forEach((field) => {
    field.removeAttribute("aria-invalid");
  });
  form.querySelectorAll(".field-error").forEach((error) => {
    error.hidden = true;
  });
}

function importActivityCsv(csvText, rows, result) {
  const records = csvText.trim().split(/\r?\n/).map((line) => (
    line.split(",").map((cell) => cell.trim().replace(/^"|"$/g, ""))
  ));
  if (records.length < 2) throw new Error("CSV tidak berisi baris aktivitas.");
  const headers = records[0].map((header) => header.toLowerCase());
  const indexOf = (...names) => names.map((name) => headers.indexOf(name)).find((index) => index >= 0);
  const timeIndex = indexOf("timestamp", "date", "start_date");
  const distanceIndex = indexOf("distance_km");
  const durationIndex = indexOf("duration_min", "moving_time_min");
  const elevationIndex = indexOf("elevation_gain_m", "elev_gain_m");
  if ([timeIndex, distanceIndex, durationIndex].some((index) => index == null)) {
    throw new Error("CSV perlu kolom timestamp, distance_km, dan duration_min.");
  }
  const activities = records.slice(1).map((cells) => ({
    date: new Date(cells[timeIndex]),
    distance: Number(cells[distanceIndex]),
    duration: Number(cells[durationIndex]),
    elevation: elevationIndex == null ? 0 : Number(cells[elevationIndex]) || 0,
  })).filter((activity) => (
    !Number.isNaN(activity.date.getTime()) && activity.distance > 0 && activity.duration > 0
  ));
  if (!activities.length) throw new Error("Tidak ada aktivitas dengan tanggal, jarak, dan durasi valid.");
  const latest = Math.max(...activities.map((activity) => activity.date.getTime()));
  const weekly = Array.from({ length: 12 }, () => ({
    distance: 0, duration: 0, elevation: 0, sessions: 0,
  }));
  activities.forEach((activity) => {
    const age = Math.floor((latest - activity.date.getTime()) / (7 * 24 * 60 * 60 * 1000));
    if (age < 12) {
      weekly[age].distance += activity.distance;
      weekly[age].duration += activity.duration;
      weekly[age].elevation += activity.elevation;
      weekly[age].sessions += 1;
    }
  });
  rows.replaceChildren();
  const firstDate = Math.min(...activities.map((activity) => activity.date.getTime()));
  const weeksToShow = Math.max(
    4,
    Math.min(12, Math.ceil((latest - firstDate) / (7 * 24 * 60 * 60 * 1000)) + 1),
  );
  for (let index = 0; index < weeksToShow; index += 1) {
    addWeekRow(rows, index + 1, weekly[index]);
  }
  result.innerHTML = `<div class="info-box" role="status">${activities.length} aktivitas CSV dimuat ke ringkasan ${weeksToShow} minggu.</div>`;
}
