// Tanggung jawab: pilihan atlet, sampel simulasi, dan penjelasan auto-fill.

import { getAthletes, getDatasetSamples } from "./api.js";
import { comparisonTable, escapeHtml, formatNumber } from "./utils.js";

let samples = [];
let loaded = false;

export function initializeDataset(onUseSample) {
  const athleteSelect = document.querySelector("#athleteSelect");
  const windowSelect = document.querySelector("#windowSelect");
  const sampleSelect = document.querySelector("#sampleSelect");
  const detail = document.querySelector("#datasetDetail");

  async function loadSamples() {
    if (!athleteSelect.value) {
      sampleSelect.disabled = true;
      sampleSelect.innerHTML = '<option value="">Pilih atlet dahulu</option>';
      detail.textContent = "Pilih atlet untuk memuat sampel.";
      return;
    }
    detail.textContent = "Sedang memuat sampel dan menghitung lima model…";
    sampleSelect.disabled = true;
    try {
      const response = await getDatasetSamples(athleteSelect.value, windowSelect.value);
      samples = response.samples;
      sampleSelect.innerHTML = samples.map((sample, index) =>
        `<option value="${index}">${escapeHtml(sample.race_date)} · ${escapeHtml(sample.race_type_std)} · ${formatNumber(sample.distance_km, 1)} km · ${escapeHtml(sample.label_type)}</option>`,
      ).join("");
      sampleSelect.disabled = samples.length === 0;
      if (!samples.length) {
        detail.textContent = "Tidak ada sampel untuk atlet dan rentang latihan ini.";
        return;
      }
      renderSample(Number(sampleSelect.value), onUseSample, detail, windowSelect);
    } catch (error) {
      detail.innerHTML = `<span class="error-text" role="alert">${escapeHtml(error.message)}</span>`;
    }
  }

  athleteSelect.addEventListener("change", loadSamples);
  windowSelect.addEventListener("change", loadSamples);
  sampleSelect.addEventListener("change", () => {
    renderSample(Number(sampleSelect.value), onUseSample, detail, windowSelect);
  });

  return async function loadAthletesOnce() {
    if (loaded) return;
    detail.textContent = "Sedang memuat daftar atlet…";
    try {
      const athletes = await getAthletes();
      athleteSelect.innerHTML = '<option value="">Pilih ID atlet</option>'
        + athletes.map((id) => `<option value="${escapeHtml(id)}">${escapeHtml(id)}</option>`).join("");
      loaded = true;
      detail.textContent = "Pilih atlet untuk melihat sampel.";
    } catch (error) {
      athleteSelect.innerHTML = `<option value="">${escapeHtml(error.message)}</option>`;
      detail.textContent = "Daftar atlet gagal dimuat.";
    }
  };
}

function renderSample(index, onUseSample, detail, windowSelect) {
  const sample = samples[index];
  if (!sample) return;
  detail.innerHTML = `
    <div class="autofill-row">
      <div><strong>Fitur dari sampel</strong><div class="hint">Permukaan road/trail tidak tersedia di data sampel.</div></div>
      <button class="button secondary" id="useDatasetSample" type="button">Gunakan fitur di menu Prediksi</button>
    </div>
    <div class="sample-summary">
      <span>Label acuan/proxy: <strong>${formatNumber(sample.actual_time_min)} menit</strong></span>
      <span>Jarak lomba: <strong>${formatNumber(sample.distance_km, 1)} km</strong></span>
      <span>Rentang latihan: <strong>${windowSelect.value} minggu</strong></span>
      <span>Jenis label: <strong>${escapeHtml(sample.label_type)}</strong></span>
    </div>
    <div class="muted">Fitur terisi: ${Object.entries(sample.features)
      .filter(([name]) => name !== "race_type")
      .map(([name, value]) => `${escapeHtml(name)} = ${formatNumber(value)}`).join(" · ")}</div>
    <h3>Label acuan/proxy dibanding lima model (menit)</h3>
    ${comparisonTable(sample.predictions, sample.errors_min, sample.actual_time_min)}
    <p class="hint">Selisih = prediksi − label dataset. Label internal adalah proxy aktivitas.</p>`;
  document.querySelector("#useDatasetSample").addEventListener("click", () => {
    onUseSample(sample);
  });
}
