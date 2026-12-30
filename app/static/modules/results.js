// Tanggung jawab: hasil utama, perbandingan model, residual, dan waktu aktual.

import { saveActual } from "./api.js";
import {
  comparisonTable,
  escapeHtml,
  formatNumber,
  MODEL_LABELS,
  MODEL_NAMES,
} from "./utils.js";

const resultArea = document.querySelector("#predictionResult");
let currentLogId = null;
let currentResidualDistribution = null;

export function showPredictionLoading() {
  resultArea.innerHTML = '<div class="panel muted" role="status">Sedang menghitung prediksi lima model…</div>';
}

export function showPredictionError(error) {
  resultArea.innerHTML = `<div class="panel warning-box" role="alert">${escapeHtml(error.message)}</div>`;
  resultArea.scrollIntoView({ behavior: "smooth", block: "start" });
}

export function renderPredictionResult(result) {
  currentLogId = result.id;
  currentResidualDistribution = result.residual_distribution;
  const main = result.main_prediction;
  const readinessMeaning = main.readiness_pct == null
    ? "Masukkan batas waktu agar sistem dapat memperkirakan peluang selesai sebelum batas tersebut."
    : `Diperkirakan ada peluang ${formatNumber(main.readiness_pct, 1)}% untuk finis sebelum batas waktu, berdasarkan variasi selisih yang pernah terjadi saat pengujian. Ini perkiraan, bukan jaminan finis.`;
  const readinessCategory = main.readiness_category || "Belum dinilai";
  const readinessWarning = main.readiness_pct != null && Number(main.readiness_pct) < 50;
  resultArea.innerHTML = `
    <div class="result-grid">
      <article class="result-card main">
        <p class="card-kicker">Perkiraan waktu finis dari model utama</p>
        <p class="finish-time">${escapeHtml(main.estimated_finish_time)}</p>
        <p class="card-kicker">Apakah cukup untuk batas waktu?</p>
        <div class="readiness-line">
          <strong class="readiness-percent">${readinessText(main.readiness_pct)}</strong>
          <span class="badge${readinessWarning ? " warn" : ""}">${escapeHtml(readinessCategory)}</span>
        </div>
        <p class="muted">${escapeHtml(readinessMeaning)}</p>
        ${main.cot_minutes == null ? "" : `<p class="muted">Batas yang dimasukkan: ${formatNumber(main.cot_minutes)} menit.</p>`}
        ${main.warning_message ? `<div class="warning-box" role="note">${escapeHtml(main.warning_message)}</div>` : ""}
        <div class="info-box">Prediksi waktu finis adalah estimasi statistik. Label Kaggle yang dipakai dalam penelitian bersifat proxy, bukan hasil lomba resmi.</div>
      </article>
      <article class="residual-card">
        <h3>Sebaran selisih prediksi terhadap aktual</h3>
        <p class="muted" id="residualChartDescription">Setiap batang menunjukkan jumlah sampel uji pada rentang selisih tertentu. Puncak yang dekat 0 menit berarti prediksi umumnya dekat dengan waktu aktual.</p>
        <div class="residual-chart-layout">
          <span class="residual-y-label">Frekuensi / jumlah sampel uji</span>
          <div class="residual-chart-main">
            <div class="residual-directions"><span>Aktual lebih cepat dari prediksi</span><span>Aktual lebih lambat dari prediksi</span></div>
            <div class="residual-chart-wrap">
              <canvas id="residualChart" tabindex="0" role="img" aria-label="Histogram selisih aktual dikurangi prediksi dalam menit" aria-describedby="residualChartDescription"></canvas>
              <div id="residualTooltip" class="chart-tooltip" role="tooltip" hidden></div>
            </div>
          </div>
        </div>
        <p class="residual-x-label">Selisih waktu: aktual − prediksi / residual (menit)</p>
        <div class="chart-legend"><span><i class="legend-bar"></i>Jumlah sampel pada rentang</span><span><i class="legend-zero"></i>0 menit (tepat)</span></div>
      </article>
    </div>
    <details class="model-details">
      <summary>Perbandingan semua model (shadow inference)</summary>
      <p class="muted">MAE adalah rata-rata besar selisih prediksi dari nilai acuan. Residual adalah selisih prediksi terhadap nilai acuan. OOF berarti setiap atlet diuji oleh model yang tidak dilatih menggunakan data atlet tersebut.</p>
      ${comparisonTable(result.all_models_comparison)}
      <form class="actual-form" id="actualForm">
        <label>Waktu aktual (menit)
          <input name="actual_time_min" type="number" min="0.1" step="0.1" required placeholder="Contoh: 245.5">
        </label>
        <button class="button secondary" type="submit">Simpan waktu aktual</button>
      </form>
      <div id="actualResponse" class="muted" role="status"></div>
      <p class="hint">Residual adalah selisih yang diamati antara hasil aktual dan prediksi. OOF berarti tiap atlet dinilai oleh model yang tidak dilatih pada atlet tersebut.</p>
    </details>`;
  drawResidualHistogram(currentResidualDistribution);
  document.querySelector("#actualForm").addEventListener("submit", submitActual);
  resultArea.scrollIntoView({ behavior: "smooth", block: "start" });
}

function readinessText(value) {
  if (value == null) return "Belum dihitung";
  return `${formatNumber(value, 1)}%`;
}

function drawResidualHistogram(distribution) {
  const canvas = document.querySelector("#residualChart");
  if (!canvas || !distribution?.counts?.length || distribution.edges?.length !== distribution.counts.length + 1) return;
  const context = canvas.getContext("2d");
  if (!context) return;
  const width = canvas.clientWidth || 500;
  const height = canvas.clientHeight || 240;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  context.scale(ratio, ratio);
  const counts = distribution.counts;
  const max = Math.max(...counts, 1);
  const edges = distribution.edges;
  const left = 48;
  const right = 12;
  const top = 14;
  const bottom = 34;
  const chartWidth = width - left - right;
  const chartHeight = height - top - bottom;
  const range = (edges[edges.length - 1] - edges[0]) || 1;
  context.clearRect(0, 0, width, height);
  context.font = "16px system-ui";
  context.fillStyle = "#43596b";
  context.strokeStyle = "#dce5eb";
  context.textAlign = "right";
  context.textBaseline = "middle";
  for (let tick = 0; tick <= 4; tick += 1) {
    const value = Math.round(max * (1 - tick / 4));
    const y = top + chartHeight * tick / 4;
    context.beginPath();
    context.moveTo(left, y);
    context.lineTo(width - right, y);
    context.stroke();
    context.fillText(String(value), left - 8, y);
  }
  const barWidth = chartWidth / counts.length;
  counts.forEach((count, index) => {
    const barHeight = (count / max) * chartHeight;
    context.fillStyle = "#087e83";
    context.fillRect(
      left + index * barWidth + 2,
      top + chartHeight - barHeight,
      Math.max(2, barWidth - 4),
      barHeight,
    );
  });
  context.strokeStyle = "#334b5c";
  context.lineWidth = 1.5;
  context.beginPath();
  context.moveTo(left, top);
  context.lineTo(left, height - bottom);
  context.lineTo(width - right, height - bottom);
  context.stroke();
  if (edges[0] <= 0 && edges[edges.length - 1] >= 0) {
    const zeroX = left + ((0 - edges[0]) / range) * chartWidth;
    context.save();
    context.strokeStyle = "#a44916";
    context.lineWidth = 2;
    context.setLineDash([6, 4]);
    context.beginPath();
    context.moveTo(zeroX, top);
    context.lineTo(zeroX, height - bottom);
    context.stroke();
    context.restore();
    context.fillStyle = "#71320f";
    context.textAlign = zeroX < width / 2 ? "left" : "right";
    context.textBaseline = "top";
    context.fillText("0 menit", zeroX + (zeroX < width / 2 ? 5 : -5), 1);
  }
  const ticks = [...new Set([edges[0], ...(edges[0] <= 0 && edges[edges.length - 1] >= 0 ? [0] : []), edges[edges.length - 1]])];
  context.fillStyle = "#334b5c";
  context.textBaseline = "top";
  ticks.forEach((value, index) => {
    const x = left + ((value - edges[0]) / range) * chartWidth;
    context.textAlign = index === 0 ? "left" : index === ticks.length - 1 ? "right" : "center";
    context.fillText(formatNumber(value, 1), x, height - bottom + 7);
  });
  attachHistogramTooltip(canvas, distribution, { left, right, top, bottom });
}

function attachHistogramTooltip(canvas, distribution, plot) {
  const tooltip = document.querySelector("#residualTooltip");
  const counts = distribution.counts;
  const edges = distribution.edges;
  const showBin = (index, x, y) => {
    if (index < 0 || index >= counts.length) {
      tooltip.hidden = true;
      return;
    }
    tooltip.textContent = `${formatNumber(edges[index], 2)} sampai ${formatNumber(edges[index + 1], 2)} menit · ${counts[index]} sampel`;
    tooltip.style.left = `${Math.max(4, Math.min(x + 12, canvas.clientWidth - 260))}px`;
    tooltip.style.top = `${Math.max(4, Math.min(y + 12, canvas.clientHeight - 48))}px`;
    tooltip.hidden = false;
  };
  canvas.onpointermove = (event) => {
    const bounds = canvas.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const chartWidth = bounds.width - plot.left - plot.right;
    const index = Math.floor(((x - plot.left) / chartWidth) * counts.length);
    showBin(index, x, event.clientY - bounds.top);
  };
  canvas.onpointerleave = () => { tooltip.hidden = true; };
  canvas.onfocus = () => {
    const index = counts.indexOf(Math.max(...counts));
    showBin(index, canvas.clientWidth / 2, 12);
  };
  canvas.onblur = () => { tooltip.hidden = true; };
}

async function submitActual(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const target = document.querySelector("#actualResponse");
  if (!form.reportValidity()) return;
  target.textContent = "Menyimpan waktu aktual…";
  try {
    const actual = Number(new FormData(form).get("actual_time_min"));
    const response = await saveActual(currentLogId, actual);
    target.textContent = `Waktu aktual tersimpan. Selisih prediksi − aktual: ${MODEL_NAMES
      .map((name) => `${MODEL_LABELS[name]} ${formatNumber(response.errors_min[name])} menit`)
      .join(" · ")}`;
  } catch (error) {
    target.textContent = error.message;
    target.classList.add("error-text");
  }
}

window.addEventListener("resize", () => drawResidualHistogram(currentResidualDistribution));
