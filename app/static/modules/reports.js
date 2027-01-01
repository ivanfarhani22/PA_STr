// Tanggung jawab: menampilkan metrik penelitian, grafik, dan evaluasi lapangan.

import { getReport } from "./api.js";
import {
  displayModelName,
  escapeHtml,
  formatNumber,
} from "./utils.js";

let loaded = false;

export async function loadReport() {
  const content = document.querySelector("#reportContent");
  if (loaded) return;
  content.innerHTML = '<div class="panel muted" role="status">Sedang memuat hasil eksperimen…</div>';
  try {
    const report = await getReport();
    content.innerHTML = renderReport(report);
    initializeLightbox(content);
    loaded = true;
  } catch (error) {
    content.innerHTML = `<div class="panel warning-box" role="alert">${escapeHtml(error.message)}</div>`;
  }
}

function renderReport(report) {
  const prep = report.preprocessing;
  return `
    <div class="report-stats">
      <div class="stat-card"><span>AKTIVITAS MENTAH</span><strong>${formatCount(prep.raw_rows)}</strong><span>baris CSV Kaggle</span></div>
      <div class="stat-card"><span>SETELAH PEMBERSIHAN</span><strong>${formatCount(prep.clean_rows)}</strong><span>baris aktivitas</span></div>
      <div class="stat-card"><span>ATLET BERLABEL</span><strong>${prep.labeled_athletes ?? "—"}</strong><span>pada dataset split</span></div>
      <div class="stat-card"><span>SAMPEL PROXY</span><strong>${formatCount(prep.proxy_samples)}</strong><span>label target internal</span></div>
    </div>
    <section class="report-section"><h3>Pembersihan data</h3>
      ${figures(report.figures, (figure) => figure.title.includes("pace"))}
      <p class="info-box">${escapeHtml(prep.target_note)}</p>
    </section>
    <section class="report-section"><h3>Perbandingan model · MAE dalam menit</h3>
      ${renderModelMetrics(report.model_comparison)}
      <p class="hint"><strong>Cetak tebal</strong> menandai nilai terbaik pada masing-masing kelompok (nilai terkecil untuk MAE, MAPE, dan RMSE; nilai terbesar untuk R²), serta model utama terpilih berdasarkan <strong>Cross-Validation (CV OOF)</strong>.</p>
      ${figures(report.figures, (figure) => figure.title.includes("MAE") || figure.title.includes("Learning"))}
      <p class="hint">MAE adalah rata-rata galat absolut (menit); MAPE adalah rata-rata galat absolut relatif (%); RMSE memberi penalti lebih besar pada galat besar (menit); R² menunjukkan variasi target yang dijelaskan model. CV OOF menguji atlet yang tidak dilatih pada fold terkait. Semua metrik internal mengukur kecocokan terhadap label proxy Kaggle, bukan hasil lomba resmi.</p>
      ${renderModelSelectionAnalysis(report.model_comparison, report.metrics)}
    </section>
    <section class="report-section"><h3>Kalibrasi, uji luar, dan batas penggunaan</h3>
      ${figures(report.figures, (figure) => figure.title.includes("Kalibrasi") || figure.title.includes("maraton") || figure.title.includes("UTMB"))}
      ${renderCalibration(report.metrics?.readiness_calibration)}
      ${renderNotebookEvidence(report.notebook_evidence)}
      ${renderExternalTable(report.external_validation)}
      <ul class="analysis-list">${(report.interpretation || []).map((text) => `<li>${escapeHtml(text)}</li>`).join("")}</ul>
    </section>
    <section class="report-section"><h3>Catatan uji lapangan</h3>
      <p class="muted">${report.field_actual_count} log sudah memiliki waktu aktual. Selisih dihitung sebagai prediksi dikurangi aktual.</p>
      ${renderFieldLogs(report.field_logs || [])}
    </section>`;
}

function formatCount(value) {
  return value == null ? "—" : Number(value).toLocaleString("id-ID");
}

function figures(allFigures, include) {
  const selected = allFigures.filter(include).filter((figure) => figure.available);
  if (!selected.length) return '<p class="muted">Grafik belum tersedia.</p>';
  return `<div class="figure-grid">${selected.map((figure) => `
    <figure class="figure-card">
      <button class="figure-zoom" type="button" aria-label="Perbesar grafik: ${escapeHtml(figure.title)}">
        <img src="${escapeHtml(figure.url)}" alt="${escapeHtml(figure.title)}" loading="lazy">
      </button>
      <figcaption>${escapeHtml(figure.title)}<small class="figure-hint">Klik gambar untuk memperbesar.</small></figcaption>
    </figure>`).join("")}</div>`;
}

function initializeLightbox(content) {
  const dialog = document.querySelector("#imageLightbox");
  const image = dialog.querySelector(".lightbox-image");
  const caption = dialog.querySelector("#lightboxCaption");
  dialog.querySelector(".lightbox-close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) dialog.close();
  });
  content.querySelectorAll(".figure-zoom").forEach((button) => {
    button.addEventListener("click", () => {
      const thumbnail = button.querySelector("img");
      image.src = thumbnail.src;
      image.alt = thumbnail.alt;
      caption.textContent = thumbnail.alt;
      dialog.showModal();
    });
  });
}

function renderModelMetrics(rows) {
  if (!rows?.length) return '<p class="muted">Belum ada tabel metrik model.</p>';
  const metrics = [
    { key: "MAE", digits: 2, better: "min", legacy: { train: ["train_mae", "TRAIN_MAE"], cv_oof: ["cv_oof_mae", "CV_MAE"], holdout: ["holdout_mae", "TEST_MAE"] } },
    { key: "MAPE", digits: 2, better: "min", legacy: { train: ["train_mape", "TRAIN_MAPE_%"], cv_oof: ["cv_oof_mape", "CV_MAPE_%"], holdout: ["holdout_mape", "TEST_MAPE_%"] } },
    { key: "RMSE", digits: 2, better: "min", legacy: { train: ["train_rmse", "TRAIN_RMSE"], cv_oof: ["cv_oof_rmse", "CV_RMSE"], holdout: ["holdout_rmse", "TEST_RMSE"] } },
    { key: "R2", label: "R²", digits: 4, better: "max", legacy: { train: ["train_r2", "TRAIN_R2"], cv_oof: ["cv_oof_r2", "CV_R2"], holdout: ["holdout_r2", "TEST_R2"] } },
  ];
  const value = (row, split, metric) => {
    const direct = row[split]?.[metric.key];
    if (direct != null) return Number(direct);
    const legacyVal = metric.legacy[split].map((key) => row[key]).find((item) => item != null);
    return legacyVal != null ? Number(legacyVal) : null;
  };
  const splits = [
    { key: "train", label: "Training", headerClass: "split-header-train" },
    { key: "cv_oof", label: "Cross-Validation (CV OOF)", headerClass: "split-header-cv" },
    { key: "holdout", label: "Testing Holdout", headerClass: "split-header-holdout" },
  ];
  const bestBySplit = {};
  splits.forEach((split) => {
    bestBySplit[split.key] = {};
    metrics.forEach((metric) => {
      const vals = rows.map((row) => value(row, split.key, metric)).filter((v) => Number.isFinite(v));
      if (!vals.length) {
        bestBySplit[split.key][metric.key] = null;
        return;
      }
      bestBySplit[split.key][metric.key] = metric.better === "min" ? Math.min(...vals) : Math.max(...vals);
    });
  });
  const isBest = (val, bestVal) => Number.isFinite(val) && Number.isFinite(bestVal) && Math.abs(val - bestVal) <= 1e-12;
  const bestCvMae = bestBySplit.cv_oof.MAE;
  return `<div class="table-wrap"><table class="metrics-table"><thead>
    <tr><th rowspan="2" class="model-col">Model</th>${splits.map((split) => `<th colspan="4" class="split-group-start ${split.headerClass}">${split.label}</th>`).join("")}</tr>
    <tr>${splits.map((split) => metrics.map((metric, idx) => `<th class="${idx === 0 ? "split-group-start " : ""}${split.headerClass}">${metric.label || metric.key}${metric.key === "MAE" || metric.key === "RMSE" ? " (menit)" : metric.key === "MAPE" ? " (%)" : ""}</th>`).join("")).join("")}</tr>
    </thead><tbody>
    ${rows.map((row) => {
      const isSelected = isBest(value(row, "cv_oof", metrics[0]), bestCvMae);
      return `<tr class="${isSelected ? "best-model-row" : ""}">
      <td class="model-col">${isSelected ? `<strong>${escapeHtml(displayModelName(row.model))}</strong> <span class="best-badge">Terbaik (CV)</span>` : escapeHtml(displayModelName(row.model))}</td>
      ${splits.map((split) => metrics.map((metric, idx) => {
        const val = value(row, split.key, metric);
        const best = isBest(val, bestBySplit[split.key][metric.key]);
        const cls = `${idx === 0 ? "split-group-start " : ""}${best ? "best-metric" : ""}`.trim();
        const formatted = formatNumber(val, metric.digits);
        return `<td${cls ? ` class="${cls}"` : ""}>${best ? `<strong>${formatted}</strong>` : formatted}</td>`;
      }).join("")).join("")}
    </tr>`;
    }).join("")}
  </tbody></table></div>`;
}

function renderModelSelectionAnalysis(rows, metrics) {
  if (!rows?.length) return "";
  const byKey = Object.fromEntries(rows.map((row) => [String(row.model).toLowerCase(), row]));
  const gap = (row) => {
    const trainMae = row?.train?.MAE;
    const cvMae = row?.cv_oof?.MAE;
    return Number.isFinite(trainMae) && Number.isFinite(cvMae) ? cvMae - trainMae : null;
  };
  const ensemble = byKey.ensemble;
  const lr = byKey.lr;
  const rf = byKey.rf;
  const xgb = byKey.xgb;
  const catboost = byKey.catboost;
  const selectedLabel = metrics?.selected_ensemble ? ` (${escapeHtml(metrics.selected_ensemble)})` : "";
  const fmtGap = (row) => {
    const g = gap(row);
    return g == null ? "—" : `${g >= 0 ? "+" : ""}${formatNumber(g, 2)} menit`;
  };
  return `<div class="model-selection-analysis">
    <h4>Analisis Pemilihan Model Terbaik</h4>
    <p class="info-box"><strong>Model terbaik yang dipilih: Ensemble utama${selectedLabel}.</strong> Pemilihan dilakukan berdasarkan <strong>Cross-Validation (CV OOF)</strong> per atlet (menggunakan <em>GroupKFold</em>) agar tidak terjadi kebocoran data (<em>data leakage</em>) dari <em>Testing Holdout</em> dan model dievaluasi pada atlet yang belum pernah dilihat saat pelatihan. Pada CV OOF, Ensemble utama menempati peringkat pertama pada seluruh metrik sekaligus${ensemble ? ` (MAE <strong>${formatNumber(ensemble.cv_oof?.MAE, 2)} menit</strong>, MAPE <strong>${formatNumber(ensemble.cv_oof?.MAPE, 2)}%</strong>, RMSE <strong>${formatNumber(ensemble.cv_oof?.RMSE, 2)} menit</strong>, R² <strong>${formatNumber(ensemble.cv_oof?.R2, 4)}</strong>)` : ""}, serta menjaga selisih MAE Train–CV tetap terkendali (${fmtGap(ensemble)}) sehingga keseimbangan bias–varians lebih optimal dibanding model tunggal.</p>
    
    <div class="ensemble-explanation" style="margin-top: 15px; padding: 12px; background: rgba(22, 130, 127, 0.05); border-left: 4px solid #16827f; border-radius: 4px;">
      <p style="margin: 0 0 8px 0;"><strong>Penjelasan Arsitektur Ensemble & Pemilihan Komponen (Stacking Regressor dengan Meta-Model Ridge):</strong></p>
      <ul class="analysis-list" style="margin: 0; padding-left: 20px;">
        <li><strong>Penggabungan model apa?</strong> Ensemble utama menggunakan teknik <em>stacking</em> yang menggabungkan <strong>XGBoost</strong> (sebagai base model non-linear bertenaga tinggi) dan <strong>Regresi Linear (LR)</strong> (sebagai jangkar linear yang stabil), dengan meta-model <strong>Ridge Regression</strong> di lapis akhir untuk mereduksi galat sisa (<em>residuals</em>).</li>
        <li><strong>Mengapa memilih kombinasi tersebut?</strong> Kombinasi XGBoost dan Linear Regression saling melengkapi: XGBoost menangkap pola non-linear yang kompleks dari data historis latihan, sementara Regresi Linear memberikan stabilitas dan koefisien yang tidak mudah <em>overfitting</em>. Meta-model Ridge menggabungkan prediksi keduanya secara optimal berdasarkan validasi silang OOF.</li>
        <li><strong>Mengapa tidak menggunakan semua model (misal <code>stack_all_four</code> mencakup LR, RF, XGB, dan CatBoost)?</strong> Pengujian kandidat juga mencakup penggabungan keempat model sekaligus. Namun, penambahan Random Forest dan CatBoost ke dalam <em>stacking</em> justru meningkatkan kompleksitas dan risiko multikolinearitas (karena CatBoost dan XGBoost memiliki karakteristik pohon keputusan yang mirip), serta terbukti menghasilkan MAE CV OOF yang sedikit lebih tinggi dibanding kombinasi ramping XGBoost + LR. Oleh karena itu, prinsip parsimoni (kesederhanaan model yang efektif) dipilih untuk menghindari kompleksitas berlebih tanpa peningkatan performa.</li>
      </ul>
    </div>

    <p class="muted" style="margin-top: 15px;"><strong>Alasan model lain tidak dipilih sebagai model utama:</strong></p>
    <ul class="analysis-list">
      ${lr ? `<li><strong>Regresi Linear (tidak dipilih sebagai model tunggal):</strong> memiliki selisih MAE Train–CV paling kecil (${fmtGap(lr)}), menandakan sangat stabil dan minim <em>overfitting</em>. Namun, performanya paling rendah di CV OOF (MAE ${formatNumber(lr.cv_oof?.MAE, 2)} menit, RMSE ${formatNumber(lr.cv_oof?.RMSE, 2)} menit) maupun holdout (MAE ${formatNumber(lr.holdout?.MAE, 2)} menit) karena hubungan linear tidak menangkap pola non-linear. Model ini tetap dimanfaatkan sebagai salah satu komponen di dalam <em>stacking ensemble</em>.</li>` : ""}
      ${rf ? `<li><strong>Random Forest (tidak dipilih):</strong> memang unggul mutlak pada data <em>Training</em> (MAE ${formatNumber(rf.train?.MAE, 2)} menit, R² ${formatNumber(rf.train?.R2, 4)}), tetapi mengalami lompatan galat terbesar ke CV OOF (MAE ${formatNumber(rf.cv_oof?.MAE, 2)} menit, selisih ${fmtGap(rf)}). Pola ini menunjukkan indikasi <em>overfitting</em> yang kuat sehingga tidak layak dipilih sebagai model utama.</li>` : ""}
      ${xgb ? `<li><strong>XGBoost (tidak dipilih sebagai model tunggal):</strong> merupakan model tunggal terbaik pada CV OOF (MAE ${formatNumber(xgb.cv_oof?.MAE, 2)} menit, RMSE ${formatNumber(xgb.cv_oof?.RMSE, 2)} menit) dengan selisih Train–CV moderat (${fmtGap(xgb)}). Meski demikian, keempat metrik CV OOF-nya masih sedikit kalah dari Ensemble utama, sehingga XGBoost dipakai sebagai komponen utama di dalam <em>stacking ensemble</em> bersama Regresi Linear.</li>` : ""}
      ${catboost ? `<li><strong>CatBoost (tidak dipilih):</strong> memperoleh skor terbaik pada <em>Testing Holdout</em> (MAE ${formatNumber(catboost.holdout?.MAE, 2)} menit, RMSE ${formatNumber(catboost.holdout?.RMSE, 2)} menit, R² ${formatNumber(catboost.holdout?.R2, 4)}). Namun pada evaluasi CV OOF yang mencakup seluruh 86 atlet latih, CatBoost masih berada di bawah Ensemble utama dan XGBoost (MAE ${formatNumber(catboost.cv_oof?.MAE, 2)} menit, selisih Train–CV ${fmtGap(catboost)}). Sesuai protokol evaluasi yang sah, model tidak boleh dipilih berdasarkan skor holdout karena berisiko bias terhadap 21 atlet uji.</li>` : ""}
    </ul>
  </div>`;
}

function renderCalibration(calibration) {
  if (!calibration) return '<p class="muted">Nilai kalibrasi belum tersedia.</p>';
  return `<h4>Kalibrasi peluang COT</h4>
    <div class="sample-summary">
      <span>Brier score: <strong>${formatNumber(calibration.brier_score, 4)}</strong></span>
      <span>Nilai pembanding: <strong>${formatNumber(calibration.reference_brier, 4)}</strong></span>
      <span>Jumlah sampel uji: <strong>${calibration.test_rows}</strong></span>
    </div>
    <p class="hint">Brier score mengukur selisih antara peluang yang diprediksi dan hasil yang diamati; lebih kecil lebih baik. ${escapeHtml(calibration.target_note)}</p>
    <details class="technical-details"><summary>Rincian bin kalibrasi</summary>
      <div class="table-wrap"><table><thead><tr><th>Rentang peluang</th><th>Jumlah</th><th>Peluang prediksi</th><th>Proporsi teramati</th></tr></thead><tbody>
        ${(calibration.table || []).map((row) => `<tr><td>${escapeHtml(row.probability_bin)}</td><td>${row.n}</td><td>${formatNumber(row.predicted_probability, 2)}</td><td>${formatNumber(row.observed_rate, 2)}</td></tr>`).join("")}
      </tbody></table></div>
    </details>`;
}

function renderNotebookEvidence(evidence) {
  if (!evidence) return "";
  const prague = evidence.prague_transfer;
  const utmb = evidence.utmb_event;
  const participants = evidence.utmb_2017_participants;
  return `<h4>Bukti eksternal dari notebook (terpisah dari uji model utama)</h4>
    <div class="table-wrap"><table><thead><tr><th>Analisis</th><th>Sampel / unit</th><th>Hasil ringkas</th><th>Batasan</th></tr></thead><tbody>
      <tr><td>Dataset 8 · maraton Prague</td><td>${prague.sample_count} pelari · ${prague.event_count} event / ${prague.year_count} tahun</td><td>${escapeHtml(prague.model)}: MAE ${formatNumber(prague.MAE_min)} menit, RMSE ${formatNumber(prague.RMSE_min)} menit, MAPE ${formatNumber(prague.MAPE_pct)}%</td><td>${escapeHtml(prague.caveat)}</td></tr>
      <tr><td>UTMB level event</td><td>${formatCount(utmb.event_count)} event · ${escapeHtml(utmb.years)}</td><td>MAE ${formatNumber(utmb.distance_only_MAE_hours, 3)} jam (jarak) vs ${formatNumber(utmb.distance_elevation_MAE_hours, 3)} jam (jarak + elevasi/km)</td><td>${escapeHtml(utmb.caveat)}</td></tr>
      <tr><td>Peserta UTMB 2017</td><td>${formatCount(participants.finishers)} finis · ${formatCount(participants.dnf) } tidak finis</td><td>Median waktu finis ${formatNumber(participants.median_finisher_time_hours)} jam</td><td>${escapeHtml(participants.caveat)}</td></tr>
    </tbody></table></div>`;
}

function renderExternalTable(rows) {
  if (!rows?.length) return "";
  return `<details class="technical-details"><summary>Rincian data pembanding eksternal</summary>
    <div class="table-wrap"><table><thead><tr><th>Dataset</th><th>Tujuan</th><th>Fitur individu tersedia</th><th>Batasan</th></tr></thead><tbody>
      ${rows.map((row) => `<tr><td>${escapeHtml(row.dataset)}</td><td>${escapeHtml(row.purpose)}</td><td>${row.training_features_available ? "Ya" : "Tidak"}</td><td>${escapeHtml(row.caveat)}</td></tr>`).join("")}
    </tbody></table></div></details>`;
}

function renderFieldLogs(rows) {
  if (!rows.length) return '<p class="empty-state">Belum ada catatan uji lapangan.</p>';
  const modelKeys = ["lr", "rf", "xgb", "catboost", "ensemble"];
  const labels = ["Regresi Linear", "Random Forest", "XGBoost", "CatBoost", "Ensemble"];
  return `<div class="table-wrap"><table><thead><tr><th>Waktu</th><th>Sesi</th><th>Rute</th><th>Aktual</th>${labels.map((label) => `<th>${label}: prediksi / selisih</th>`).join("")}</tr></thead><tbody>
    ${rows.map((row) => `<tr>
      <td>${escapeHtml(row.created_at)}</td><td>${escapeHtml(row.session_type)}</td><td>${escapeHtml(row.race_type)}</td><td>${formatNumber(row.actual_time_min)}</td>
      ${modelKeys.map((name) => `<td>${formatNumber(row[`pred_${name}`])} / ${formatNumber(row.errors_min?.[name])}</td>`).join("")}
    </tr>`).join("")}
  </tbody></table></div>`;
}
