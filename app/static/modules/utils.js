// Tanggung jawab: format angka, label model, dan tabel perbandingan bersama.

export const MODEL_NAMES = ["lr", "rf", "xgb", "catboost", "ensemble"];
export const MODEL_LABELS = {
  lr: "Regresi Linear",
  rf: "Random Forest",
  xgb: "XGBoost",
  catboost: "CatBoost",
  ensemble: "Ensemble utama",
};

export function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[char]);
}

export function formatNumber(value, digits = 2) {
  if (value === null || value === undefined || value === "") return "—";
  return Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";
}

export function formatPercent(value) {
  if (value === null || value === undefined || value === "") return "—";
  const number = Number(value);
  return Number.isFinite(number)
    ? `${new Intl.NumberFormat("id-ID", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    }).format(number)}%`
    : "—";
}

export function displayModelName(name) {
  const key = String(name).toLowerCase().replace(/[^a-z]/g, "");
  const names = {
    lr: "Regresi Linear",
    linreg: "Regresi Linear",
    linearregression: "Regresi Linear",
    rf: "Random Forest",
    xgb: "XGBoost",
    xgboost: "XGBoost",
    catboost: "CatBoost",
    ensemble: "Ensemble utama",
  };
  return names[key] || String(name);
}

export function formatTime(minutes) {
  if (minutes === null || minutes === undefined || minutes === "" || Number.isNaN(Number(minutes))) {
    return "—";
  }
  const num = Number(minutes);
  if (!Number.isFinite(num)) return "—";

  const isNegative = num < 0;
  const totalSeconds = Math.round(Math.abs(num) * 60);
  const hours = Math.floor(totalSeconds / 3600);
  const remainder = totalSeconds % 3600;
  const wholeMinutes = Math.floor(remainder / 60);
  const seconds = remainder % 60;

  const formatted = `${String(hours).padStart(2, "0")}:${String(wholeMinutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
  return isNegative ? `-${formatted}` : formatted;
}

export function comparisonTable(predictions, errors = null, actual = null) {
  const showErrorRatio = errors != null && actual != null;
  const actualValue = Number(actual);
  return `<div class="table-wrap"><table>
    <thead><tr><th>Model</th><th>Prediksi (menit)</th>${actual == null ? "" : "<th>Aktual / proxy</th>"}${errors ? "<th>Selisih (menit)</th>" : ""}${showErrorRatio ? "<th>Error Ratio (%)</th>" : ""}</tr></thead>
    <tbody>${MODEL_NAMES.map((name) => `<tr>
      <td>${MODEL_LABELS[name]}</td>
      <td>${formatNumber(predictions?.[name])} menit <span class="muted">(${formatTime(predictions?.[name])})</span></td>
      ${actual == null ? "" : `<td>${formatNumber(actual)} menit <span class="muted">(${formatTime(actual)})</span></td>`}
      ${errors ? `<td>${formatNumber(errors[name])} menit <span class="muted">(${formatTime(errors[name])})</span></td>` : ""}
      ${showErrorRatio ? `<td>${formatPercent(actualValue > 0 ? Math.abs(Number(predictions?.[name]) - actualValue) / actualValue * 100 : null)}</td>` : ""}
    </tr>`).join("")}</tbody>
  </table></div>`;
}
