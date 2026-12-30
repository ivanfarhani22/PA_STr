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

export function comparisonTable(predictions, errors = null, actual = null) {
  const showErrorRatio = errors != null && actual != null;
  const actualValue = Number(actual);
  return `<div class="table-wrap"><table>
    <thead><tr><th>Model</th><th>Prediksi (menit)</th>${actual == null ? "" : "<th>Aktual / proxy</th>"}${errors ? "<th>Selisih (menit)</th>" : ""}${showErrorRatio ? "<th>Error Ratio (%)</th>" : ""}</tr></thead>
    <tbody>${MODEL_NAMES.map((name) => `<tr>
      <td>${MODEL_LABELS[name]}</td>
      <td>${formatNumber(predictions?.[name])}</td>
      ${actual == null ? "" : `<td>${formatNumber(actual)}</td>`}
      ${errors ? `<td>${formatNumber(errors[name])}</td>` : ""}
      ${showErrorRatio ? `<td>${formatPercent(actualValue > 0 ? Math.abs(Number(predictions?.[name]) - actualValue) / actualValue * 100 : null)}</td>` : ""}
    </tr>`).join("")}</tbody>
  </table></div>`;
}
