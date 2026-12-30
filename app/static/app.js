// Tanggung jawab: menghubungkan navigasi dan modul halaman RunReady.

import { predict } from "./modules/api.js";
import { initializeDataset } from "./modules/dataset.js";
import { initializeForm } from "./modules/form.js";
import { loadReport } from "./modules/reports.js";
import {
  renderPredictionResult,
  showPredictionError,
  showPredictionLoading,
} from "./modules/results.js";
import { escapeHtml } from "./modules/utils.js";

const tabs = [...document.querySelectorAll(".tab")];
const views = [...document.querySelectorAll(".view")];
let formController;
let loadDataset;

function activateView(name) {
  tabs.forEach((tab) => {
    const active = tab.dataset.view === name;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-current", active ? "page" : "false");
  });
  views.forEach((view) => view.classList.toggle("active", view.id === `view-${name}`));
  if (name === "dataset") loadDataset();
  if (name === "report") loadReport();
}

async function submitPrediction(payload) {
  showPredictionLoading();
  formController.showStep(3);
  try {
    renderPredictionResult(await predict(payload));
  } catch (error) {
    showPredictionError(error);
  }
}

function useDatasetSample(sample) {
  formController.fillFromDataset(sample.features);
  formController.showStep(1);
  document.querySelector("#datasetRouteNotice").textContent =
    "Sampel tidak mencantumkan permukaan road/trail. Pilihan rute Anda dipertahankan; pastikan sesuai dengan skenario yang ingin diuji.";
  activateView("prediction");
  document.querySelector("#view-prediction").scrollIntoView({ behavior: "smooth" });
}

function showFormError(error) {
  const result = document.querySelector("#predictionResult");
  result.innerHTML = `<div class="panel warning-box" role="alert">${escapeHtml(error.message)}</div>`;
}

formController = initializeForm(submitPrediction, showFormError);
loadDataset = initializeDataset(useDatasetSample);

tabs.forEach((tab) => {
  tab.addEventListener("click", () => activateView(tab.dataset.view));
});
