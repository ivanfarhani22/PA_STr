// Tanggung jawab: panggilan HTTP dashboard dan pesan kegagalan API.

async function requestJson(url, operation, options) {
  const response = await fetch(url, options);
  const text = await response.text();
  let payload;
  try {
    payload = text ? JSON.parse(text) : {};
  } catch {
    const body = text.trim().slice(0, 240) || response.statusText;
    throw new Error(`${operation} gagal (HTTP ${response.status}): ${body}`);
  }
  if (!response.ok) {
    throw new Error(payload.detail || `${operation} gagal (HTTP ${response.status}).`);
  }
  return payload;
}

export function predict(payload) {
  return requestJson("/api/predict", "Prediksi", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function saveActual(logId, actualTimeMin) {
  return requestJson(`/api/actual/${logId}`, "Simpan waktu aktual", {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ actual_time_min: actualTimeMin }),
  });
}

export function getAthletes() {
  return requestJson("/api/dataset/athletes", "Muat daftar atlet");
}

export function getDatasetSamples(athleteId, weeks) {
  const url = `/api/dataset/athletes/${encodeURIComponent(athleteId)}/samples?weeks=${weeks}`;
  return requestJson(url, "Muat sampel dataset");
}

export function getReport() {
  return requestJson("/api/reports", "Muat laporan");
}
