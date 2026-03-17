# -*- coding: utf-8 -*-
"""FastAPI application for model prediction and data drift monitoring.

Provides REST endpoints for:
- Health checks
- Sensor predictions using a trained RandomForest model
- Data drift detection and monitoring with Evidently
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

# ---------------------------
# Rutas base y artefactos
# ---------------------------
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "datos_sensor.csv"
MODEL_PATH = BASE_DIR / "models" / "modelo_sensores.pkl"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
REPORT_HTML = REPORTS_DIR / "reporte_drift.html"

# ---------------------------
# Crear app
# ---------------------------
app = FastAPI(title="API Predicción y Monitoreo (Semana 2)", version="2.0.0")

# ---------------------------
# Carga de modelo
# ---------------------------
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"No se encontró el modelo en {MODEL_PATH}. "
        f"Ejecuta primero el entrenamiento (src/entrenar_modelo.py)."
    )
modelo = joblib.load(MODEL_PATH)


# ---------------------------
# Schemas (Pydantic)
# ---------------------------
class EntradaSensor(BaseModel):
    """Entrada para predicción con el modelo de sensores (Semana 2)."""

    temperatura: float = Field(..., description="Temperatura medida")
    vibracion: float = Field(..., description="Vibración medida")


class MonitorParams(BaseModel):
    """Parámetros para simular el batch actual en /monitor."""

    size: int = Field(200, ge=50, le=5000, description="Tamaño del batch actual")
    temp_mean: float = Field(
        90, description="Media simulada de temperatura del batch actual"
    )
    temp_std: float = Field(5, ge=0.1, description="Desviación simulada de temperatura")
    vib_mean: float = Field(
        1.0, description="Media simulada de vibración del batch actual"
    )
    vib_std: float = Field(0.1, ge=0.01, description="Desviación simulada de vibración")
    k_sigma: float = Field(
        2.0,
        ge=0.5,
        le=4.0,
        description="Multiplicador de sigma para límites (ref_mean + k*ref_std)",
    )


# ---------------------------
# Utils
# ---------------------------
def _build_reference_and_current(
    reference_frac=0.7, seed=42, params: MonitorParams | None = None
):
    """Construye dataset de referencia y batch actual con parámetros controlables."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"No hay datos en {DATA_PATH}. Genera primero el CSV (src/generar_datos.py)."
        )
    df = pd.read_csv(DATA_PATH)

    # referencia: igual que en entrenamiento (muestra aleatoria)
    ref = df.sample(frac=reference_frac, random_state=seed)[
        ["temperatura", "vibracion"]
    ]

    # batch actual parametrizable
    monitor_params = params if params is not None else MonitorParams()
    rng = np.random.default_rng(seed + 1)
    curr = pd.DataFrame(
        {
            "temperatura": rng.normal(
                loc=monitor_params.temp_mean,
                scale=monitor_params.temp_std,
                size=monitor_params.size,
            ),
            "vibracion": rng.normal(
                loc=monitor_params.vib_mean,
                scale=monitor_params.vib_std,
                size=monitor_params.size,
            ),
        }
    )
    return ref, curr, monitor_params


def _compute_k_sigma_limits(ref_data: pd.DataFrame, k_sigma: float) -> dict:
    """Calculate k-sigma limits for temperature and vibration from reference data."""
    ref_temp_mean = float(ref_data["temperatura"].mean())
    ref_temp_std = float(ref_data["temperatura"].std())
    ref_vib_mean = float(ref_data["vibracion"].mean())
    ref_vib_std = float(ref_data["vibracion"].std())

    return {
        "temp": {
            "ref_mean": ref_temp_mean,
            "ref_std": ref_temp_std,
            "upper_limit": ref_temp_mean + k_sigma * ref_temp_std,
        },
        "vibration": {
            "ref_mean": ref_vib_mean,
            "ref_std": ref_vib_std,
            "upper_limit": ref_vib_mean + k_sigma * ref_vib_std,
        },
    }


def _evaluate_alerts(curr_data: pd.DataFrame, limits: dict) -> dict:
    """Evaluate alerts based on current data and k-sigma limits."""
    curr_temp_mean = float(curr_data["temperatura"].mean())
    curr_vib_mean = float(curr_data["vibracion"].mean())

    return {
        "temp": {
            "current_mean": curr_temp_mean,
            "alert": curr_temp_mean > limits["temp"]["upper_limit"],
        },
        "vibration": {
            "current_mean": curr_vib_mean,
            "alert": curr_vib_mean > limits["vibration"]["upper_limit"],
        },
    }


def _run_drift_report_and_summary(params: MonitorParams):
    """Corre Evidently, guarda HTML y devuelve resumen con límites k-sigma y alertas claras."""
    ref, curr, monitor_params = _build_reference_and_current(params=params)

    # 1) Evidently
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref, current_data=curr)
    report.save_html(str(REPORT_HTML))
    m0 = report.as_dict()["metrics"][0]["result"]
    dataset_drift = bool(m0.get("dataset_drift"))

    # 2) Límites por k sigmas
    limits = _compute_k_sigma_limits(ref, monitor_params.k_sigma)
    alerts = _evaluate_alerts(curr, limits)

    return {
        "dataset_drift": dataset_drift,
        "share_of_drifted_features": m0.get("share_of_drifted_features"),
        "n_drifted_features": m0.get("number_of_drifted_features"),
        "limits": {
            "k_sigma": monitor_params.k_sigma,
            "temp": {
                "ref_mean": round(limits["temp"]["ref_mean"], 3),
                "ref_std": round(limits["temp"]["ref_std"], 3),
                "upper_limit": round(limits["temp"]["upper_limit"], 3),
                "current_mean": round(alerts["temp"]["current_mean"], 3),
                "alert": alerts["temp"]["alert"],
            },
            "vibration": {
                "ref_mean": round(limits["vibration"]["ref_mean"], 3),
                "ref_std": round(limits["vibration"]["ref_std"], 3),
                "upper_limit": round(limits["vibration"]["upper_limit"], 3),
                "current_mean": round(alerts["vibration"]["current_mean"], 3),
                "alert": alerts["vibration"]["alert"],
            },
        },
        "report_path": str(REPORT_HTML),
    }


# ---------------------------
# Endpoints
# ---------------------------
@app.get("/health")
def health():
    """Check API health and availability of required resources (model and data)."""
    return {
        "status": "ok",
        "model_exists": MODEL_PATH.exists(),
        "data_exists": DATA_PATH.exists(),
        "report_target": str(REPORT_HTML),
    }


@app.post("/predecir_sensores")
def predecir_sensores(entrada: EntradaSensor):
    """Predicción con el modelo de Semana 2 (features: temperatura, vibración)."""
    df = pd.DataFrame([entrada.model_dump()])[["temperatura", "vibracion"]]
    try:
        proba = float(modelo.predict_proba(df)[0][1])
        pred = int(proba >= 0.5)
        return {"probabilidad_evento": round(proba, 4), "prediccion": pred}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error al predecir: {e}") from e


@app.post("/monitor")
def monitor(params: MonitorParams):
    """Ejecuta Evidently y devuelve un resumen con límites y alertas por variable."""
    try:
        return _run_drift_report_and_summary(params)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e)) from e


@app.get("/report")
def report_html():
    """Sirve el último reporte HTML generado por /monitor."""
    if not REPORT_HTML.exists():
        raise HTTPException(
            status_code=404, detail="No existe reporte. Ejecuta /monitor primero."
        )
    return FileResponse(
        path=str(REPORT_HTML), media_type="text/html", filename=REPORT_HTML.name
    )
