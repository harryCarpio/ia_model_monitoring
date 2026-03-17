"""Model monitoring and data drift detection.

Monitors the trained model for data drift by comparing reference data from training
with current data from production, generating a drift report using Evidently.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

root = Path(__file__).resolve().parents[1]
df = pd.read_csv(root / "data" / "datos_sensor.csv")

# Referencia: el mismo split que en entrenamiento para simplificar
ref = df.sample(frac=0.7, random_state=42)[['temperatura', 'vibracion']]
# Simulación de un "nuevo batch" con valores desplazados (deriva)
curr = pd.DataFrame({
    'temperatura': np.random.normal(loc=90, scale=5, size=200),
    'vibracion': np.random.normal(loc=1.0, scale=0.1, size=200)
})

report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=ref, current_data=curr)

(root / "reports").mkdir(parents=True, exist_ok=True)
out_html = root / "reports" / "reporte_drift.html"
report.save_html(str(out_html))
print(f"OK -> {out_html}")
