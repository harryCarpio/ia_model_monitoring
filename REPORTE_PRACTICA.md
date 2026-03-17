# Reporte de Práctica Semana 2: Monitoreo de Modelos en Producción

**Asignatura:** Inteligencia Artificial Aplicada  
**Semana:** 2 - Despliegue de Modelos en Producción  
**Grupo:** 8  
**Fecha:** Marzo 2026

---

## 1. Introducción

En un entorno de producción, los modelos de machine learning no son estáticos. Los datos que procesan cambian con el tiempo, fenómeno conocido como **data drift**, que puede degradar el rendimiento del modelo sin que el equipo de datos lo detecte. Este reporte documenta la implementación de una solución integral de monitoreo de modelos de predicción en tiempo real, integrando detección de anomalías, alertas automáticas y generación de reportes analíticos para garantizar la confiabilidad de los modelos en producción.

---

## 2. Alcance de la Práctica

La práctica tiene como objetivo implementar un sistema completo de monitoreo y detección de data drift para un modelo predictivo de anomalías en sistemas sensoriales. Los componentes específicos son:

- **Simulación de datos:** Generación de datos sintéticos que simulan operación normal y escenarios de falla en sensores (temperatura y vibración)
- **Entrenamiento del modelo:** Desarrollo de un clasificador RandomForest que identifica anomalías basado en patrones de temperatura y vibración
- **API REST de predicción:** Servicio web que permite realizar predicciones en tiempo real multiplicando las inferencias
- **Detección de data drift:** Comparación estadística entre datos de referencia (entrenamiento) y datos actuales (producción) utilizando métricas de divergencia
- **Sistema de alertas:** Implementación de límites k-sigma para detectar desviaciones significativas en las características del modelo
- **Contenerización:** Empaquetamiento de la solución en Docker para garantizar portabilidad y consistencia entre ambientes
- **Generación de reportes:** Creación automática de reportes HTML analíticos que visualizan la extensión del drift

---

## 3. Arquitectura de la Solución Planteada

### 3.1 Componentes del Sistema

```
┌─────────────────────────────────────────────────────────────────┐
│                    Sistema de Monitoreo de Modelos               │
└─────────────────────────────────────────────────────────────────┘
                                ▼
        ┌───────────────────────────────────────────────┐
        │         Docker Container (Ubuntu 22.04)       │
        │         Python 3.13 Runtime                   │
        └───────────────────────────────────────────────┘
                                ▼
    ┌─────────────────┬──────────────────┬──────────────────┐
    │                 │                  │                  │
    ▼                 ▼                  ▼                  ▼
┌─────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│  Simulator  │  │   Training   │  │   Monitoring │  │   FastAPI    │
│  (Datos)    │  │  (Modelo)    │  │   (Drift)    │  │  (Predicción)│
└─────────────┘  └──────────────┘  └──────────────┘  └──────────────┘
     │                 │                  │                  │
     ▼                 ▼                  ▼                  ▼
┌─────────────────────────────────────────────────────────────────┐
│              Artefactos Persistentes                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐         │
│  │  Datos   │  │  Modelo  │  │ Reportes │  │   Logs   │         │
│  │   CSV    │  │   PKL    │  │   HTML   │  │          │         │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘         │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 Flujo de Ejecución

1. **Fase de Generación (simulador_sensores.py)**
   - Genera 1,000 muestras de operación normal (T~70°C, V~0.5 Hz)
   - Genera 200 muestras de falla simulada (T~85°C, V~0.9 Hz)
   - Concatena datasets y exporta a `datos_sensor.csv`

2. **Fase de Entrenamiento (entrenar_modelo_base.py)**
   - Carga datos del CSV
   - Split 70% entrenamiento / 30% validación
   - Entrena RandomForestClassifier
   - Persiste modelo serializado en `models/modelo_sensores.pkl`
   - Reporta métrica de precisión en holdout

3. **Fase de Monitoreo (monitoreo_modelo.py)**
   - Define dataset de referencia (70% de datos de entrenamiento)
   - Simula datos actuales con parámetros ajustables
   - Calcula métricas de drift usando librería Evidently
   - Genera reporte HTML interactivo: `reports/reporte_drift.html`

4. **Fase de Servicio (app.py - FastAPI)**
   - Endpoint `/` - Health check
   - Endpoint `/predict` - Predicción para una muestra (temperatura, vibración)
   - Endpoint `/monitor` - Análisis de drift con batch simulado
   - Endpoint `/monitor/report` - Descarga del reporte HTML generado
   - Endpoint `/monitor/k-sigma` - Evaluación de límites estadísticos

### 3.3 Flujo de Datos en API

```
Cliente HTTP
    │
    ├─► POST /predict {temp, vib}
    │        │
    │        └─► Modelo RandomForest ──► Predicción (sano/defecto)
    │
    ├─► POST /monitor {tamaño, parámetros}
    │        │
    │        ├─► Construir dataset referencia (70% training data)
    │        ├─► Simular batch actual (normal distribution)
    │        ├─► Evidently Report (DataDriftPreset)
    │        └─► Generar reporte HTML
    │
    └─► GET /monitor/k-sigma
             │
             └─► Calcular límites estadísticos + alertas

```

---

## 4. Explicación Breve de Librerías Utilizadas

### 4.1 Stack de Data Science

| Librería | Versión | Función |
|----------|---------|---------|
| **pandas** | ≥2.0.0 | Manipulación y carga de datos estructurados. Permite leer CSV e integrar datasets heterogéneos |
| **numpy** | ≥1.24.0 | Computación numérica. Generación de datos sintéticos con distribuciones normales y operaciones matriciales |
| **scikit-learn** | ≥1.3.0 | Framework de ML. Proporciona RandomForestClassifier, train_test_split, métricas de evaluación |

### 4.2 Stack de Monitoreo

| Librería | Versión | Función |
|----------|---------|---------|
| **evidently** | ==0.4.28 | **Core de monitoreo**. Detección de data drift mediante 50+ métricas estadísticas, soporte a reportes HTML interactivos, presets automáticos |

### 4.3 Stack de API Web

| Librería | Versión | Función |
|----------|---------|---------|
| **fastapi** | ≥0.104.0 | Framework web moderno async. Rutas, validación automática, documentación interactiva Swagger |
| **uvicorn** | ≥0.24.0 | Servidor ASGI de alto rendimiento. Ejecuta aplicación FastAPI con soporte a hot-reload |
| **pydantic** | ≥2.5.0 | Validación de datos. BaseModel para schemas HTTP, casting automático, mensajes de error descriptivos |

### 4.4 Stack de Utilidades

| Librería | Versión | Función |
|----------|---------|---------|
| **joblib** | ≥1.3.0 | Serialización de modelos ML. Guarda/carga modelos pickle con compresión eficiente |
| **python-dotenv** | ≥1.0.0 | Gestión de variables de entorno desde archivo `.env` |

### 4.5 Justificación Técnica

- **Evidently 0.4.28:** Versión pinned garantiza reproducibilidad. Evita cambios disruptivos de dependencias
- **FastAPI + Uvicorn:** Arquitectura asincrónica permite manejo concurrente de predicciones sin bloqueos
- **Pydantic v2:** Validación a nivel schema, reduciendo bugs en entrada de datos
- **Scikit-learn:** Modelo interpretable y eficiente; RandomForest maneja no-linealidades inherentes a fallas sensoriales

---

## 5. Conclusiones

### 5.1 Logros Alcanzados

✅ **Sistema funcional de E2E:** Desde generación de datos hasta API operacional que sirve predicciones  
✅ **Detección automática de drift:** Evidently proporciona 50+ métricas estadísticas sin implementación manual  
✅ **API REST escalable:** Diseño modular con endpoints separados para predicción y monitoreo  
✅ **Contenerización completa:** Docker permite despliegue reproducible en cualquier entorno  
✅ **Reportería visual:** Reportes HTML interactivos para comunicación ejecutiva

### 5.2 Componentes Técnicos Robustos

- **Validación de inputs:** Pydantic garantiza solo datos válidos llegan al modelo
- **Manejo de errores:** Excepciones descriptivas (FileNotFoundError con rutas claras)
- **Reproducibilidad:** Seeds fijos (random_state=42) en simulación y entrenamiento
- **Portabilidad:** Docker encapsula todas las dependencias, elimina "funciona en mi máquina"

### 5.3 Casos de Uso en Producción

1. **Monitoreo nocturno automático:** Cron job ejecuta análisis de drift sin intervención manual
2. **Alertas operacionales:** Límites k-sigma disparan notificaciones cuando T > ref_mean + 2σ
3. **Auditoría regulatoria:** Reportes HTML proporcionan evidencia de monitoreo continuo
4. **Retroalimentación de datos:** Cuando drift > umbral, triggerea re-entrenamiento automático

### 5.4 Limitaciones y Mejoras Futuras

**Actual:**
- Monitoreo offline (batch) únicamente
- Límites k-sigma estáticos sin auto-calibración
- Sin persistencia de histórico de drift

**Mejoras sugeridas:**
- Monitoreo en línea (streaming) con ventanas deslizantes
- Algoritmos adaptivos (ADWIN, DDM) que ajusten thresholds automáticamente
- Base de datos timeseries (InfluxDB/Prometheus) para histórico
- Dashboard Grafana para visualización en vivo
- Integración MLflow para versionado de modelos

### 5.5 Reflexión Final

Esta práctica implementa un sistema de monitoreo de modelos indispensable en ambientes productivos. La combinación de Evidently para detección estadística, FastAPI para servicio web y Docker para portabilidad crea una base sólida para garantizar que los modelos en producción mantienen su confiabilidad. La arquitectura modular permite evolucionar hacia sistemas más sofisticados (streaming, multi-tenancy, auto-remediation) sin rediseño fundamental.

**Responsabilidad clave aprendida:** *No es suficiente entrenar un buen modelo; es crítico monitorearlo continuamente. Un modelo degradado en silencio es más peligroso que uno que falla ruidosamente.*

---

## Apéndices

### A. Tecnologías Stack Resumen

```
Frontend/Cliente: HTTP REST
├─ Validación: Pydantic v2
├─ Servidor: FastAPI + Uvicorn (ASGI)
│
Backend Datos:
├─ Ingesta: Pandas CSV
├─ Procesamiento: NumPy, Scikit-learn
│
Modelo ML:
├─ Algoritmo: RandomForestClassifier (sklearn)
├─ Serialización: Joblib pickle
│
Monitoreo:
├─ Drift Detection: Evidently 0.4.28
├─ Reportería: HTML + Plotly (integrado en Evidently)
│
Infraestructura:
├─ Runtime: Python 3.13
├─ Base OS: Ubuntu latest
├─ Orquestación: Docker + Docker Compose
└─ Puertos: 8000 (FastAPI)
```

### B. Comandos Principales

```bash
# Generación de datos
python src/simulador_sensores.py

# Entrenamiento del modelo
python src/entrenar_modelo_base.py

# Análisis de drift
python src/monitoreo_modelo.py

# Inicia servidor API
python src/app.py

# O con Docker
docker-compose up --build
docker-compose logs -f
```

### C. Ejemplos de Uso API

```bash
# Health check
curl http://localhost:8000/

# Predicción individual
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"temperatura": 75, "vibracion": 0.6}'

# Monitoreo de drift
curl -X POST http://localhost:8000/monitor \
  -H "Content-Type: application/json" \
  -d '{
    "size": 200,
    "temp_mean": 90,
    "temp_std": 5,
    "vib_mean": 1.0,
    "vib_std": 0.1,
    "k_sigma": 2.0
  }'

# Descarga reporte
curl http://localhost:8000/monitor/report -o reporte_drift.html
```

---

**Autor:** Grupo 8  
**Última actualización:** Marzo 2026
