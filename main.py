from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import numpy as np
import joblib
import json
import os
from collections import deque
from scipy.signal import find_peaks, welch
from scipy.stats import skew, kurtosis
from scipy.interpolate import interp1d

app = FastAPI(title="Stress Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load model files ──────────────────────────────────────────────
MODEL_DIR = os.path.dirname(__file__)
model  = joblib.load(os.path.join(MODEL_DIR, "lgbm_v11.pkl"))
scaler = joblib.load(os.path.join(MODEL_DIR, "scaler_v11.pkl"))
with open(os.path.join(MODEL_DIR, "config_v11.json")) as f:
    config = json.load(f)

THRESHOLD     = config["threshold"]
FEATURE_NAMES = config["feature_names"]
WINDOW_SEC    = config["window_sec"]

# ── Live sensor buffer (stores last 60s of readings) ──────────────
sensor_buffer = {
    "eda" : deque(maxlen=240),   # 4Hz × 60s
    "hr"  : deque(maxlen=60),    # 1Hz × 60s
    "temp": deque(maxlen=240),   # 4Hz × 60s
    "ibi" : deque(maxlen=200),   # variable
}

# ── Feature extraction (same as training) ────────────────────────
def safe_hrv(ibi_list):
    if len(ibi_list) < 4:
        return [0.] * 12
    try:
        rr = np.array([v for _, v in ibi_list]) * 1000.0
        rr = rr[(rr > 300) & (rr < 2000)]
        if len(rr) < 4: return [0.] * 12
        d = np.diff(rr)
        rmssd   = float(np.sqrt(np.mean(d**2)))
        sdnn    = float(np.std(rr))
        sdsd    = float(np.std(d))
        pnn50   = float(np.sum(np.abs(d) > 50) / max(len(d), 1) * 100)
        pnn20   = float(np.sum(np.abs(d) > 20) / max(len(d), 1) * 100)
        mean_rr = float(np.mean(rr))
        cv      = sdnn / (mean_rr + 1e-8)
        lf_hf = hf_nu = tp = 0.0
        if len(rr) >= 8:
            try:
                t_b = np.array([t for t, _ in ibi_list[1:]])
                t_b = t_b[:len(rr)]
                rr2 = rr[:len(t_b)]
                fs_i = 4.0
                t_i  = np.arange(t_b[0], t_b[-1], 1/fs_i)
                rr_i = interp1d(t_b, rr2, kind='linear',
                                bounds_error=False, fill_value='extrapolate')(t_i)
                rr_i -= rr_i.mean()
                freqs, psd = welch(rr_i, fs=fs_i, nperseg=min(len(rr_i), 64))
                lf = np.trapz(psd[(freqs>=0.04)&(freqs<0.15)], freqs[(freqs>=0.04)&(freqs<0.15)]) if np.any((freqs>=0.04)&(freqs<0.15)) else 0
                hf = np.trapz(psd[(freqs>=0.15)&(freqs<0.40)], freqs[(freqs>=0.15)&(freqs<0.40)]) if np.any((freqs>=0.15)&(freqs<0.40)) else 0
                lf_hf = float(lf / (hf + 1e-8))
                hf_nu = float(hf / (lf + hf + 1e-8))
                tp    = float(np.trapz(psd, freqs))
            except:
                pass
        return [rmssd, sdnn, sdsd, pnn50, pnn20, mean_rr, cv,
                lf_hf, hf_nu, tp, float(len(rr)), float(np.ptp(rr))]
    except:
        return [0.] * 12


def extract_features(eda, hr_unused, temp, ibi_list):
    eda  = np.array(eda,  dtype=float)
    temp = np.array(temp, dtype=float)

    def znorm(s): return (s - s.mean()) / (s.std() + 1e-8)
    eda_n  = znorm(eda)
    temp_n = znorm(temp)

    f = []
    # EDA (11)
    f += [float(np.mean(eda_n)), float(np.std(eda_n)),
          float(np.min(eda_n)), float(np.max(eda_n)),
          float(skew(eda_n)), float(kurtosis(eda_n))]
    pks, props = find_peaks(eda_n, distance=max(1, int(len(eda_n)*0.05)), prominence=0.01)
    f += [len(pks),
          float(np.mean(props['prominences'])) if len(pks) else 0.,
          float(np.sum(props['prominences']))  if len(pks) else 0.]
    d = np.diff(eda_n)
    f += [float(np.mean(np.abs(d))), float(np.std(d))]

    # HRV from IBI (12)
    f += safe_hrv(ibi_list)

    # TEMP (5)
    f += [float(np.mean(temp_n)), float(np.std(temp_n)),
          float(skew(temp_n)), float(kurtosis(temp_n)),
          float(np.polyfit(range(len(temp_n)), temp_n, 1)[0])]

    # Cross-signal (4)
    n = min(len(eda_n)//4, len(temp_n))
    if n > 4:
        eds = np.array([np.mean(eda_n[i*4:(i+1)*4]) for i in range(n)])
        ts  = temp_n[:n]
        def sc(a, b):
            c = np.corrcoef(a, b)[0, 1]
            return 0. if np.isnan(c) else float(c)
        lag = max(1, n//10)
        f += [sc(eds, ts), sc(eds[lag:], ts[lag:]),
              float(np.var(eda_n) / (np.var(temp_n) + 1e-8)),
              float(np.mean(eda_n) * np.mean(temp_n))]
    else:
        f += [0., 0., 0., 0.]

    return np.array(f, dtype=np.float32)


def predict_stress(features):
    X = scaler.transform(features.reshape(1, -1))
    prob  = float(model.predict_proba(X)[0][1])
    label = "Stress" if prob >= THRESHOLD else "Non-Stress"
    return {"label": label, "probability": round(prob, 4),
            "confidence": round(prob * 100 if prob >= THRESHOLD else (1 - prob) * 100, 1)}


# ── Advice content ────────────────────────────────────────────────
STRESS_ADVICE = {
    "dos": [
        "Take 5 deep breaths — inhale 4s, hold 4s, exhale 6s",
        "Drink a glass of cold water slowly",
        "Step outside for 5–10 minutes of fresh air",
        "Do light stretching or a short walk",
        "Write down what is bothering you",
        "Listen to calm music or nature sounds",
        "Talk to someone you trust",
        "Try progressive muscle relaxation",
    ],
    "donts": [
        "Don't drink caffeine or energy drinks right now",
        "Avoid scrolling social media",
        "Don't skip meals — low blood sugar worsens stress",
        "Avoid making big decisions while stressed",
        "Don't isolate yourself completely",
        "Avoid alcohol — it worsens anxiety long-term",
    ],
    "quick_relief": [
        "🧘 Box breathing: 4s in → 4s hold → 4s out → 4s hold",
        "🚶 Walk for 2 minutes — movement resets cortisol",
        "💧 Splash cold water on your face",
        "✍️ Write 3 things you're grateful for right now",
    ]
}

NON_STRESS_ADVICE = {
    "maintain": [
        "Keep your current routine — it's working",
        "Stay hydrated and maintain regular sleep",
        "Continue any exercise habits you have",
        "Take short breaks every 90 minutes of work",
    ],
    "prevention": [
        "Plan tomorrow's tasks tonight to reduce morning stress",
        "Limit screen time 1 hour before bed",
        "Maintain social connections — they buffer stress",
    ]
}


# ── API Routes ────────────────────────────────────────────────────
class ManualInput(BaseModel):
    eda_values:  list[float]   # 240 values (4Hz × 60s)
    temp_values: list[float]   # 240 values (4Hz × 60s)
    ibi_pairs:   list[list]    # [[time, value], ...] optional
    # Simple single-value fallback
    eda_mean:    float = None
    hr_mean:     float = None
    temp_mean:   float = None


@app.post("/predict/manual")
async def predict_manual(data: ManualInput):
    # If full arrays provided
    if len(data.eda_values) >= 20 and len(data.temp_values) >= 5:
        eda  = np.array(data.eda_values)
        temp = np.array(data.temp_values)
        ibi  = [(p[0], p[1]) for p in data.ibi_pairs] if data.ibi_pairs else []
        features = extract_features(eda, None, temp, ibi)
    else:
        # Single value input — build synthetic window
        eda_m  = data.eda_mean  or 0.5
        hr_m   = data.hr_mean   or 75.0
        temp_m = data.temp_mean or 36.5
        np.random.seed(42)
        eda  = np.random.normal(eda_m,  0.05, 240)
        temp = np.random.normal(temp_m, 0.1,  240)
        ibi  = []
        features = extract_features(eda, None, temp, ibi)

    if not np.all(np.isfinite(features)):
        features = np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    result = predict_stress(features)
    result["advice"] = STRESS_ADVICE if result["label"] == "Stress" else NON_STRESS_ADVICE
    return result


@app.post("/predict/sensor")
async def predict_from_buffer():
    if len(sensor_buffer["eda"]) < 20:
        return {"error": "Not enough data yet. Keep sensor connected."}

    eda  = list(sensor_buffer["eda"])
    temp = list(sensor_buffer["temp"]) if sensor_buffer["temp"] else [36.5]*len(eda)
    ibi  = list(sensor_buffer["ibi"])

    features = extract_features(
        np.array(eda), None, np.array(temp), ibi
    )
    if not np.all(np.isfinite(features)):
        features = np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    result = predict_stress(features)
    result["advice"] = STRESS_ADVICE if result["label"] == "Stress" else NON_STRESS_ADVICE
    result["buffer_size"] = len(sensor_buffer["eda"])
    return result


@app.websocket("/ws/sensor")
async def websocket_sensor(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            # Expected: {"eda": 0.45, "hr": 72, "temp": 36.2, "ibi": 0.83}
            t = data.get("ts", 0)

            if "eda"  in data: sensor_buffer["eda"].append(float(data["eda"]))
            if "temp" in data: sensor_buffer["temp"].append(float(data["temp"]))
            if "ibi"  in data: sensor_buffer["ibi"].append((float(t), float(data["ibi"])))

            # Predict every 10 new EDA readings
            if len(sensor_buffer["eda"]) >= 20 and len(sensor_buffer["eda"]) % 10 == 0:
                eda  = list(sensor_buffer["eda"])
                temp = list(sensor_buffer["temp"]) or [36.5]*len(eda)
                ibi  = list(sensor_buffer["ibi"])
                features = extract_features(np.array(eda), None, np.array(temp), ibi)
                if np.all(np.isfinite(features)):
                    result = predict_stress(features)
                    result["advice"] = STRESS_ADVICE if result["label"] == "Stress" else NON_STRESS_ADVICE
                    result["type"] = "prediction"
                    await websocket.send_json(result)
                else:
                    await websocket.send_json({"type": "status", "msg": "Collecting data..."})
            else:
                await websocket.send_json({
                    "type": "status",
                    "msg": f"Collecting... {len(sensor_buffer['eda'])}/20 readings"
                })

    except WebSocketDisconnect:
        pass


@app.get("/health")
async def health():
    return {"status": "ok", "model": "v11", "threshold": THRESHOLD,
            "accuracy": config.get("accuracy", "N/A")}


@app.get("/")
async def root():
    return FileResponse(os.path.join(MODEL_DIR, "static", "index.html"))


# Mount static files
static_path = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_path):
    app.mount("/static", StaticFiles(directory=static_path), name="static")
