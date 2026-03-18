# StressLens — Deployment Guide

## Files needed
```
stress_app/
├── main.py               ← FastAPI backend
├── requirements.txt      ← Python dependencies
├── render.yaml           ← Render.com config
├── lgbm_v11.pkl          ← YOUR MODEL (copy from Kaggle)
├── scaler_v11.pkl        ← YOUR SCALER (copy from Kaggle)
├── config_v11.json       ← YOUR CONFIG (copy from Kaggle)
└── static/
    └── index.html        ← Website frontend
```

## Step 1 — Copy your model files
Copy these 3 files from Kaggle output into the stress_app/ folder:
- lgbm_v11.pkl
- scaler_v11.pkl
- config_v11.json

## Step 2 — Test locally
```bash
pip install -r requirements.txt
uvicorn main:app --reload
# Open http://localhost:8000
```

## Step 3 — Deploy to Render (free)
1. Push this folder to a GitHub repo
2. Go to https://render.com → New → Web Service
3. Connect your GitHub repo
4. Render auto-detects render.yaml and deploys
5. Your site will be live at https://stresslens.onrender.com

## Step 4 — Deploy to Hugging Face Spaces (alternative)
1. Create new Space → SDK: Gradio or Static
2. Upload all files
3. Add app.py that imports main.py

## ESP32 WebSocket format
Your ESP32 should send JSON every second:
```json
{"ts": 1720000000, "eda": 0.45, "hr": 72, "temp": 36.2, "ibi": 0.83}
```

## API Endpoints
- GET  /          → Website
- POST /predict/manual  → Single prediction from slider values
- POST /predict/sensor  → Predict from buffered sensor data
- WS   /ws/sensor       → Live WebSocket stream
- GET  /health          → Model status
