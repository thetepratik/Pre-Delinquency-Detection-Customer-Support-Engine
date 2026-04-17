#!/bin/bash
# EarlyAssist — One-command startup
echo "🏦 Starting Barclays EarlyAssist..."

# Train models if not already trained
if [ ! -f "models/xgb_model.pkl" ]; then
  echo "🤖 Training models (first run)..."
  python -m models.train_models
fi

# Start API in background
echo "🌐 Starting API on http://localhost:8000"
uvicorn api.main:app --host 0.0.0.0 --port 8000 &
API_PID=$!

# Start dashboard
echo "🖥️  Starting Dashboard on http://localhost:8501"
streamlit run dashboard/app.py --server.port 8501

# Cleanup on exit
kill $API_PID 2>/dev/null
