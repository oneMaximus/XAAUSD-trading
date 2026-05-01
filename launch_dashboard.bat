@echo off
cd /d "%~dp0"
echo Starting XAUUSD Sentiment Dashboard...
echo Open http://localhost:8501 in your browser
streamlit run sentiment_dashboard/app.py --server.port 8501
pause
