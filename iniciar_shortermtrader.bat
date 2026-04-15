@echo off
cd /d "C:\Users\Martin\Downloads\shortermtrader_app"
call .venv\Scripts\activate
start http://localhost:8501
streamlit run app.py
pause