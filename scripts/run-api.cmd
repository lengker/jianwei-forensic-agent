@echo off
cd /d E:\project\jianwei-forensic-agent
set PYTHONIOENCODING=utf-8
D:\anaconda3\python.exe -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
