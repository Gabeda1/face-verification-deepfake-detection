@echo off
setlocal
cd /d "%~dp0"
set "OLD=%USERPROFILE%\Documents\Codex\2026-11-21\new-chat"
set "PY=%OLD%\face-project\.venv\Scripts\python.exe"
if not exist "%PY%" goto install
if not exist "%OLD%\work\sig\model.safetensors" goto install
if not exist "%OLD%\work\portrait\model_quint8.onnx" goto install
set "TORCH_HOME=%OLD%\work\torch"
set "SIGLIP_DIR=%OLD%\work\sig"
set "PORTRAIT_ONNX=%OLD%\work\portrait\model_quint8.onnx"
goto run
:install
if not exist ".venv\Scripts\python.exe" (
  py -3.11 -m venv .venv || py -3.12 -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install -r requirements.txt || goto fail
:run
set "HF_HOME=%CD%\.cache"
"%PY%" -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 goto fail
exit /b
:fail
echo Check README.md and the error above.
pause
