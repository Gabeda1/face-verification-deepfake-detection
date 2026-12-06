@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3 -m venv .venv || goto :failed
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :failed
if exist "..\work\sig\model.safetensors" set "SIGLIP_DIR=%~dp0..\work\sig"
if exist "..\work\portrait\model_quint8.onnx" set "PORTRAIT_ONNX=%~dp0..\work\portrait\model_quint8.onnx"
if exist "..\work\torch\checkpoints\20180402-114759-vggface2.pt" set "TORCH_HOME=%~dp0..\work\torch"
".venv\Scripts\python.exe" -m streamlit run app.py --server.address localhost
exit /b
:failed
echo Setup failed. Check the message above and the supported Python version in README.md.
pause
