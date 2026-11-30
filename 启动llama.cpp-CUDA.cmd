@echo off
chcp 65001 >nul
setlocal
set "LLAMA_EXE=C:\AI\cuda\llama-server.exe"
set "GEMMA_GGUF=%USERPROFILE%\.ollama\models\blobs\sha256-bb722270d54346adc198f213851dbe0207e87c3ecf2a0aff4d92262726215391"
if not exist "%LLAMA_EXE%" (
  echo 未找到 CUDA 版 llama-server.exe
  exit /b 1
)
if not exist "%GEMMA_GGUF%" (
  echo 未找到 Gemma 4 12B GGUF 权重
  exit /b 1
)
"%LLAMA_EXE%" -m "%GEMMA_GGUF%" --alias gemma4:12b --host 127.0.0.1 --port 8080 --ctx-size 8192 --n-gpu-layers 99 --parallel 1 --flash-attn auto --reasoning on --temp 0.6 --top-k 64 --top-p 0.95 --n-predict 2048
exit /b %errorlevel%
