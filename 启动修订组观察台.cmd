@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
py -3 lab.py --revised-series
if errorlevel 1 pause
