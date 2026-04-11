@echo off
title Companion — Interface web
cd /d "%~dp0"

if not exist "companion-venv\Scripts\activate.bat" (
  echo Creez d'abord le venv avec lancer_companion.bat
  pause
  exit /b 1
)

call companion-venv\Scripts\activate.bat

if not exist "ontology\companion.owl" (
  echo Generation ontologie...
  python 04_build_ontology.py
)

echo.
echo  Interface : profils + terminal pipeline + editeur BT
echo  http://127.0.0.1:8765/
echo.

python companion_web_app.py %*
pause
