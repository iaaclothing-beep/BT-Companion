@echo off
REM ============================================================
REM Installation Windows — bt-companion-pi
REM Exécuter dans PowerShell en tant qu'administrateur
REM ============================================================

echo === [1/4] Création du venv ===
python -m venv companion-venv
call companion-venv\Scripts\activate

echo === [2/4] Installation dépendances Python ===
pip install --upgrade pip
pip install vosk spacy sounddevice owlready2 piper-tts playsound python-dateutil

echo === [3/4] Modèle SpaCy français ===
python -m spacy download fr_core_news_sm

echo === [4/4] Création dossiers ===
mkdir models\vosk
mkdir models\piper-voices
mkdir ontology
mkdir bt
mkdir logs

echo.
echo === Installation terminée ===
echo.
echo Étapes manuelles restantes :
echo 1. Télécharger le modèle Vosk français :
echo    https://alphacephei.com/vosk/models/vosk-model-small-fr-0.22.zip
echo    Extraire dans : models\vosk\
echo.
echo 2. Télécharger la voix Piper française :
echo    https://huggingface.co/rhasspy/piper-voices/resolve/main/fr/fr_FR/siwis/medium/fr_FR-siwis-medium.onnx
echo    https://huggingface.co/rhasspy/piper-voices/resolve/main/fr/fr_FR/siwis/medium/fr_FR-siwis-medium.onnx.json
echo    Placer dans : models\piper-voices\
echo.
echo 3. Générer l'ontologie :
echo    python 04_build_ontology.py
echo.
echo 4. Lancer le pipeline en mode texte :
echo    python 05_pipeline_windows_mac.py --text
echo    Avec synthèse vocale Piper en plus :
echo    python 05_pipeline_windows_mac.py --text --voice
echo.
pause
