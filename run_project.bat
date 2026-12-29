@echo off
setlocal
cd /d "%~dp0"
set "UV_HTTP_TIMEOUT=600"
set "UV_HTTP_RETRIES=8"
set "PLANT_MODELS="
set "PLANT_RESUME=1"
if exist ".venv\Scripts\python.exe" goto :venv_ready
where py >nul 2>nul
if errorlevel 1 (
  echo Python Launcher not found. Checking for uv to provision Python 3.12.
  where uv >nul 2>nul
  if errorlevel 1 goto :python_missing
  uv python install 3.12
  if errorlevel 1 goto :failed
  uv venv --python 3.12 .venv
  if errorlevel 1 goto :failed
  goto :venv_ready
)
py -3.11 -c "import sys" >nul 2>nul
if not errorlevel 1 goto :create_py311
py -3.12 -c "import sys" >nul 2>nul
if not errorlevel 1 goto :create_py312
where uv >nul 2>nul
if errorlevel 1 (
  echo Install Python 3.11 or 3.12, or install uv to provision a supported runtime.
  goto :failed
)
uv python install 3.12
if errorlevel 1 goto :failed
uv venv --python 3.12 .venv
if errorlevel 1 goto :failed
goto :venv_ready
:create_py311
py -3.11 -m venv .venv
if errorlevel 1 goto :failed
goto :venv_ready
:create_py312
py -3.12 -m venv .venv
if errorlevel 1 goto :failed
:venv_ready
call ".venv\Scripts\activate.bat"
python -c "import sys; assert sys.version_info[:2] in ((3, 11), (3, 12)), 'Use Python 3.11 or 3.12'"
if errorlevel 1 goto :failed
python -m pip --version >nul 2>nul
if errorlevel 1 python -m ensurepip --upgrade
if errorlevel 1 goto :failed
python -c "import tensorflow, keras, ai_edge_litert, streamlit, ipykernel, sklearn, matplotlib, pandas, numpy, PIL, tabulate" >nul 2>nul
if errorlevel 1 (
  where uv >nul 2>nul
  if not errorlevel 1 (
    uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
  ) else (
    python -m pip install --upgrade pip --timeout 600 --retries 8
    if errorlevel 1 goto :failed
    python -m pip install -r requirements.txt --timeout 600 --retries 8
  )
  if errorlevel 1 goto :failed
)
if /I "%~1"=="--smoke-test" goto :smoke
if /I "%~1"=="--check" goto :check
if /I "%~1"=="--fast" set "PLANT_MODELS=MobileNetV2"
if /I "%~1"=="--fast" goto :train
if /I not "%~1"=="--retrain" if exist "models\best_model.keras" if exist "models\best_model_dynamic.tflite" if exist "models\class_names.json" goto :launch
if /I "%~1"=="--retrain" set "PLANT_RESUME=0"
:train
if not exist "PlantVillage" if not exist "..\PlantVillage" (
  echo Dataset folder not found. Place PlantVillage in or beside this project folder.
  goto :failed
)
echo Training models with resumable validation checkpoints. This can take a while.
python train.py
if errorlevel 1 goto :failed
if not exist "models\best_model.keras" (
  echo Training finished without exporting models\best_model.keras.
  goto :failed
)
if not exist "models\best_model_dynamic.tflite" (
  echo Training finished without models\best_model_dynamic.tflite required for app inference.
  goto :failed
)
if not exist "models\class_names.json" (
  echo Training finished without exporting models\class_names.json.
  goto :failed
)
goto :launch
:check
echo Verifying Python dependencies, model artifacts, and project tests.
python -m unittest discover -s tests -v
if errorlevel 1 goto :failed
if not exist "models\best_model_dynamic.tflite" (
  echo The LiteRT model required by the diagnosis page is missing.
  goto :failed
)
if not exist "models\class_names.json" (
  echo The class-name mapping is missing.
  goto :failed
)
echo Launcher verification passed. Run run_project.bat to start Leaf Lens.
exit /b 0
:smoke
set "PLANT_QUICK_MODE=1"
set "PLANT_MODEL_DIR=outputs\quick_test\models"
set "PLANT_RESULTS_DIR=outputs\quick_test"
echo Running a quick smoke test with a small sample from each class.
python train.py
if errorlevel 1 goto :failed
if not exist "outputs\quick_test\models\best_model.keras" (
  echo Smoke test did not export a model.
  goto :failed
)
if not exist "outputs\quick_test\models\class_names.json" (
  echo Smoke test did not export class labels.
  goto :failed
)
:launch
echo Starting the Streamlit app. Close this window to stop it.
python -m streamlit run app.py
if errorlevel 1 goto :failed
exit /b 0
:failed
echo Setup or launch failed. Review the error above.
pause
exit /b 1
:python_missing
echo Install Python 3.11 or 3.12, or install uv to provision a supported runtime.
goto :failed
