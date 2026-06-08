# QuantaHealth — Windows PowerShell quickstart
# Usage: .\quickstart.ps1 [step]
# Steps: install | data | train | api | dashboard | mlflow | test | all

param([string]$Step = "help")

function Show-Help {
    Write-Host "QuantaHealth — Windows quickstart" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "  .\quickstart.ps1 install     Install pip dependencies"
    Write-Host "  .\quickstart.ps1 data        Run data preparation pipeline"
    Write-Host "  .\quickstart.ps1 train       Train both classical and hybrid models"
    Write-Host "  .\quickstart.ps1 api         Start FastAPI server (http://localhost:8000)"
    Write-Host "  .\quickstart.ps1 dashboard   Start Streamlit dashboard (http://localhost:8501)"
    Write-Host "  .\quickstart.ps1 mlflow      Start MLflow UI (http://localhost:5000)"
    Write-Host "  .\quickstart.ps1 test        Run pytest"
    Write-Host "  .\quickstart.ps1 all         Run data -> train -> test in sequence"
    Write-Host ""
    Write-Host "Make sure your conda env 'quantahealth' is activated first:" -ForegroundColor Yellow
    Write-Host "  mamba activate quantahealth"
}

switch ($Step.ToLower()) {
    "install"   { pip install -r requirements.txt }
    "data"      { python -m src.data.prepare }
    "train"     {
        python -m src.models.train --model classical
        python -m src.models.train --model hybrid
    }
    "api"       { uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000 }
    "dashboard" { streamlit run src/dashboard/app.py }
    "mlflow"    { mlflow ui --port 5000 }
    "test"      { pytest tests/ -v }
    "all"       {
        python -m src.data.prepare
        python -m src.models.train --model classical
        python -m src.models.train --model hybrid
        pytest tests/ -v
    }
    default     { Show-Help }
}