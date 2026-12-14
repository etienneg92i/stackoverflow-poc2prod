# Démo locale : lance l'API FastAPI puis l'app Streamlit branchée dessus.
#
#   powershell -ExecutionPolicy Bypass -File .\demo.ps1
#
# - API        : http://127.0.0.1:8000       (doc : http://127.0.0.1:8000/docs)
# - Streamlit  : http://localhost:8501       (s'ouvre dans le navigateur)
# Ctrl+C arrête Streamlit, puis l'API est arrêtée automatiquement.
# On passe par "python -m ..." : les .exe (uvicorn.exe, streamlit.exe) peuvent être
# bloqués par Smart App Control sous Windows.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$ApiPort = 8000
$AppPort = 8501

function Test-PortFree($port) {
    -not (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
}

foreach ($port in $ApiPort, $AppPort) {
    if (-not (Test-PortFree $port)) {
        Write-Host "Le port $port est déjà utilisé (une ancienne démo tourne peut-être)." -ForegroundColor Yellow
        Write-Host "Pour le libérer : Get-NetTCPConnection -LocalPort $port -State Listen | % { Stop-Process -Id `$_.OwningProcess -Force }"
        exit 1
    }
}

Write-Host "1/2  Démarrage de l'API (chargement de BERT, ~10-20 s)..." -ForegroundColor Cyan
$api = Start-Process python -ArgumentList "-m", "uvicorn", "src.api:app", "--port", "$ApiPort" `
    -PassThru -WindowStyle Minimized

try {
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 1
        if ($api.HasExited) { throw "L'API s'est arrêtée au démarrage (lancer 'python -m uvicorn src.api:app' pour voir l'erreur)." }
        try {
            $health = Invoke-RestMethod "http://127.0.0.1:$ApiPort/health" -TimeoutSec 2
            $ready = $true; break
        } catch { }
    }
    if (-not $ready) { throw "L'API ne répond pas après 90 s." }
    Write-Host "     API prête, modèles : $($health.models -join ', ')" -ForegroundColor Green

    Write-Host "2/2  Démarrage de Streamlit..." -ForegroundColor Cyan
    $env:API_URL = "http://127.0.0.1:$ApiPort"
    python -m streamlit run streamlit_app.py --server.port $AppPort
}
finally {
    if (-not $api.HasExited) { Stop-Process -Id $api.Id -Force }
    Write-Host "Démo arrêtée." -ForegroundColor Cyan
}
