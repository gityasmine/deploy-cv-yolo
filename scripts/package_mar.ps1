# Variante Windows (locale) : .\scripts\package_mar.ps1 v1
param([string]$Version = "dev")
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if ($Version -eq "dev") { $Weights = Join-Path $Root "models\weights\best.pt" }
else { $Weights = Join-Path $Root "models\releases\$Version\best.pt" }
$Out = Join-Path $Root "serving\torchserve\archives\$Version"
if (!(Test-Path $Weights)) { Write-Host "ERREUR : poids introuvables : $Weights"; exit 1 }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
torch-model-archiver --model-name yolo --version $Version `
  --handler (Join-Path $Root "serving\torchserve\yolo_handler.py") `
  --extra-files $Weights --export-path $Out --force
Write-Host "OK : $Out\yolo.mar"
