# Differential privacy experiments: FedAvg, unequal split, seed 1, 10 rounds
# Clip value C = 1.0 (typical update size measured on 23 Nov)
# Noise multiplier z = 0.003, 0.01, 0.03, 0.1 (between 0.001 = fine and 0.5 = broken; 30 Nov)
Set-Location "C:\Users\folaj\OneDrive\Desktop\research fed\Glaucoma_FL_Project"
. .\.venv-fl\Scripts\Activate.ps1
$ErrorActionPreference = "Continue"

$noises = @("0.003", "0.01", "0.03", "0.1")
foreach ($z in $noises) {
  Write-Host "===== DP run: clip=1.0 noise=$z ($(Get-Date -Format HH:mm)) =====" -ForegroundColor Cyan
  flwr run quickstart-pytorch --stream --federation-config="num-supernodes=3" --run-config="seed=1 num-server-rounds=10 dp-clip=1.0 dp-noise=$z"
}
Write-Host "===== ALL DP RUNS DONE ($(Get-Date -Format HH:mm)) =====" -ForegroundColor Green
