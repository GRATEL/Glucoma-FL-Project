# DP repeat runs: FedAvg, unequal split, 10 rounds, clip C = 1.0
# Seeds 2 and 3 for noise z = 0 (clip only), 0.003, 0.01, 0.03 (seed 1 done 28-30 Nov)
Set-Location "C:\Users\folaj\OneDrive\Desktop\research fed\Glaucoma_FL_Project"
. .\.venv-fl\Scripts\Activate.ps1
$ErrorActionPreference = "Continue"

$seeds = @("2", "3")
$noises = @("0.0", "0.003", "0.01", "0.03")
foreach ($s in $seeds) {
  foreach ($z in $noises) {
    Start-Sleep -Seconds 30   # give the previous SuperLink time to shut down
    Write-Host "===== DP run: seed=$s clip=1.0 noise=$z ($(Get-Date -Format HH:mm)) =====" -ForegroundColor Cyan
    flwr run quickstart-pytorch --stream --federation-config="num-supernodes=3" --run-config="seed=$s num-server-rounds=10 dp-clip=1.0 dp-noise=$z"
  }
}
Write-Host "===== ALL DP SEED RUNS DONE ($(Get-Date -Format HH:mm)) =====" -ForegroundColor Green
