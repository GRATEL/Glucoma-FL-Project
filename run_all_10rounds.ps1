Set-Location "C:\Users\folaj\OneDrive\Desktop\research fed\Glaucoma_FL_Project"
. .\.venv-fl\Scripts\Activate.ps1
$ErrorActionPreference = "Continue"

$runs = @(
  "balanced=true seed=2",
  "balanced=true seed=3",
  "balanced=true proximal-mu=0.1 seed=1",
  "balanced=true proximal-mu=0.1 seed=2",
  "balanced=true proximal-mu=0.1 seed=3",
  "seed=1",
  "seed=2",
  "seed=3",
  "proximal-mu=0.1 seed=1",
  "proximal-mu=0.1 seed=2",
  "proximal-mu=0.1 seed=3"
)
foreach ($r in $runs) {
  Write-Host "===== Starting: $r ($(Get-Date -Format HH:mm)) =====" -ForegroundColor Cyan
  flwr run quickstart-pytorch --stream --federation-config="num-supernodes=3" --run-config="$r num-server-rounds=10"
}
foreach ($s in 1,2,3) {
  Write-Host "===== Centralized seed $s ($(Get-Date -Format HH:mm)) =====" -ForegroundColor Cyan
  python src\train_centralized.py --epochs 10 --seed $s
}
Write-Host "===== ALL DONE ($(Get-Date -Format HH:mm)) =====" -ForegroundColor Green
