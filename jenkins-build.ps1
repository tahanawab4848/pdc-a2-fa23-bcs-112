$ErrorActionPreference = "Stop"
$batch = git diff --name-only HEAD~1 HEAD -- data/ | Select-Object -First 1
if (-not $batch) { Write-Host "No new batch file; stopping successfully."; exit 0 }
Write-Host "Batch detected: $batch"
Write-Host "Upload the batch with kaggle datasets version, then run kaggle kernels push -p kaggle/."
Write-Host "Poll kaggle kernels status, download model.pt and metrics.json, compare accuracy, and deploy only on improvement."
