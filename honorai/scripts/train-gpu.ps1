param(
    [ValidateSet('native','balanced','mappo')][string]$Mode='native',
    [string[]]$Source=@(),
    [string]$DataCache='',
    [Parameter(Mandatory=$true)][string]$Output,
    [int]$Epochs=12,
    [string]$Config='configs/train.json'
)
$ErrorActionPreference='Stop'
$trainingRoot=Split-Path -Parent $PSScriptRoot
$gpuPython=Join-Path $trainingRoot '.venv-gpu\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $gpuPython)) { throw 'GPU environment missing; see docs/GPU_TRAINING_20261019.md' }
Push-Location -LiteralPath $trainingRoot
try {
    & $gpuPython -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torch.cuda.get_device_name(0))"
    if ($LASTEXITCODE -ne 0) { throw 'GPU runtime verification failed' }
    if ($Mode -eq 'balanced') {
        if ((-not $DataCache) -or ($Source.Count -gt 0)) { throw 'Balanced evaluation requires a verified data cache' }
        & $gpuPython -X utf8 -m hok_ai.bot_candidate_eval --data-cache $DataCache --output $Output --epochs $Epochs --device cuda
    } elseif ($Mode -eq 'native') {
        if (($Source.Count -eq 0) -and (-not $DataCache)) { throw 'Native training requires sources or a verified data cache' }
        if (($Source.Count -gt 0) -and $DataCache) { throw 'Choose sources or data cache' }
        $trainingArgs=@('-X','utf8','-m','hok_ai.bot_reward_training','--output',$Output,'--epochs',[string]$Epochs,'--device','cuda')
        foreach ($archive in $Source) { $trainingArgs+=@('--source',$archive) }
        if ($DataCache) { $trainingArgs+=@('--data-cache',$DataCache) }
        & $gpuPython @trainingArgs
    } else {
        & $gpuPython -X utf8 -m hok_ai train --config $Config --device cuda --output $Output
    }
    if ($LASTEXITCODE -ne 0) { throw 'GPU training failed' }
} finally { Pop-Location }
