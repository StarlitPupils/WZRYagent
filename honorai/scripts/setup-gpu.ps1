param([string]$BasePython='E:\miniconda\python.exe')
$ErrorActionPreference='Stop'
$gpuProject=Split-Path -Parent $PSScriptRoot
$environment=Join-Path $gpuProject '.venv-gpu'
$gpuPython=Join-Path $environment 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $gpuPython)) {
    & $BasePython -m venv --system-site-packages $environment
    if ($LASTEXITCODE -ne 0) { throw 'Could not create project GPU environment' }
}
& $gpuPython -c "import torch; assert torch.__version__=='2.12.0+cu130' and torch.cuda.is_available()"
if ($LASTEXITCODE -ne 0) {
    & $gpuPython -m pip install --ignore-installed --no-deps --timeout 120 --no-cache-dir 'torch==2.12.0+cu130' --index-url https://download.pytorch.org/whl/cu130
    if ($LASTEXITCODE -ne 0) { throw 'GPU PyTorch installation failed' }
}
& $gpuPython -m pip check
if ($LASTEXITCODE -ne 0) { throw 'GPU environment dependency check failed' }
& $gpuPython -c "import torch; assert torch.cuda.is_available(); x=torch.ones(16,device='cuda',requires_grad=True); x.square().sum().backward(); torch.cuda.synchronize(); print(torch.__version__, torch.cuda.get_device_name(0), 'forward/backward verified')"
if ($LASTEXITCODE -ne 0) { throw 'CUDA forward/backward check failed' }
