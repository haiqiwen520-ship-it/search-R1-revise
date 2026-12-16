# Dot-source this file in every new PowerShell terminal before project commands:
# . .\scripts\use_d_drive.ps1
# Only the current process and its child processes receive these variables.

$traceCreditProject = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
if ([System.IO.Path]::GetPathRoot($traceCreditProject) -ine 'D:\') {
    throw 'This workspace is configured for D-drive storage. Place it on D: first.'
}
$traceCreditRuntime = Join-Path $traceCreditProject '.runtime'
$traceCreditPaths = [ordered]@{
    TEMP = 'tmp'
    TMP = 'tmp'
    TMPDIR = 'tmp'
    PIP_CACHE_DIR = 'cache\pip'
    UV_CACHE_DIR = 'cache\uv'
    XDG_CACHE_HOME = 'cache\xdg'
    HF_HOME = 'cache\huggingface'
    HF_HUB_CACHE = 'cache\huggingface\hub'
    HF_DATASETS_CACHE = 'cache\huggingface\datasets'
    HF_ASSETS_CACHE = 'cache\huggingface\assets'
    HF_XET_CACHE = 'cache\huggingface\xet'
    TORCH_HOME = 'cache\torch'
    TORCH_EXTENSIONS_DIR = 'cache\torch-extensions'
    TORCHINDUCTOR_CACHE_DIR = 'cache\torch-inductor'
    TRITON_CACHE_DIR = 'cache\triton'
    NUMBA_CACHE_DIR = 'cache\numba'
    CUDA_CACHE_PATH = 'cache\cuda'
    MPLCONFIGDIR = 'cache\matplotlib'
    PYTHONPYCACHEPREFIX = 'cache\pycache'
    PYTHONUSERBASE = 'python-user'
    CONDA_ENVS_PATH = 'conda\envs'
    CONDA_PKGS_DIRS = 'conda\pkgs'
    JUPYTER_CONFIG_DIR = 'jupyter\config'
    JUPYTER_DATA_DIR = 'jupyter\data'
    JUPYTER_RUNTIME_DIR = 'jupyter\runtime'
    IPYTHONDIR = 'jupyter\ipython'
    RAY_TMPDIR = 'ray'
    WANDB_DIR = 'logs\wandb'
    WANDB_CACHE_DIR = 'cache\wandb'
    WANDB_CONFIG_DIR = 'config\wandb'
    WANDB_DATA_DIR = 'logs\wandb-data'
}
foreach ($traceCreditEntry in $traceCreditPaths.GetEnumerator()) {
    $traceCreditPath = Join-Path $traceCreditRuntime $traceCreditEntry.Value
    if (-not (Test-Path -LiteralPath $traceCreditPath)) {
        New-Item -ItemType Directory -Path $traceCreditPath -Force -ErrorAction Stop | Out-Null
    }
    [Environment]::SetEnvironmentVariable($traceCreditEntry.Key, $traceCreditPath, 'Process')
}
# Prevent an inherited legacy Transformers setting from pointing at another disk.
[Environment]::SetEnvironmentVariable('TRANSFORMERS_CACHE', (Join-Path $traceCreditRuntime 'cache\huggingface\hub'), 'Process')
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:TRACE_CREDIT_RUNTIME = $traceCreditRuntime
Write-Output "TraceCredit project storage: $traceCreditRuntime"
Write-Output 'Temporary files, package/model caches and project logs now use D: in this terminal.'
