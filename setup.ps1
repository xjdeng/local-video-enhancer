<#
.SYNOPSIS
Create an isolated Python 3.12 environment and install the local video enhancer.
.EXAMPLE
.\setup.ps1 -BasePython python -RifeWeights "C:\models\rife-v4.25\flownet.pkl"
#>
param(
    [string]$BasePython = 'python',
    [string]$RifeWeights,
    [string]$RifeSource
)
$ErrorActionPreference = 'Stop'
function Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed: $Executable $Arguments" }
}
$WeightsDestination = Join-Path $PSScriptRoot 'vendor\practical-rife\train_log\flownet.pkl'
if (!$RifeWeights -and $RifeSource) { $RifeWeights = Join-Path $RifeSource 'train_log\flownet.pkl' }
if (!$RifeWeights -and (Test-Path -LiteralPath $WeightsDestination)) { $RifeWeights = $WeightsDestination }
if (!$RifeWeights -or !(Test-Path -LiteralPath $RifeWeights -PathType Leaf)) {
    throw 'Pass -RifeWeights with a trusted Practical-RIFE 4.25 flownet.pkl checkpoint. Model weights are not distributed in Git.'
}
$ResolvedWeights = (Resolve-Path -LiteralPath $RifeWeights).Path
$WorkerPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $WorkerPython)) {
    $ResolvedBase = (Get-Command $BasePython -ErrorAction Stop).Source
    Checked $ResolvedBase @('-c', 'import sys; assert sys.version_info[:2] == (3,12), "Python 3.12 required; pass -BasePython with its executable"')
    Checked $ResolvedBase @('-m','venv',(Join-Path $PSScriptRoot '.venv'))
}
Set-Location $PSScriptRoot
Checked $WorkerPython @('-c', 'import sys; assert sys.version_info[:2] == (3,12), "Project environment must use Python 3.12"')
Checked $WorkerPython @('-m','pip','install','torch==2.7.1','--index-url','https://download.pytorch.org/whl/cu128')
Checked $WorkerPython @('-m','pip','install','nvidia-vfx==0.2.0.0','--index-url','https://pypi.nvidia.com')
Checked $WorkerPython @('-m','pip','install','av==19.0.1','numpy==2.5.4','pillow==12.3.0','setuptools>=68')
New-Item -ItemType Directory -Force (Split-Path $WeightsDestination) | Out-Null
if ($ResolvedWeights -ne $WeightsDestination) { Copy-Item -LiteralPath $ResolvedWeights -Destination $WeightsDestination }
Checked $WorkerPython @('-m','pip','install','-e','.','--no-build-isolation')
Checked $WorkerPython @('-m','unittest','discover','-s','tests','-v')
Write-Output 'Ready: .\scripts\enhancer.cmd INPUT --dry-run'
