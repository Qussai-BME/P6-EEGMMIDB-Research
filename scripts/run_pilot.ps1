[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$MyoSimDir,
    [Parameter(Mandatory = $true)][string]$EegmmidbDir,
    [Parameter(Mandatory = $true)][string]$OutputDir
)

$ErrorActionPreference = 'Stop'
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$PythonExe = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
$ExpectedMyoCommit = '67ee74e3230b068b5db760efa15da3669e315eb3'

Push-Location $ProjectRoot
try {
    if (-not (Test-Path $PythonExe -PathType Leaf)) {
        throw "Project virtual environment is missing: $PythonExe. Follow WINDOWS_VSCODE_SETUP_AR.md first."
    }

    $pythonVersion = (& $PythonExe -c "import platform; print(platform.python_version())").Trim()
    if ($LASTEXITCODE -ne 0 -or $pythonVersion -ne '3.12.3') {
        throw "Expected the project .venv to use Python 3.12.3; found '$pythonVersion'. Recreate .venv with the exact interpreter and reinstall requirements."
    }

    $MyoPath = (Resolve-Path $MyoSimDir).Path
    $DataPath = (Resolve-Path $EegmmidbDir).Path
    $RunPath = [System.IO.Path]::GetFullPath($OutputDir)

    # Refuse unsafe output placement: outputs must not be written into either input tree.
    $separator = [System.IO.Path]::DirectorySeparatorChar
    $myoPrefix = if ($MyoPath.EndsWith($separator)) { $MyoPath } else { $MyoPath + $separator }
    $dataPrefix = if ($DataPath.EndsWith($separator)) { $DataPath } else { $DataPath + $separator }
    $runPrefix = if ($RunPath.EndsWith($separator)) { $RunPath } else { $RunPath + $separator }
    $projectPrefix = if ($ProjectRoot.EndsWith($separator)) { $ProjectRoot } else { $ProjectRoot + $separator }
    $overlapsMyo = $RunPath.Equals($MyoPath, [System.StringComparison]::OrdinalIgnoreCase) -or
        $RunPath.StartsWith($myoPrefix, [System.StringComparison]::OrdinalIgnoreCase) -or
        $MyoPath.StartsWith($runPrefix, [System.StringComparison]::OrdinalIgnoreCase)
    $overlapsData = $RunPath.Equals($DataPath, [System.StringComparison]::OrdinalIgnoreCase) -or
        $RunPath.StartsWith($dataPrefix, [System.StringComparison]::OrdinalIgnoreCase) -or
        $DataPath.StartsWith($runPrefix, [System.StringComparison]::OrdinalIgnoreCase)
    $overlapsProject = $RunPath.Equals($ProjectRoot, [System.StringComparison]::OrdinalIgnoreCase) -or
        $RunPath.StartsWith($projectPrefix, [System.StringComparison]::OrdinalIgnoreCase) -or
        $ProjectRoot.StartsWith($runPrefix, [System.StringComparison]::OrdinalIgnoreCase)
    if ($overlapsMyo -or $overlapsData -or $overlapsProject) {
        throw 'OutputDir must be a separate sibling/peer location, not nested inside or above the project, MyoSim repository, or EEGMMIDB data directory.'
    }
    if ((Test-Path $RunPath) -and (Get-ChildItem -LiteralPath $RunPath -Force | Select-Object -First 1)) {
        throw "OutputDir already contains files. Use a new RUN_ID directory: $RunPath"
    }

    # Verify the pinned MyoSim source before creating any experiment output.
    $myoHead = (& git -C $MyoPath rev-parse HEAD).Trim()
    if ($LASTEXITCODE -ne 0 -or $myoHead -ne $ExpectedMyoCommit) {
        throw "Wrong MyoSim commit. Expected $ExpectedMyoCommit; found '$myoHead'."
    }
    $myoStatus = & git -C $MyoPath status --porcelain --untracked-files=all
    if ($LASTEXITCODE -ne 0 -or -not [string]::IsNullOrWhiteSpace(($myoStatus -join "`n"))) {
        throw 'MyoSim working tree is not clean. Remove/commit all modifications and untracked files before running.'
    }

    # Check the 30 EDFs needed by this 10-subject pilot before the preflight creates RUN_ID files.
    $missing = @()
    for ($sid = 1; $sid -le 10; $sid++) {
        $subject = 'S{0:D3}' -f $sid
        foreach ($run in @('R04', 'R08', 'R12')) {
            $filename = "$subject$run.edf"
            $found = Get-ChildItem -LiteralPath $DataPath -Filter $filename -File -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
            if (-not $found) { $missing += $filename }
        }
    }
    if ($missing.Count -gt 0) {
        throw "Pilot EDF files are missing: $($missing -join ', '). Check that EegmmidbDir points to the extracted EEGMMIDB 1.0.0 files folder."
    }

    # Ensure all direct Python and MyoSim imports needed by the runner work before preflight.
    $env:MYOSIM_DIR = $MyoPath
    $env:EEGMMIDB_DIR = $DataPath
    $env:C2_OUT = $RunPath
    $env:PYTHONPATH = (Join-Path $MyoPath 'src') + $(if ($env:PYTHONPATH) { ';' + $env:PYTHONPATH } else { '' })

    & $PythonExe -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Python dependency check failed. Repair the .venv before running.' }
    & $PythonExe -c "import numpy, scipy, pandas, sklearn, mne, pyriemann, mujoco, imageio, PIL; from myosim.core.config import load_config; from myosim.experiments.task_runner import PickPlaceExperimentRunner; from myosim.signals.replay import CsvIntentReplay; print('P6 imports: OK')"
    if ($LASTEXITCODE -ne 0) { throw 'A required Python or MyoSim import failed. Check requirements and the MYOSIM_DIR path.' }

    Write-Host 'Starting P6 smoke preflight...' -ForegroundColor Cyan
    & $PythonExe p6/c2_episode/scripts/run_preflight.py --profile smoke --output-dir $RunPath
    if ($LASTEXITCODE -ne 0) { throw "Preflight failed. Preserve this RUN_ID and inspect $RunPath\results\PREFLIGHT.json or STOP_REPORT.md. Use a new RUN_ID for another attempt." }

    Write-Host 'Training and validating the 10-subject decoder pilot...' -ForegroundColor Cyan
    & $PythonExe p6/c2_episode/scripts/run_wp5.py --data-dir $DataPath --output-dir $RunPath --subjects S001-S010 --allow-smoke-preflight --decode-only
    if ($LASTEXITCODE -ne 0) { throw 'Decoder pilot failed. Preserve the RUN_ID and inspect WP5_STATUS.json and logs.' }
    & $PythonExe scripts/validate_wp5_outputs.py --run-dir $RunPath --allow-partial
    if ($LASTEXITCODE -ne 0) { throw 'Partial decoder-output validation failed. Do not continue to R1.' }

    Write-Host 'Running 20 interleaved R1 integration episodes...' -ForegroundColor Cyan
    & $PythonExe p6/c2_episode/scripts/run_wp5.py --data-dir $DataPath --output-dir $RunPath --subjects S001-S010 --allow-smoke-preflight --max-new-episodes 20
    if ($LASTEXITCODE -ne 0) { throw '20-episode R1 integration pilot failed. Preserve the RUN_ID and inspect logs.' }
    & $PythonExe scripts/validate_wp5_outputs.py --run-dir $RunPath --allow-partial
    if ($LASTEXITCODE -ne 0) { throw 'Partial R1-output validation failed. Do not start the full cohort.' }

    Write-Host "Pilot completed. Review outputs at: $RunPath" -ForegroundColor Green
}
finally {
    Pop-Location
}
