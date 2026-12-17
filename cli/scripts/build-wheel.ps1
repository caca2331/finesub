[CmdletBinding()]
param(
    [string]$OutputDirectory = "",
    [string]$Version = "",
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $Version) {
    $Version = (
        Get-Content -LiteralPath (Join-Path $RepoRoot "VERSION") -Raw
    ).Trim()
}
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $RepoRoot "dist\cli"
}
$OutputDirectory = [System.IO.Path]::GetFullPath($OutputDirectory)
$Stage = Join-Path $OutputDirectory ".wheel-stage"

if (Test-Path -LiteralPath $Stage) {
    Remove-Item -LiteralPath $Stage -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $Stage | Out-Null

function Copy-PythonTree {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination
    )

    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    foreach ($Item in Get-ChildItem -LiteralPath $Source) {
        if ($Item.PSIsContainer) {
            if (
                $Item.Name -eq "__pycache__" -or
                $Item.Name -eq "tests" -or
                $Item.Name.StartsWith(".")
            ) {
                continue
            }
            Copy-PythonTree `
                -Source $Item.FullName `
                -Destination (Join-Path $Destination $Item.Name)
        }
        elseif ($Item.Extension -ne ".pyc") {
            Copy-Item `
                -LiteralPath $Item.FullName `
                -Destination $Destination `
                -Force
        }
    }
}

# The shell package itself.
foreach ($ProjectFile in @("pyproject.toml", "MANIFEST.in", "README.md")) {
    Copy-Item `
        -LiteralPath (Join-Path $RepoRoot "cli\$ProjectFile") `
        -Destination $Stage `
        -Force
}
# The README is the long description PyPI renders at pypi.org, where a relative
# link (`../docs/...`, `install.ps1`) points nowhere. The staged copy links into
# the public repository instead; the tracked file keeps relative links, which
# work on GitHub and in a checkout. The links point at `main` on purpose: an old
# release's page then shows the current manual, which is what a reader wants.
# The wheel check below fails the build if a relative link survives, or if a
# rewritten one names a file the repository does not have (a target the rewrite
# does not understand, such as `](<../a>)`, ends up there). Both cover inline
# links (`](...)`) only: a reference-style link (`[x]: ../a`) or an HTML
# `<a href>` would pass unnoticed, so write the README's links inline. An image
# (`![..](..)`) would become a blob page and render broken: link it by raw URL.
$PublicBlob = "https://github.com/caca2331/finesub/blob/main/"
$StagedReadme = Join-Path $Stage "README.md"
$ReadmeText = [System.IO.File]::ReadAllText($StagedReadme)
$ReadmeText = [regex]::Replace($ReadmeText, '\]\(\.\./', "]($PublicBlob")
$ReadmeText = [regex]::Replace($ReadmeText, '\]\((?!https?://|#|mailto:)', "](${PublicBlob}cli/")
[System.IO.File]::WriteAllText($StagedReadme, $ReadmeText)
# License comes from the repository root so the wheel carries it (PEP 639).
Copy-Item `
    -LiteralPath (Join-Path $RepoRoot "LICENSE") `
    -Destination $Stage `
    -Force
# WriteAllText writes UTF-8 without BOM under both Windows PowerShell 5.1
# (the CI default, whose Set-Content lacks utf8NoBOM) and pwsh 7.
[System.IO.File]::WriteAllText((Join-Path $Stage "VERSION"), $Version)
Copy-PythonTree `
    -Source (Join-Path $RepoRoot "cli\src\finesub_cli") `
    -Destination (Join-Path $Stage "src\finesub_cli")

# Vendored pipeline sources: what PYTHONPATH points at inside the managed
# runtime. Kept under _vendor (not site-packages importable from the shell's
# venv) so the shell's own third-party packages can never shadow the
# lock-pinned versions in the runtime.
$Vendor = Join-Path $Stage "src\finesub_cli\_vendor"
foreach ($Package in @("finesub", "finesub_bootstrap")) {
    Copy-PythonTree `
        -Source (Join-Path $RepoRoot "src\$Package") `
        -Destination (Join-Path $Vendor "src\$Package")
}
# No separate copy for the two locks and the runtime manifest: they live in
# `src/finesub_bootstrap` and `Copy-PythonTree` carries every non-.pyc file,
# so the loop above already staged them. The regional lock comes along for
# the same reason -- it is looked for beside the canonical one, and a CN
# machine that never finds it makes the whole regional path dead weight.

foreach ($RequiredFile in @(
    "src\finesub_cli\main.py",
    "src\finesub_cli\_vendor\src\finesub\pipeline.py",
    "src\finesub_cli\_vendor\src\finesub\scheduler.py",
    "src\finesub_cli\_vendor\src\finesub\stages.py",
    "src\finesub_cli\_vendor\src\finesub\llm\correction_translation.py",
    "src\finesub_cli\_vendor\src\finesub\llm\agent\agent_cleanup.py",
    "src\finesub_cli\_vendor\src\finesub\llm\routing\model_catalog.toml",
    "src\finesub_cli\_vendor\src\finesub\llm\routing\model_routes.toml",
    "src\finesub_cli\_vendor\src\finesub_bootstrap\environment.py",
    "src\finesub_cli\_vendor\src\finesub_bootstrap\pylock.win-py312.toml",
    "src\finesub_cli\_vendor\src\finesub_bootstrap\pylock.win-py312.cn.toml",
    "src\finesub_cli\_vendor\src\finesub_bootstrap\pylock.win-py312.kb-phonetic.toml",
    "src\finesub_cli\_vendor\src\finesub_bootstrap\pylock.win-py312.kb-phonetic.cn.toml",
    "src\finesub_cli\_vendor\src\finesub_bootstrap\runtime-manifest.json",
    "src\finesub_cli\_vendor\src\finesub_bootstrap\download-sources.json",
    "src\finesub_cli\_vendor\src\finesub_bootstrap\model-manifest.json"
)) {
    if (-not (Test-Path -LiteralPath (Join-Path $Stage $RequiredFile))) {
        throw "Wheel staging is incomplete; missing: $RequiredFile"
    }
}

& $Python -m build --wheel --outdir $OutputDirectory $Stage
if ($LASTEXITCODE -ne 0) {
    throw "Wheel build failed with exit code $LASTEXITCODE."
}

$Wheel = Get-ChildItem -LiteralPath $OutputDirectory -Filter "finesub-$Version-*.whl"
if (-not $Wheel) {
    throw "Expected wheel finesub-$Version-*.whl was not produced."
}
& $Python -c @"
import os, pathlib, posixpath, re, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as wheel:
    names = wheel.namelist()
    metadata = next(name for name in names if name.endswith('.dist-info/METADATA'))
    description = wheel.read(metadata).decode('utf-8')
relative = [
    target for target in re.findall(r'\]\(([^)\s]*)', description)
    if not re.match(r'(https?://|#|mailto:)', target)
]
if relative:
    raise SystemExit(f'the PyPI description keeps relative links: {relative}')
blob, root = sys.argv[2], pathlib.Path(sys.argv[3])
def tracked(relative):
    # Case-exact, as GitHub resolves paths: Windows' exists() would accept AGENT.md for agent.md.
    relative = posixpath.normpath(relative.strip('/'))
    if relative == '..' or relative.startswith('../'):
        return False
    here = root
    for part in relative.split('/'):
        if not here.is_dir() or part not in os.listdir(here):
            return False
        here = here / part
    return True
unresolved = [
    target for target in re.findall(r'\]\(([^)\s]*)', description)
    if target.startswith(blob) and not tracked(target[len(blob):].split('#')[0])
]
if unresolved:
    raise SystemExit(f'the PyPI description links to files the repository does not have: {unresolved}')
for required in (
    'finesub_cli/main.py',
    'finesub_cli/_vendor/src/finesub_bootstrap/pylock.win-py312.toml',
    'finesub_cli/_vendor/src/finesub_bootstrap/pylock.win-py312.cn.toml',
    'finesub_cli/_vendor/src/finesub_bootstrap/pylock.win-py312.kb-phonetic.toml',
    'finesub_cli/_vendor/src/finesub_bootstrap/pylock.win-py312.kb-phonetic.cn.toml',
    'finesub_cli/_vendor/src/finesub_bootstrap/runtime-manifest.json',
    'finesub_cli/_vendor/src/finesub/pipeline.py',
    'finesub_cli/_vendor/src/finesub/scheduler.py',
    'finesub_cli/_vendor/src/finesub/stages.py',
    'finesub_cli/_vendor/src/finesub/llm/agent/agent_cleanup.py',
    'finesub_cli/_vendor/src/finesub/llm/routing/model_routes.toml',
    'finesub_cli/_vendor/src/finesub/llm/prompt_templates/',
):
    if not any(name.startswith(required) for name in names):
        raise SystemExit(f'wheel is missing {required}')
print('wheel contents verified')
"@ $Wheel[0].FullName $PublicBlob $RepoRoot
if ($LASTEXITCODE -ne 0) {
    throw "Wheel content verification failed."
}

Write-Host "FineSub CLI wheel ready:"
Write-Host $Wheel[0].FullName
