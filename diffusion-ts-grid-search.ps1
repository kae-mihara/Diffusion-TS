<#
    Grid search for Diffusion-TS on the FoG dataset (LOSO subject 01).

    The search space is Config/search_combos.json: a map of dotted config keys
    to candidate values. This script enumerates the Cartesian product of those
    candidates (= grid search), writes one overridden config per combo to
    Config/_grid/fog_c{combo_idx}.yaml, and runs the full 4-script pipeline for
    each combo under the name fog_s01_c{combo_idx}.

    combo_idx is 1-based, indexing the filtered/ordered combo list. Invalid
    combos (sampling_timesteps > timesteps, which gaussian_diffusion.py asserts
    against) are dropped before indexing so the numbering is stable as long as
    search_combos.json is unchanged.

    Usage:
        # run every combo
        ./diffusion-ts-grid-search.ps1

        # run a slice (e.g. combos 10..25), handy for chunking / parallel hosts
        ./diffusion-ts-grid-search.ps1 -Start 10 -End 25

        # just report how many combos the grid expands to
        ./diffusion-ts-grid-search.ps1 -CountOnly
#>
param(
    [int]$Start = 1,
    [int]$End = 0,          # 0 => run through the last combo
    [switch]$CountOnly,
    [switch]$Force          # re-run combos even if already marked done
)

$ErrorActionPreference = 'Stop'

# --- Assert current conda env is `diffusion-ts` ----------------------------
conda env list | findstr "diffusion-ts" > $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Please activate the 'diffusion-ts' conda environment before running this script."
    exit 1
}

# --- Inline Python helper: enumerate combos / emit per-combo config ---------
# Piped to `python -` so the whole grid search stays in one self-contained file.
# It reuses yaml (same lib as Utils/io_utils.load_yaml_config) for a faithful
# round-trip of Config/fog.yaml with only the searched keys overridden.
$gridHelper = @'
import sys, os, json, argparse, itertools, yaml

SPACE_FILE = "Config/search_combos.json"
BASE_CFG   = "Config/fog.yaml"
OUT_DIR    = "Config/_grid"

def enumerate_combos():
    with open(SPACE_FILE, encoding="utf-8") as f:
        space = json.load(f)
    keys = list(space.keys())
    grids = [space[k] for k in keys]
    combos = []
    for prod in itertools.product(*grids):
        d = dict(zip(keys, prod))
        # DDIM requires sampling_timesteps <= timesteps (asserted in
        # gaussian_diffusion.py); drop the impossible corner of the grid.
        ts  = d.get("model.params.timesteps")
        sts = d.get("model.params.sampling_timesteps")
        if ts is not None and sts is not None and sts > ts:
            continue
        combos.append(d)
    return combos

def set_nested(cfg, dotted, value):
    parts = dotted.split(".")
    node = cfg
    for p in parts[:-1]:
        node = node[p]
    node[parts[-1]] = value

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--combo_idx", type=int)   # 1-based
    args = ap.parse_args()

    combos = enumerate_combos()
    if args.count:
        print(len(combos))
        return

    combo = combos[args.combo_idx - 1]
    with open(BASE_CFG, encoding="utf-8") as f:
        cfg = yaml.full_load(f)

    for key, value in combo.items():
        set_nested(cfg, key, value)
    # classifier embedding dim must match the model's d_model (Config/fog.yaml).
    cfg["classifier"]["params"]["n_embd"] = cfg["model"]["params"]["d_model"]

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"fog_c{args.combo_idx}.yaml").replace("\\", "/")
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    print(out_path)

if __name__ == "__main__":
    main()
'@

function Invoke-Step {
    param([string]$Title, [string[]]$StepArgs)
    Write-Host ">> $Title" -ForegroundColor Cyan
    & python @StepArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed (exit $LASTEXITCODE): python $($StepArgs -join ' ')"
    }
}

# --- How many combos does the grid expand to? ------------------------------
$total = [int]($gridHelper | python - --count | Select-Object -Last 1)
Write-Host "Grid search: $total valid hyperparameter combinations." -ForegroundColor Green
if ($CountOnly) { exit 0 }

if ($End -le 0 -or $End -gt $total) { $End = $total }
if ($Start -lt 1) { $Start = 1 }

# --- Grid search loop ------------------------------------------------------
for ($combo_idx = $Start; $combo_idx -le $End; $combo_idx++) {
    $name    = "fog_s01_c$combo_idx"
    $doneFlag = "OUTPUT/$name/grid_done.flag"

    Write-Host ""
    Write-Host "===== combo $combo_idx / $total  ($name) =====" -ForegroundColor Yellow

    if ((Test-Path $doneFlag) -and (-not $Force)) {
        Write-Host "Already completed ($doneFlag) -- skipping. Use -Force to re-run." -ForegroundColor DarkGray
        continue
    }

    # 1) materialise the overridden config for this combo
    $cfg = $gridHelper | python - --combo_idx $combo_idx | Select-Object -Last 1
    if ($LASTEXITCODE -ne 0 -or -not $cfg) {
        throw "Failed to generate config for combo $combo_idx"
    }
    Write-Host "config: $cfg"

    # 2) train the diffusion model
    Invoke-Step "train diffusion ($name)" @(
        'main.py', '--name', $name, '--config_file', $cfg, '--train',
        '--test-subject', '01')

    # 3) train the noise-conditioned classifier on the diffusion checkpoint
    Invoke-Step "train classifier ($name)" @(
        'train_classifier.py', '--name', $name, '--config_file', $cfg,
        '--milestone', '10', '--test_subject', '01')

    # 4) classifier-guided conditional sampling, one pass per class
    Invoke-Step "sample class 0 ($name)" @(
        'conditional_sample.py', '--name', $name, '--config_file', $cfg,
        '--test-subject', '01',
        '--milestone', '15', '--classifier_milestone', '10',
        '--target_class', '0', '--num', '31896', '--scale', '5.0')
    Invoke-Step "sample class 1 ($name)" @(
        'conditional_sample.py', '--name', $name, '--config_file', $cfg,
        '--test-subject', '01',
        '--milestone', '15', '--classifier_milestone', '10',
        '--target_class', '1', '--num', '31896', '--scale', '5.0')

    New-Item -ItemType File -Path $doneFlag -Force | Out-Null
    Write-Host "===== combo $combo_idx done =====" -ForegroundColor Green
}

Write-Host ""
Write-Host "Grid search finished (combos $Start..$End)." -ForegroundColor Green
