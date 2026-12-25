Param(
    [ValidateSet("bilstm_cnn", "siamese_tcn")]
    [string]$ModelType = "bilstm_cnn",
    [int]$Rounds = 3,
    [int]$LocalEpochs = 2,
    [double]$HeldoutValidationFraction = 0.2,
    [int]$Seed = 42,
    [switch]$Debug
)

$ErrorActionPreference = "Stop"

$cmd = @(
    "train-biometric-federated-fl",
    "--model-type", $ModelType,
    "--rounds", $Rounds,
    "--local-epochs", $LocalEpochs,
    "--heldout-validation-fraction", $HeldoutValidationFraction,
    "--random-seed", $Seed,
    "--output-root", "outputs/federated_learning",
    "--secure-mode", "clip_noise",
    "--secure-max-norm", "10.0",
    "--secure-sigma", "0.001",
    "--personalization-mode", "blend",
    "--personalization-alpha", "0.7"
)

if ($Debug.IsPresent) {
    $cmd += "--debug"
}

Write-Host "Running biometric federated learning (3-round example)..."
Write-Host ($cmd -join " ")

& $cmd[0] $cmd[1..($cmd.Length - 1)]

Write-Host "Run complete. Outputs are under outputs/federated_learning/round_*/"
