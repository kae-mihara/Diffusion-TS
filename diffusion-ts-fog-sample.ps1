param(
    [string[]]$Subjects = @('01','02','03','04','05','06','07','08','09','10'),
    [int[]]$Classes = @(0, 1),
    [int]$Num = 31896,
    [double]$Scale = 5.0,
    [int]$DiffusionMilestone = 15,
    [int]$ClassifierMilestone = 10,
    [int]$Seed = 12345,
    [string]$Output = 'OUTPUT'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

foreach ($subject in $Subjects) {
    $normalized = '{0:D2}' -f [int]$subject
    $name = "fog_s$normalized"
    foreach ($class in $Classes) {
        $arguments = @(
            'conditional_sample.py',
            '--name', $name,
            '--test-subject', $normalized,
            '--milestone', $DiffusionMilestone,
            '--classifier_milestone', $ClassifierMilestone,
            '--target_class', $class,
            '--num', $Num,
            '--scale', $Scale,
            '--seed', $Seed,
            '--output', $Output
        )
        Write-Host "Generating $name class=$class scale=$Scale seed=$Seed"
        python @arguments
        if ($LASTEXITCODE -ne 0) {
            throw "conditional_sample.py failed for $name class=$class"
        }
    }
}
