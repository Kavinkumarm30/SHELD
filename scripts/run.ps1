param(
    [ValidateSet("text", "voice")]
    [string]$Mode = "text",
    [switch]$DryRun,
    [switch]$NoTts
)

$argsList = @("-m", "jarvis.main", "--mode", $Mode)
if ($DryRun) { $argsList += "--dry-run" }
if ($NoTts) { $argsList += "--no-tts" }

python @argsList
