# Live progress of build_dataset.py. Press Ctrl+C to stop watching (extraction keeps running).
$cache = Join-Path $PSScriptRoot "features\cache"
$total = 2000
while ($true) {
    $done = 0; $nv = 0; $v = 0
    if (Test-Path $cache) {
        $files = Get-ChildItem $cache -Filter *.npz
        $done = $files.Count
        $nv = ($files | Where-Object { $_.Name -like "NonViolence__*" }).Count
        $v = $done - $nv
    }
    $pct = [math]::Round(100 * $done / $total, 1)
    $final = Join-Path $PSScriptRoot "features\rlvd_segments.npz"
    $status = if (Test-Path $final) { "FINISHED" } else { "running" }
    Write-Host ("{0}  {1}/{2} videos ({3}%)  NonViolence {4}  Violence {5}  [{6}]" -f (Get-Date -Format HH:mm:ss), $done, $total, $pct, $nv, $v, $status)
    if ($status -eq "FINISHED") { break }
    Start-Sleep -Seconds 10
}
