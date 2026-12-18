# Set the FTDI (U2D2) latency timer to 1 ms. Run in an ADMIN PowerShell, then unplug/replug the U2D2.
# Default 16 ms limits every Dynamixel read to ~16 ms (~60 Hz); 1 ms allows several hundred Hz.
param([string]$Port = "COM5", [int]$Latency = 1)
$root = "HKLM:\SYSTEM\CurrentControlSet\Enum\FTDIBUS"
$hit = $false
Get-ChildItem $root | ForEach-Object {
    $p = Join-Path $_.PSPath "0000\Device Parameters"
    if ((Test-Path $p) -and ((Get-ItemProperty $p).PortName -eq $Port)) {
        Set-ItemProperty $p -Name LatencyTimer -Value $Latency
        Write-Host "$Port ($($_.PSChildName)): LatencyTimer = $((Get-ItemProperty $p).LatencyTimer) ms"
        $hit = $true
    }
}
if (-not $hit) { Write-Error "no FTDI device with PortName $Port" } else { Write-Host "Now unplug and replug the U2D2." }
