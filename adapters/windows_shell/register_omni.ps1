<#
.SYNOPSIS
    Registers or unregisters OmniCodec V4 (.omni) Windows Explorer Thumbnail Provider,
    Shell Preview Handler, file associations, and ONNX Runtime DirectML GPU/NPU acceleration
    (Pure 2026 V4: DCVC-UF-Intra, 48 kHz Stereo MOSS-Audio-Tokenizer-v2, DCVC-UF HT-L).

.EXAMPLE
    .\register_omni.ps1 -Install -PerUser
    .\register_omni.ps1 -Uninstall -PerUser
#>

[CmdletBinding()]
param(
    [switch]$Install,
    [switch]$Uninstall,
    [switch]$PerUser = $true,
    [string]$DllPath = (Join-Path $PSScriptRoot "build\Release\OmniShellHandler.dll"),
    [string]$RuntimeDir = (Join-Path $PSScriptRoot "..\..\runtime\rust_decoder\target\release"),
    [switch]$EnableDirectML = $true
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Must match CLSIDs in OmniShellHandler.cpp!
$CLSID_Thumbnail = "{7D9F2A14-4C3B-4E12-9B81-5A2E8C01D401}"
$CLSID_Preview   = "{7D9F2A14-4C3B-4E12-9B81-5A2E8C01D402}"
$IID_ThumbShell  = "{E357FCCD-A995-4576-B01F-234630154E96}"
$IID_PrevShell   = "{8895B1C6-B41F-4C1C-A562-0D564250836F}"
$APPID_PrevHost  = "{6d2b5079-2f0b-48dd-ab7f-97cec514d30b}"
$ProgId          = "OmniCodec.MediaFile"

$RootHive = if ($PerUser) { "HKCU:\Software\Classes" } else { "HKLM:\Software\Classes" }
$PreviewHandlersKey = if ($PerUser) {
    "HKCU:\Software\Microsoft\Windows\CurrentVersion\PreviewHandlers"
} else {
    "HKLM:\Software\Microsoft\Windows\CurrentVersion\PreviewHandlers"
}

function Notify-ExplorerShell {
    $sig = '[DllImport("shell32.dll")] public static extern void SHChangeNotify(uint wEventId, uint uFlags, IntPtr dwItem1, IntPtr dwItem2);'
    try {
        $shell32 = Add-Type -MemberDefinition $sig -Name "OmniShellNotify" -Namespace "OmniCodec" -PassThru -ErrorAction SilentlyContinue
        if ($shell32) {
            # SHCNE_ASSOCCHANGED = 0x08000000
            $shell32::SHChangeNotify(0x08000000, 0, [IntPtr]::Zero, [IntPtr]::Zero)
        }
    } catch {
        Write-Verbose "SHChangeNotify skipped on non-Windows host."
    }
}

function Ensure-Key([string]$Path) {
    if (-not (Test-Path $Path)) {
        New-Item -Path $Path -Force | Out-Null
    }
}

if (-not $Install -and -not $Uninstall) {
    $Install = $true
}

if ($Uninstall) {
    Write-Host "==> Unregistering OmniCodec V4 (.omni) Windows Explorer Shell Handlers ($RootHive)"
    foreach ($p in @(
        "$RootHive\.omni",
        "$RootHive\$ProgId",
        "$RootHive\CLSID\$CLSID_Thumbnail",
        "$RootHive\CLSID\$CLSID_Preview"
    )) {
        if (Test-Path $p) { Remove-Item -Path $p -Recurse -Force }
    }
    if (Test-Path $PreviewHandlersKey) {
        Remove-ItemProperty -Path $PreviewHandlersKey -Name $CLSID_Preview -ErrorAction SilentlyContinue
    }
    Notify-ExplorerShell
    Write-Host "SUCCESS: OmniCodec V4 Windows Shell handlers unregistered."
    exit 0
}

$ResolvedDll = [System.IO.Path]::GetFullPath($DllPath)
if (-not (Test-Path $ResolvedDll)) {
    throw "OmniShellHandler.dll not found at '$ResolvedDll'. Build with CMake first (cmake --build build --config Release)."
}

Write-Host "==> Installing OmniCodec V4 (.omni) Windows Explorer Thumbnail & Preview Handlers"
Write-Host "    DLL:      $ResolvedDll"
Write-Host "    Scope:    $(if ($PerUser) { 'Per-User (HKCU)' } else { 'Machine (HKLM)' })"
Write-Host "    DirectML: $EnableDirectML"

# 1. File extension & ProgID association
Ensure-Key "$RootHive\.omni"
Set-ItemProperty -Path "$RootHive\.omni" -Name "(Default)" -Value $ProgId
Set-ItemProperty -Path "$RootHive\.omni" -Name "Content Type" -Value "application/vnd.omnicodec.omni"
Set-ItemProperty -Path "$RootHive\.omni" -Name "PerceivedType" -Value "image"

Ensure-Key "$RootHive\.omni\ShellEx\$IID_ThumbShell"
Set-ItemProperty -Path "$RootHive\.omni\ShellEx\$IID_ThumbShell" -Name "(Default)" -Value $CLSID_Thumbnail

Ensure-Key "$RootHive\.omni\ShellEx\$IID_PrevShell"
Set-ItemProperty -Path "$RootHive\.omni\ShellEx\$IID_PrevShell" -Name "(Default)" -Value $CLSID_Preview

Ensure-Key "$RootHive\$ProgId"
Set-ItemProperty -Path "$RootHive\$ProgId" -Name "(Default)" -Value "OmniCodec V4 Neural Media (.omni)"

# 2. COM InprocServer32 registrations
foreach ($clsid in @($CLSID_Thumbnail, $CLSID_Preview)) {
    Ensure-Key "$RootHive\CLSID\$clsid"
    Ensure-Key "$RootHive\CLSID\$clsid\InprocServer32"
    Set-ItemProperty -Path "$RootHive\CLSID\$clsid\InprocServer32" -Name "(Default)" -Value $ResolvedDll
    Set-ItemProperty -Path "$RootHive\CLSID\$clsid\InprocServer32" -Name "ThreadingModel" -Value "Apartment"
}
Set-ItemProperty -Path "$RootHive\CLSID\$CLSID_Thumbnail" -Name "(Default)" -Value "OmniCodec V4 Explorer Thumbnail Provider"
Set-ItemProperty -Path "$RootHive\CLSID\$CLSID_Preview"   -Name "(Default)" -Value "OmniCodec V4 Explorer Preview Handler"
Set-ItemProperty -Path "$RootHive\CLSID\$CLSID_Preview"   -Name "DisplayName" -Value "OmniCodec V4 Neural Media Preview"
Set-ItemProperty -Path "$RootHive\CLSID\$CLSID_Preview"   -Name "AppID" -Value $APPID_PrevHost

# 3. Authorize Preview Handler in Windows Explorer
Ensure-Key $PreviewHandlersKey
Set-ItemProperty -Path $PreviewHandlersKey -Name $CLSID_Preview -Value "OmniCodec V4 Neural Media Preview"

# 4. Copy sibling runtime & DirectML DLLs alongside OmniShellHandler.dll when present
$DllDir = Split-Path -Parent $ResolvedDll
foreach ($dep in @("omni_runtime.dll", "onnxruntime.dll", "DirectML.dll")) {
    $src = Join-Path $RuntimeDir $dep
    if (Test-Path $src) {
        Copy-Item -Path $src -Destination (Join-Path $DllDir $dep) -Force
        Write-Host "    Bundled $dep -> $DllDir"
    }
}

Notify-ExplorerShell
Write-Host "SUCCESS: OmniCodec V4 (.omni) Explorer thumbnails & preview pane registered."
