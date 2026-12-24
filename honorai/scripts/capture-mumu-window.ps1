param(
    [Parameter(Mandatory = $true)][string]$Output,
    [int]$WindowHandle = 10748790
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class MuMuWindowCapture {
    [StructLayout(LayoutKind.Sequential)]
    public struct Rect { public int Left, Top, Right, Bottom; }
    [DllImport("user32.dll")]
    public static extern bool GetClientRect(IntPtr hWnd, out Rect rect);
    [DllImport("user32.dll")]
    public static extern bool PrintWindow(IntPtr hWnd, IntPtr dc, uint flags);
}
'@
$rect = New-Object MuMuWindowCapture+Rect
[MuMuWindowCapture]::GetClientRect([IntPtr]$WindowHandle, [ref]$rect) | Out-Null
if ($rect.Right -le 0 -or $rect.Bottom -le 0) { throw 'MuMu window has no client area' }
$bitmap = New-Object System.Drawing.Bitmap($rect.Right, $rect.Bottom)
$graphics = [System.Drawing.Graphics]::FromImage($bitmap)
$dc = $graphics.GetHdc()
try {
    if (-not [MuMuWindowCapture]::PrintWindow([IntPtr]$WindowHandle, $dc, 2)) {
        throw 'PrintWindow failed'
    }
} finally {
    $graphics.ReleaseHdc($dc)
    $graphics.Dispose()
}
$parent = Split-Path -Parent $Output
if ($parent) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
$bitmap.Save($Output, [System.Drawing.Imaging.ImageFormat]::Png)
$bitmap.Dispose()
Get-Item -LiteralPath $Output | Select-Object FullName, Length, LastWriteTime
