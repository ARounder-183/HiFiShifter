# Read-only CLAP entry host probe: LoadLibrary -> clap_entry.init -> deinit.
#
# Used by scripts/checks/check-installer.ps1 after a real NSIS test install. It runs in a
# separate process (and exits), because entry_init pins the module for the process lifetime:
# an in-process probe would keep the .clap loaded and break the later uninstall assertions.
# The caller points the environment at the gate's resource root and a log file, then
# asserts the module's own log names the roots it actually resolved. No window is created.
param([Parameter(Mandatory=$true)][string]$ModulePath)

$ErrorActionPreference = 'Stop'
if (!(Test-Path -LiteralPath $ModulePath)) { throw "CLAP module missing: $ModulePath" }
if (!$env:HIFISHIFTER_LOG_VERBOSITY) { $env:HIFISHIFTER_LOG_VERBOSITY = 'medium' }

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class HfsClapResourceProbe
{
    [DllImport("kernel32.dll", CharSet = CharSet.Ansi, SetLastError = true)]
    private static extern IntPtr LoadLibrary(string path);
    [DllImport("kernel32.dll", CharSet = CharSet.Ansi, SetLastError = true)]
    private static extern IntPtr GetProcAddress(IntPtr module, string name);
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool FreeLibrary(IntPtr module);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl, CharSet = CharSet.Ansi)]
    private delegate bool ClapEntryInit(string pluginPath);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void ClapEntryDeinit();

    public static void Run(string modulePath)
    {
        IntPtr module = LoadLibrary(modulePath);
        if (module == IntPtr.Zero)
            throw new Exception("LoadLibrary failed: " + Marshal.GetLastWin32Error());
        try
        {
            IntPtr entry = GetProcAddress(module, "clap_entry");
            if (entry == IntPtr.Zero)
                throw new Exception("clap_entry missing");
            // clap_version_t is three uint32 fields; the first pointer is aligned to
            // 16 on x64 and 12 on x86.
            int initOffset = IntPtr.Size == 8 ? 16 : 12;
            IntPtr initPtr = Marshal.ReadIntPtr(entry, initOffset);
            IntPtr deinitPtr = Marshal.ReadIntPtr(entry, initOffset + IntPtr.Size);
            if (initPtr == IntPtr.Zero || deinitPtr == IntPtr.Zero)
                throw new Exception("clap_entry callbacks missing");
            var init = (ClapEntryInit)Marshal.GetDelegateForFunctionPointer(initPtr, typeof(ClapEntryInit));
            var deinit = (ClapEntryDeinit)Marshal.GetDelegateForFunctionPointer(deinitPtr, typeof(ClapEntryDeinit));
            if (!init(modulePath))
                throw new Exception("clap_entry.init returned false");
            deinit();
        }
        finally
        {
            FreeLibrary(module);
        }
    }
}
'@

[HfsClapResourceProbe]::Run($ModulePath)
