; GLP Tracker - Inno Setup build script
; ─────────────────────────────────────────────────────────────────────────────
; To build the installer (one-time, on the BUILD machine only):
;   1. Download free Inno Setup 6 from: https://jrsoftware.org/isinfo.php
;   2. Install it (accept defaults)
;   3. Open THIS file in the Inno Setup Compiler
;   4. Build -> Compile  (or press F9)
;   Output: dist\GLPTracker-Setup.exe  (~1 MB)
;
; END USERS double-click the output .exe - they need nothing else.
; The .exe downloads Python 3.13 if needed, creates a .venv, and installs
; all packages.  First-time install takes 20-40 minutes (PyTorch is ~2 GB).
; ─────────────────────────────────────────────────────────────────────────────

#define AppName    "GLP Tracker"
#define AppVersion "1.0"

[Setup]
; Keep this GUID stable across versions so Windows recognises upgrades
AppId={{8A3F2C7D-9E5B-4120-A8CD-1F2E34567890}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppName}
; User-space install - no UAC prompt required
DefaultDirName={localappdata}\GLP Tracker
DefaultGroupName={#AppName}
OutputDir=dist
OutputBaseFilename=GLPTracker-Setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=lowest
; Windows 10 1809+ guarantees PowerShell 5.1
MinVersion=10.0.17763

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional icons:"

[Files]
; Core app
Source: "glp_tracker.py";    DestDir: "{app}"; Flags: ignoreversion
Source: "Setup.ps1";         DestDir: "{app}"; Flags: ignoreversion
Source: "Setup.bat";         DestDir: "{app}"; Flags: ignoreversion
Source: "start_tracker.bat"; DestDir: "{app}"; Flags: ignoreversion
; Utilities
Source: "extract_child.py";  DestDir: "{app}"; Flags: ignoreversion
Source: "find_phrase.py";    DestDir: "{app}"; Flags: ignoreversion
Source: "listening_copy.py"; DestDir: "{app}"; Flags: ignoreversion
; Docs
Source: "INSTALL.md";        DestDir: "{app}"; Flags: ignoreversion
Source: "SPEC.md";           DestDir: "{app}"; Flags: ignoreversion

[Dirs]
; Pre-create data dirs so they exist before the user launches the app
Name: "{app}\work"
Name: "{app}\data"
Name: "{app}\data\clips"
Name: "{app}\data\backups"
Name: "{app}\data\exports"

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\start_tracker.bat"; WorkingDir: "{app}"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\start_tracker.bat"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
; Install Python + packages - Setup.ps1 runs in a visible window so the user
; can see pip progress.  -FromInstaller suppresses the interactive prompt and
; shortcut creation (the [Icons] section above handles shortcuts).
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\Setup.ps1"" -FromInstaller"; WorkingDir: "{app}"; StatusMsg: "Installing Python and packages - this takes 20-40 minutes. Leave the PowerShell window open."; Flags: waituntilterminated
; Finish-page checkbox: offer to launch immediately
Filename: "{app}\start_tracker.bat"; WorkingDir: "{app}"; Description: "Launch {#AppName} now"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Remove the venv (~10 GB of installed packages) - safe to delete on uninstall.
; data\ is intentionally NOT listed: user's database, clips, and backups are
; preserved after uninstall (standard Windows practice for user-generated data).
Type: filesandordirs; Name: "{app}\.venv"
