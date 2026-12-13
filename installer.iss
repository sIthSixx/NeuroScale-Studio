; Instalador de NeuroScale Studio (Inno Setup 6/7).
; Antes: .\build.ps1  ->  dist\NeuroScale Studio\
; Compilar: iscc installer.iss  (o iscc /DAppVersion=5.0 installer.iss)
; Resultado: Output\NeuroScale_Studio_v<version>_installer.exe

#ifndef AppVersion
  #define AppVersion "5.0"
#endif
#define AppName "NeuroScale Studio"
#define AppExe "NeuroScale Studio.exe"
#define AppPublisher "Kimera Studio"
#define AppURL "https://github.com/sIthSixx/NeuroScale-Studio"

[Setup]
AppId={{95362640-1981-4350-9884-BFBD53CB0A15}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}/issues
AppUpdatesURL={#AppURL}/releases
AppCopyright=Copyright (C) 2026 Cesar Neftali Urena - GPL-3.0
VersionInfoVersion={#AppVersion}
VersionInfoCompany={#AppPublisher}
VersionInfoProductName={#AppName}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile=LICENSE
SetupIconFile=assets\neuroscale.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
OutputDir=Output
OutputBaseFilename=NeuroScale_Studio_v{#AppVersion}_installer
Compression=lzma2/max
SolidCompression=yes
LZMANumBlockThreads=2
WizardStyle=modern
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; Una actualización no debe dejar librerías o modelos viejos mezclados con los nuevos
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\ffmpeg"

[Files]
Source: "dist\NeuroScale Studio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
; Normal: casilla "Abrir NeuroScale Studio" al terminar
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
; Actualización desde el programa (instalación silenciosa): vuelve a abrirlo solo
Filename: "{app}\{#AppExe}"; Flags: nowait runasoriginaluser; Check: WizardSilent
