; 蓝原更好的地图 APbetterMap 安装包（Inno Setup 7）
; 构建：ISCC.exe /DAppVersion=1.7.4 /DDistDir=<PyInstaller dist\APbetterMap> /DRepoDir=<项目根目录> /DNoticeFile=<素材来源与免责声明.txt> /O<输出目录> installer\APbetterMap.iss
; 进度、设置保存在安装目录（data\、config.json），所以默认装到当前用户可写的 %LOCALAPPDATA%\Programs，不需要管理员权限。

#ifndef AppVersion
  #error 需要 /DAppVersion=x.y.z
#endif
#ifndef DistDir
  #error 需要 /DDistDir=PyInstaller 输出目录
#endif
#ifndef RepoDir
  #error 需要 /DRepoDir=项目根目录
#endif
#ifndef NoticeFile
  #error 需要 /DNoticeFile=素材来源与免责声明.txt
#endif

[Setup]
AppId={{CE99802E-D3F0-40E7-81D5-F3B0EB2DC3C5}
AppName=蓝原更好的地图 APbetterMap
AppVersion={#AppVersion}
AppVerName=蓝原更好的地图 APbetterMap {#AppVersion}
AppPublisher=APbetterMap
AppPublisherURL=https://github.com/KaCarl19/APbetterMap
AppSupportURL=https://github.com/KaCarl19/APbetterMap/issues
AppUpdatesURL=https://github.com/KaCarl19/APbetterMap/releases
DefaultDirName={localappdata}\Programs\APbetterMap
DefaultGroupName=蓝原更好的地图
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
AppMutex=Local\APbetterMap.single
CloseApplications=yes
RestartApplications=no
SetupIconFile={#DistDir}\_internal\assets\app.ico
UninstallDisplayIcon={app}\APbetterMap.exe
UninstallDisplayName=蓝原更好的地图 APbetterMap
OutputBaseFilename=APbetterMap-v{#AppVersion}-win64-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UsePreviousAppDir=yes
UsePreviousTasks=yes

[Languages]
Name: "chs"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "快捷方式:"

[Files]
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#RepoDir}\maps\tiles\*"; DestDir: "{app}\maps\tiles"; Excludes: "\xll\*"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#RepoDir}\maps\poi\*"; DestDir: "{app}\maps\poi"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#RepoDir}\maps\native\*"; DestDir: "{app}\maps\native"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#NoticeFile}"; DestDir: "{app}"; DestName: "素材来源与免责声明.txt"; Flags: ignoreversion

[Icons]
Name: "{group}\蓝原更好的地图"; Filename: "{app}\APbetterMap.exe"; WorkingDir: "{app}"
Name: "{group}\卸载 蓝原更好的地图"; Filename: "{uninstallexe}"
Name: "{autodesktop}\蓝原更好的地图"; Filename: "{app}\APbetterMap.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\APbetterMap.exe"; Description: "立即运行 蓝原更好的地图"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent
; 软件内更新：静默安装（/SILENT /RELAUNCH=1）完成后重新打开
Filename: "{app}\APbetterMap.exe"; WorkingDir: "{app}"; Flags: nowait skipifnotsilent; Check: Relaunch

[UninstallDelete]
; 运行时生成的缓存和日志总是删除；进度（data\、config.json）卸载时询问
Type: filesandordirs; Name: "{app}\maps\cache"
Type: filesandordirs; Name: "{app}\maps\tiles\xll"
Type: filesandordirs; Name: "{app}\logs"
Type: filesandordirs; Name: "{app}\.apb-update"

[Code]
function Relaunch: Boolean;
begin
  Result := ExpandConstant('{param:RELAUNCH|0}') = '1';
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and not UninstallSilent then
  begin
    if DirExists(ExpandConstant('{app}\data')) or FileExists(ExpandConstant('{app}\config.json')) then
    begin
      if MsgBox('是否同时删除地图进度和设置？' + #13#10 + #13#10 +
                '选「否」会保留在：' + ExpandConstant('{app}') + #13#10 +
                '以后重新安装到同一位置会自动继续使用。', mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      begin
        DelTree(ExpandConstant('{app}\data'), True, True, True);
        DeleteFile(ExpandConstant('{app}\config.json'));
        RemoveDir(ExpandConstant('{app}\maps'));
        RemoveDir(ExpandConstant('{app}'));
      end;
    end;
  end;
end;
