; Windows arm64: optional Headless CLI prompt for the Tauri-built App-only NSIS installer.
;
; [Why a prompt and not a components page] The arm64 leg is bundled by tauri-action using
; Tauri's NSIS template, which has no components page. Its installerHooks are the supported
; extension point: PREINSTALL asks once (Yes is the default), POSTINSTALL deletes the
; already-copied hfs.exe payload when the answer was No. The x86_64 installer uses the
; project's own NSIS script and shows a normal checked-by-default component instead.
;
; [Why numeric language ids] This file is included before MUI_LANGUAGE loads the language
; files, so the LANG_* defines do not exist yet. The LCIDs are stable NSIS language ids.

Var HfsInstallHeadless

LangString HFS_HEADLESS_PROMPT 1033 "Install the optional HiFiShifter Headless CLI (hfs)?$\r$\n$\r$\nIt adds the hfs command for scripts and MCP automation. The app works without it."
LangString HFS_HEADLESS_PROMPT 2052 "是否安装可选的 HiFiShifter Headless CLI 无头命令行（hfs）？$\r$\n$\r$\n它为脚本和 MCP 自动化提供 hfs 命令；不安装也不影响 App 使用。"
LangString HFS_HEADLESS_PROMPT 1028 "是否安裝可選的 HiFiShifter Headless CLI 無頭命令列（hfs）？$\r$\n$\r$\n它為腳本和 MCP 自動化提供 hfs 命令；不安裝也不影響 App 使用。"
LangString HFS_HEADLESS_PROMPT 1041 "オプションの HiFiShifter ヘッドレス CLI（hfs）をインストールしますか？$\r$\n$\r$\nスクリプトと MCP 自動化用の hfs コマンドを追加します。アプリはそれなしでも動作します。"
LangString HFS_HEADLESS_PROMPT 1042 "선택 사항인 HiFiShifter 헤드리스 CLI(hfs)를 설치하시겠습니까?$\r$\n$\r$\n스크립트 및 MCP 자동화용 hfs 명령을 추가합니다. 앱은 없어도 작동합니다."

LangString HFS_HEADLESS_PATH_HINT 1033 "The Headless CLI was installed. Add the bin subfolder of the installation folder to PATH to run hfs from any terminal."
LangString HFS_HEADLESS_PATH_HINT 2052 "无头命令行已安装。把安装目录下的 bin 子目录加入 PATH，即可在任意终端运行 hfs。"
LangString HFS_HEADLESS_PATH_HINT 1028 "無頭命令列已安裝。把安裝目錄下的 bin 子資料夾加入 PATH，即可在任意終端執行 hfs。"
LangString HFS_HEADLESS_PATH_HINT 1041 "ヘッドレス CLI をインストールしました。インストールフォルダーの bin サブフォルダーを PATH に追加すると、任意のターミナルから hfs を実行できます。"
LangString HFS_HEADLESS_PATH_HINT 1042 "헤드리스 CLI가 설치되었습니다. 설치 폴더의 bin 하위 폴더를 PATH에 추가하면 어느 터미널에서나 hfs를 실행할 수 있습니다."

!macro NSIS_HOOK_PREINSTALL
  StrCpy $HfsInstallHeadless 1
  ${IfNot} ${Silent}
    MessageBox MB_YESNO|MB_DEFBUTTON1|MB_ICONQUESTION "$(HFS_HEADLESS_PROMPT)" IDYES hfs_keep_headless
    StrCpy $HfsInstallHeadless 0
    hfs_keep_headless:
  ${EndIf}
!macroend

!macro NSIS_HOOK_POSTINSTALL
  ${If} $HfsInstallHeadless != 1
    ; The resources are copied by the template's unconditional loop; undo exactly the files
    ; this payload owns when declined. RMDir is non-recursive so unrelated user files survive.
    ; [Why the doc deletes stay] Current installs ship no CLI docs in bin\ (that folder is meant
    ; for PATH and an AGENT.md there would become a command name / a PATH-scanning agent's
    ; reading target); these entries only clean up copies left by older versions.
    Delete "$INSTDIR\bin\hfs.exe"
    Delete "$INSTDIR\bin\AGENT.md"
    Delete "$INSTDIR\bin\docs\headless-cli.md"
    Delete "$INSTDIR\bin\skills\hfs-use\MIDI.md"
    Delete "$INSTDIR\bin\skills\hfs-use\SKILL.md"
    Delete "$INSTDIR\bin\skills\hfs-use\agents\openai.yaml"
    Delete "$INSTDIR\bin\skills\hfs-use\computer-use.md"
    Delete "$INSTDIR\bin\skills\hfs-use\人力拼接\read_oto.py"
    Delete "$INSTDIR\bin\skills\hfs-use\人力拼接\普通音源.md"
    Delete "$INSTDIR\bin\skills\hfs-use\人力拼接\流程.md"
    Delete "$INSTDIR\bin\skills\hfs-use\人力拼接\计划与换样.md"
    Delete "$INSTDIR\bin\skills\hfs-use\人力拼接\选样与接缝.md"
    Delete "$INSTDIR\bin\skills\hfs-use\对拍与扒谱.md"
    Delete "$INSTDIR\bin\skills\hfs-use\工程编辑.md"
    Delete "$INSTDIR\bin\skills\hfs-use\无头命令行.md"
    Delete "$INSTDIR\bin\skills\hfs-use\试听与交付.md"
    Delete "$INSTDIR\bin\skills\hfs-use\音源制作\check_listening.py"
    Delete "$INSTDIR\bin\skills\hfs-use\音源制作\prepare_voicebank.py"
    Delete "$INSTDIR\bin\skills\hfs-use\音源制作\标记.md"
    Delete "$INSTDIR\bin\skills\hfs-use\音源制作\流程.md"
    Delete "$INSTDIR\bin\skills\hfs-use\音源制作\环境.md"
    RMDir "$INSTDIR\bin\skills\hfs-use\agents"
    RMDir "$INSTDIR\bin\skills\hfs-use\人力拼接"
    RMDir "$INSTDIR\bin\skills\hfs-use\音源制作"
    RMDir "$INSTDIR\bin\skills\hfs-use"
    RMDir "$INSTDIR\bin\skills"
    RMDir "$INSTDIR\bin\docs"
    RMDir "$INSTDIR\bin"
  ${Else}
    ${IfNot} ${Silent}
      MessageBox MB_OK|MB_ICONINFORMATION "$(HFS_HEADLESS_PATH_HINT)" /SD IDOK
    ${EndIf}
  ${EndIf}
!macroend
