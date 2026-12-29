# HiFiShifter

[简体中文](../../README.md) | [繁體中文](README_zh-TW.md) | [English](README_en.md) | [日本語](README_ja.md) | [한국어](README_ko.md)

HiFiShifter는 그래픽 보컬 편집 및 합성 도구입니다. 멀티트랙 오디오 클립 처리를 지원하며, 트랙 그룹 단위로 여러 보코더를 사용하여 보컬의 피치 보정과 파라미터 조정을 수행함으로써 인력 VOCALOID 제작의 편집과 조율을 통합합니다.

**현재 프로젝트는 개발 반복 중이며 전체 경로에 대한 테스트가 완료되지 않았으므로 많은 버그나 불안정한 문제가 존재할 수 있습니다.**

![미리보기](../preview.png)

HiFiShifter는 동일한 Rust 오프라인 커널과 프런트엔드 인터페이스를 공유하는 네 가지 사용 형태를 제공합니다:

- **독립 실행형 App**: 멀티트랙 타임라인, 파라미터 에디터, 내장 파일 브라우저, 녹음 및 MIDI 편집을 갖추고 오프라인으로 스플라이싱과 조율을 완료할 수 있습니다.
- **VST3 / ARA2 플러그인**: REAPER 등 DAW에서 ARA2로 호스트 오디오를 읽어들이고 편집 결과를 호스트 프로젝트에 직접 동기화합니다. REAPER Take 피치 엔벨로프의 가져오기 / 내보내기도 지원합니다.
- **CLAP 플러그인**: 동일한 편집기의 인서트 이펙트 형태입니다. 호스트가 ARA를 제공하지 않을 때는 도구 모음의 「캡처」 버튼으로 호스트의 재생 내용을 녹음할 수 있습니다.
- **헤드리스 명령줄 `hifs`**: 프로젝트 파일의 스크립트 편집, 일괄 처리 및 렌더링을 수행하며, 로컬 MCP 서비스로도 실행할 수 있습니다.

## 설치

[Releases](https://github.com/ARounder-183/HiFiShifter/releases) 페이지에서 운영체제와 아키텍처에 맞는 설치 패키지를 다운로드하세요.

- **Windows**: NSIS 설치 관리자(`installer`) 또는 포터블 압축 파일(`portable`)을 제공하며, x86_64와 arm64 아키텍처를 지원합니다. 설치 관리자는 독립 실행형 App, VST3/CLAP 플러그인 및 전 시스템 공유 모델 라이브러리를 한 번에 설치합니다.
- **macOS**: `macos-universal` 3-in-1 `.pkg`(Intel과 Apple Silicon 공용) 하나로 `/Applications/HiFiShifter.app`, VST3/CLAP 플러그인 및 공유 모델 라이브러리를 설치합니다. 설치 마법사에서 필요한 플러그인 형식만 선택할 수 있으며 App과 모델 라이브러리는 필수입니다. 설치 후 `/Applications/Uninstall HiFiShifter.app`으로 App, 플러그인, 모델 라이브러리와 캐시를 한 번에 제거할 수 있습니다(동일 버전의 `-uninstaller.zip`도 함께 배포됩니다). 프로젝트, 오디오 파일, 설정은 건드리지 않습니다. 패키지가 서명되지 않아 첫 설치 시 수동으로 허용해야 합니다. 「파일이 손상되었습니다」라는 메시지가 나타나면 [사용자 매뉴얼](USERMANUAL_ko.md#1-설치)의 절차에 따라 처리하세요.
- **Linux**: 배포판별 네이티브 패키지(x86*64 / arm64)를 제공합니다. Debian/Ubuntu에서는 `.deb`를 `sudo apt install ./hifishifter*.deb`로 설치하거나 파일 관리자에서 더블 클릭해 소프트웨어 센터로 열고, Fedora/RHEL에서는 `.rpm`을 `sudo dnf install ./hifishifter*.rpm`으로 설치합니다. 다운로드 디렉터리에는 다섯 개의 패키지가 있습니다 — `hifishifter`(본체와 데스크톱 항목), `hifishifter-models`(공유 모델 라이브러리), `hifishifter-vst3`, `hifishifter-clap`, `hifs`(선택 사항인 Headless CLI, 명령 이름 `hifs`). 한 번에 모두 설치하면 되며, 플러그인은 `/usr/lib/vst3`와 `/usr/lib/clap`에 설치되므로 설치 후 DAW에서 플러그인을 다시 스캔하세요. 제거는 `sudo apt remove hifishifter hifishifter-vst3 hifishifter-clap`(모델 라이브러리는 뒤이어 `apt autoremove`로 정리됨) 또는 해당 `dnf remove`로 합니다. 설정, 프로젝트, 직접 추가한 모델(`~/.local/share/HiFiShifter/models-user`)은 삭제되지 않습니다. 해당하는 패키지가 없는 배포판에서는 포터블 패키지 `HiFiShifter*...\_linux-<架构>-portable.tar.xz`를 사용하세요. 압축을 풀고 `./install-user.sh`를 실행하면 현재 사용자(`~/.local`, `~/.vst3`, `~/.clap`, `--yes`는 무인 실행)에게 모두 설치되며 `~/.local/bin/hifishifter-uninstall`로 제거할 수 있습니다. 패키지 안의 AppImage를 직접 실행할 수도 있습니다. 네이티브 패키지는 의존성을 선언합니다. AppImage와 포터블 패키지는 호스트에 `webkit2gtk-4.1`이 필요합니다(Arch/CachyOS, Ubuntu 24.04+, Fedora 39+, Debian 13+ 등에서 제공. Ubuntu 22.04는 `webkit2gtk-4.0`만 있어 지원되지 않습니다).

**VST3 / ARA2 및 CLAP 플러그인**: 세 플랫폼의 설치 패키지에 모두 VST3와 CLAP 플러그인이 포함됩니다. REAPER에서는 VST3를 ARA2 임베디드 인터페이스로 사용하세요(현재 주로 REAPER에서 검증됨). CLAP 플러그인은 동일한 편집기의 인서트 이펙트 형태이며, REAPER에서는 캡처 모드로 동작합니다. 설치 방법, 실행 종속성 및 알려진 제한은 [사용자 매뉴얼](USERMANUAL_ko.md#9-daw-호스트용-vst3clap-플러그인)의 플러그인 장을 참고하세요.

GPU 가속: Windows는 DirectML(DirectX 12), macOS(Apple Silicon)는 CoreML + WebGPU, Linux x86_64는 WebGPU(Dawn/Vulkan)를 사용하며, 그 외 플랫폼은 CPU로 폴백합니다. 앱 내 `옵션 → 추론 장치`에서 장치를 전환하고 벤치마크를 실행할 수 있습니다.

## 기본 원리

HiFiShifter는 UTAU와 유사한 오프라인 렌더링 방식을 사용하여 타임라인의 각 오디오 클립을 처리, 렌더링, 캐싱한 뒤 재생 시스템에 공급하므로 짧은 클립에 대해 더 빠른 처리 효율을 보입니다.

HiFiShifter는 향후 더 많은 알고리즘을 추가할 수 있도록 통합 렌더링 인터페이스를 제공합니다.

## 권장 워크플로

권장 워크플로는 다음과 같습니다:

1. 다른 DAW 또는 슬라이싱 소프트웨어로 인력 보컬에 필요한 짧은 클립 음원을 준비합니다
2. HiFiShifter에서 오디오 스플라이싱과 조율을 완료합니다

이미 REAPER에서 작업 중이라면 [VST3 / ARA2 플러그인](USERMANUAL_ko.md#9-daw-호스트용-vst3clap-플러그인)으로 REAPER 프로젝트 안에서 바로 스플라이싱과 조율을 완료할 수 있으며, 오디오를 독립 실행형 App으로 다시 가져올 필요가 없습니다.

물론 HiFiShifter는 다른 소프트웨어의 프로젝트에서 마이그레이션할 수 있도록 다음 작업도 지원합니다:

1. VocalShifter 프로젝트를 직접 엽니다.
2. Reaper 프로젝트를 직접 엽니다.
3. VocalShifter 클립보드 내용을 구문 분석하여 VocalShifter의 파라미터를 HiFiShifter의 파라미터 영역에 붙여넣을 수 있습니다.
4. Reaper 클립보드 내용을 구문 분석하여 Reaper의 Items를 HiFiShifter에 직접 붙여넣을 수 있습니다.

## 기능 소개

### 레이아웃 소개

HiFiShifter는 크게 상단의 트랙 패널과 하단의 파라미터 패널로 나뉩니다. 트랙 패널은 오디오 클립 처리를, 파라미터 패널은 오디오 파라미터 조정을 담당합니다. 각 패널은 도킹, 플로팅 및 재배치할 수 있습니다(`보기 → 창 / 레이아웃`).

### 트랙 패널

HiFiShifter는 기본적으로 갖춘 트랙 패널과 오디오 클립 기능을 제공합니다. 이 기능은 대부분의 현대 DAW와 유사합니다.

#### 오디오 가져오기

HiFiShifter는 세 가지 방법으로 오디오를 가져올 수 있습니다:

1. 시스템 파일 관리자에서 오디오를 트랙으로 직접 드래그합니다
2. 도구 모음의 폴더 아이콘을 클릭해 내장 파일 관리자를 열고 오디오를 트랙으로 드래그합니다
3. `Ctrl + F`를 눌러 미디어 파일 검색을 열고 오디오를 선택해 트랙에 배치합니다(미디어 파일 검색의 폴더 경로는 내장 파일 관리자의 현재 경로와 동일합니다)

#### 오디오 편집

- **그리드 스냅**: 클립 이동 / 자르기는 기본적으로 그리드에 스냅됩니다. `Shift`를 누르면 스냅을 일시적으로 끌 수 있습니다.
- **자르기 / 늘리기 범위**: 클립의 좌우 경계를 드래그해 자르거나 연장합니다.
- **스트레치(Time Stretch)**: `Alt` + 마우스 왼쪽 버튼으로 클립의 좌우 경계를 드래그해 오디오를 늘리거나 줄입니다.
- **내부 오프셋(Slip-Edit)**: `Alt` + 마우스 왼쪽 버튼으로 클립 본체를 드래그해 클립 내부 내용을 좌우로 슬라이드합니다.
- **페이드 인 / 아웃**: 클립 좌상단 / 우상단을 드래그해 페이드 인 / 아웃 길이를 조정하며, 크로스페이드와 페이드 곡률 편집도 지원합니다.
- **게인(dB)**: 클립 좌상단의 노브를 위아래로 드래그해 게인을 조정하며, 클립 우상단에 현재 dB가 표시됩니다.
- **클립 음소거(M)**: 클립 좌상단의 `M` 버튼으로 해당 클립을 음소거하면 클립 전체가 회색으로 바뀝니다.
- **박스 선택(다중 선택)**: 타임라인 빈 곳에서 마우스 오른쪽 버튼을 누른 채 드래그해 여러 클립을 박스 선택합니다.
- **복사 드래그**: `Ctrl`을 누른 채 클립을 드래그하면 대상 위치에 복사본이 생성되고 원본 클립은 그대로 유지됩니다(복사는 마우스 버튼을 놓을 때 적용됩니다).
- **붙이기**: 클립을 마우스 오른쪽 버튼으로 열어 「붙이기」를 선택합니다(같은 트랙에 클립이 2개 이상 필요합니다).
- **분할**: 클립을 선택한 뒤 `S`를 누르면 재생 헤드 위치에서 분할됩니다.
- **복사 / 붙여넣기**: 클립을 선택한 뒤 `Ctrl + C`로 선택 클립을 앱 내부 클립보드에 복사합니다. `Ctrl + V`는 「선택한 클립 중 가장 왼쪽의 시작점」을 재생 헤드 위치에 맞추고 나머지 클립의 상대 간격을 유지합니다.
- **기타**: 테이크 관리, 그룹화, 무음 감지, 리플 편집, 템포 맵(BPM / 박자표 / 스케일), 메트로놈 및 녹음.

특히 주의할 점은 트랙이 중첩을 지원한다는 것입니다. 트랙을 다른 트랙 아래로 드래그하면 해당 트랙의 하위 트랙이 되어 트랙 그룹을 형성합니다. 트랙 그룹은 이후의 파라미터 조정 과정에서 매우 유용합니다.

### 파라미터 패널

HiFiShifter의 파라미터 패널은 VocalShifter와 유사한 조작 환경을 제공하여 파라미터를 편리하게 조정할 수 있도록 합니다.

HiFiShifter의 트랙에는 특수한 `C` 버튼이 있으며, 이 버튼을 눌러야 해당 트랙의 오디오가 이후의 파라미터 처리 대상이 됩니다.

파라미터 조정에서 HiFiShifter는 트랙 그룹 단위로 동작하며, 루트 트랙에서 `C`를 켜면 하나의 트랙 그룹이 하나의 알고리즘과 한 세트의 파라미터 곡선을 공유합니다. 파라미터 곡선은 위치에 따라 각 오디오 클립에 적용됩니다.

HiFiShifter의 각 알고리즘마다 조정할 수 있는 파라미터가 다르며, 공통 파라미터는 피치입니다.

처음 열 때 HiFiShifter는 클립의 피치를 분석하는 데 약간의 시간이 필요합니다. 분석이 완료되면 패널의 실선은 해당 트랙 그룹의 현재 전체 피치, 점선은 전체 원본 피치, 컬러 선은 각 클립 자체의 원본 피치를 나타냅니다.

다른 패널은 피치 패널과 유사하지만, 각 클립 자체의 원본 피치는 표시하지 않습니다.

패널 옆의 작은 눈 아이콘으로 패널이 선택되지 않았을 때의 표시 여부를 켤 수 있습니다.

파라미터 에디터는 그리기 / 직선 / 비브라토 도구, 다중 선택 범위 편집 및 비브라토 프리셋 관리를 지원하며, 하위 트랙에 `센트 차` / `도수 차` / `포먼트 차` 를 더해 화성을 만들 수 있습니다. MIDI는 음높이 참조 클립 / MIDI 클립 / 피치 파라미터 / 템포 맵으로 가져올 수 있고, MIDI 클립은 내장 MIDI 편집기에서 직접 편집하거나 피치 곡선을 MIDI로 내보낼 수 있습니다.

### 알고리즘

현재 HiFiShifter는 세 가지 알고리즘으로 처리를 지원합니다.

#### World 알고리즘

오랜 역사를 가진 보코더입니다. `피치`, `볼륨`, `다이내믹`, `팬` 파라미터 편집을 지원합니다.

#### PC-NSF-HiFiGAN

OpenVPI가 공개한 노래 특화 HiFi-GAN 보코더(인터페이스 알고리즘 목록에는 `nsf-hifigan`으로 표시)이며 기본 알고리즘입니다. `피치`, `포먼트 시프트`, `브레스 게인`, `텐션`, `그로울`, `볼륨`, `다이내믹`, `팬` 파라미터 편집을 지원합니다.

`브레스 게인`, `텐션` 및 `그로울`을 편집하려면 `하모닉 분리` 스위치를 추가로 켜야 하며, hnsep 모델로 오디오 클립의 하모닉 / 노이즈를 분리합니다. **추가 렌더링 비용이 발생합니다**(처음에는 각 클립마다 한 번씩 분리해야 하므로 느려질 수 있습니다). 스위치를 끄면 이 두 파라미터는 회색으로 비활성화되고 곡선은 보이지만 편집할 수 없으며 합성에도 참여하지 않습니다.

#### Vslib

VocalShifter가 제공하는 알고리즘 라이브러리(인터페이스 알고리즘 목록에는 `vslib`로 표시)입니다. `피치`, `포먼트 시프트`, `브레스`, `볼륨`, `다이내믹`, `팬` 및 `합성 모드` 파라미터 편집을 지원합니다.

**Windows x86_64 버전에서만 사용할 수 있습니다**. 공식 라이브러리의 dll은 파일 IO만 지원하므로 VocalShifter 본체와 달리 메모리상의 PCM을 임시 WAV로 기록한 뒤 vslib이 다시 분석해야 하며 처리 시간이 더 길어집니다. 여전히 오프라인 / 사전 렌더링 방식이므로 실시간 스트리밍에는 적합하지 않습니다.

트랙 패널과 파라미터 패널의 자세한 조작(페이드 편집, 스냅 설정, 비브라토 프리셋, 내보내기 및 녹음 등)은 [사용자 매뉴얼](USERMANUAL_ko.md)을 참고하세요.

### 상호 운용, 내보내기 및 기타

HiFiShifter는 REAPER(`.rpp`) 및 VocalShifter(`.vshp` / `.vsp`) 프로젝트를 가져오고, REAPER와 VocalShifter 클립보드를 양방향으로 읽고 쓸 수 있습니다. 일반적인 오디오 / 비디오 형식 가져오기(비디오는 오디오 트랙 자동 추출), 프로젝트와 분리 트랙 내보내기를 `wav` / `mp3` / `flac`으로 지원합니다(샘플레이트, 비트 심도, VBR / CBR, ID3 태그, 디더 및 플레이스홀더 경로 지원).

이 외에도 내장 파일 브라우저와 미디어 파일 검색, 노트 및 작업 기록, 자동 백업, 다국어 인터페이스(简体中文 / 繁體中文 / English / 日本語 / 한국어), 라이트 / 다크 테마, 추론 장치 선택과 벤치마크, 로그 및 진단 정보 내보내기([로그 및 문제 해결](#로그-및-문제-해결) 참고)를 제공합니다.

## 자주 쓰는 단축키 빠른 참조

> 단축키는 모두 앱 내 `옵션 → 키보드 단축키...`에서 사용자 지정할 수 있으며, 아래 표는 기본값입니다. macOS에서는 `Ctrl`이 `⌘`, `Alt`가 `⌥`에 해당합니다. macOS의 Delete 키는 `⌫`이며, 기본 Delete / Backspace 단축키는 `⌫`로 동작합니다(`Fn+Delete`는 앞쪽 삭제).

| 동작                                        | 단축키 / 마우스                                                                                                                                                |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| 재생 / 일시 정지(시작 위치로 돌아가지 않음) | `Space`                                                                                                                                                        |
| 재생 / 정지(시작 위치로 돌아감)             | `Enter`                                                                                                                                                        |
| 메트로놈 켜기 / 끄기                        | `K`                                                                                                                                                            |
| 뷰 이동(타임라인)                           | 마우스 휠 버튼 드래그                                                                                                                                          |
| 타임라인 스크롤                             | 마우스 휠(2축 자유 스크롤)                                                                                                                                     |
| 가로 / 세로 스크롤                          | `Shift` / `Alt` + 마우스 휠                                                                                                                                    |
| 세로 확대 / 축소(트랙 높이 / 파라미터 축)   | `Ctrl` + 마우스 휠                                                                                                                                             |
| 실행 취소 / 다시 실행                       | `Ctrl + Z` / `Ctrl + Shift + Z`(또는 `Ctrl + Y`)                                                                                                               |
| 잘라내기 / 복사 / 붙여넣기                  | `Ctrl + X` / `Ctrl + C` / `Ctrl + V`                                                                                                                           |
| 선택한 클립 삭제                            | `Delete`                                                                                                                                                       |
| 클립 분할(재생 헤드 위치)                   | `S`                                                                                                                                                            |
| 그룹화 / 그룹 해제                          | `G` / `U`                                                                                                                                                      |
| 테이크 순환 전환                            | `T`(`Shift + T`는 이전 테이크로 전환)                                                                                                                          |
| 박스 선택(다중 선택)                        | 타임라인 빈 곳에서 마우스 오른쪽 버튼을 누른 채 드래그                                                                                                         |
| 복사 드래그                                 | `Ctrl`을 누른 채 클립 드래그                                                                                                                                   |
| 스트레치 / Slip 편집                        | `Alt`를 누른 채 클립 가장자리 / 본체 드래그                                                                                                                    |
| 스냅 일시 전환                              | `Shift`를 누른 채 드래그                                                                                                                                       |
| 새 프로젝트 / 프로젝트 열기                 | `Ctrl + N` / `Ctrl + Shift + O`                                                                                                                                |
| 미디어 파일 가져오기 / 오디오 내보내기      | `Ctrl + O` / `Ctrl + E`                                                                                                                                        |
| 저장 / 다른 이름으로 저장                   | `Ctrl + S` / `Ctrl + Shift + S`                                                                                                                                |
| 트랙 추가 / 녹음                            | `Ctrl + T` / `Ctrl + R`                                                                                                                                        |
| 모드 전환(선택 / 그리기)                    | `Tab`                                                                                                                                                          |
| 미디어 파일 검색                            | `Ctrl + F`                                                                                                                                                     |
| 파라미터 곡선 전체 위 / 아래로 이동         | `=` / `-`(선택 범위는 `[` / `]`), `Shift`는 큰 폭, `Ctrl`은 미세 조정                                                                                          |
| 파라미터 에디터 다중 선택 범위              | `Ctrl`을 누른 채 드래그로 범위 추가, 기존 범위 클릭으로 해제                                                                                                   |
| MIDI 편집기 열기                            | MIDI 클립 더블클릭(또는 오른쪽 클릭 메뉴에서 「MIDI 편집...」 선택)                                                                                              |
| MIDI 노트: 그리기 / 지우기 / 선택           | 빈 곳 좌측 드래그 = 그리기; 노트 더블클릭 또는 `Alt` + 좌측 드래그 = 지우기; 클릭 = 선택, `Ctrl` + 클릭 = 전환, `Shift` + 클릭 = 범위, 우측 드래그 = 박스 선택 |
| MIDI 노트: 이동 / 복사 / 스냅 해제          | 노트 좌측 드래그 = 이동; `Ctrl` + 드래그 = 복사; `Shift` + 드래그 = 스냅 해제                                                                                  |
| MIDI 스냅 켜기 / 끄기                       | 도구 모음의 자석 버튼(좌측 클릭으로 전환, 우측 클릭으로 분할 선택); 타임라인 스냅과 **서로 독립적**                                                            |
| 자동 스크롤 켜기 / 끄기                     | `F`(메인 도구 모음의 자동 스크롤 버튼과 동일한 상태)                                                                                                           |

전체 단축키와 수정 키 목록은 [사용자 매뉴얼](USERMANUAL_ko.md#3-트랙-인터페이스) 또는 앱 내 키보드 단축키 설정을 참고하세요.

## Agent MCP와 헤드리스 명령줄

### Agent MCP(로컬 Agent 연결)

HiFiShifter 독립 실행형 App은 로컬 MCP 서비스로 동작하여 MCP를 지원하는 Agent가 프로젝트를 확인하고, 트랙과 MIDI를 편집하고, 오프라인으로 청취하고 내보낼 수 있습니다. 기본값은 읽기 전용이며 연결 및 쓰기 권한은 모두 사용자가 명시적으로 켜야 합니다. 액세스 토큰은 기본적으로 꺼져 있으며 설정에서 켤 수 있습니다. 플러그인도 프로세스 수준의 MCP Hub를 제공하여 현재 ARA 문서나 Capture 세션에 대해 통제된 편집을 수행하며, 권한은 target별로 개별 부여되고 App과 토큰이나 권한을 공유하지 않습니다.

1. **옵션 → Agent MCP**를 열고 **Agent 연결 허용**을 켭니다. 서비스는 로컬 루프백 주소에서만 대기합니다. 우선 포트(기본 39393, 0으로 설정하면 자동 선택), 액세스 토큰(기본 꺼짐), **HiFiShifter 시작 시 MCP 자동 활성화**는 펼쳐진 **고급 설정**에 있습니다.
2. **Agent 연결** 영역에서 Agent의 시각적 MCP 양식에 맞춰 이름, 시작 명령, 인수(로컬 명령) 또는 URL, 인증(URL)을 입력합니다. 각 필드 옆의 **복사**를 눌러 바로 붙여넣을 수 있습니다. **연결 구성 복사**로 전체 JSON을 복사할 수도 있습니다(액세스 토큰이 켜져 있으면 `Authorization: Bearer ...` 헤더가 포함되고, 꺼져 있으면 `url`만 포함됩니다). stdio만 지원하는 클라이언트는 고급 설정에서 **로컬 명령 구성 복사**를 누르면 됩니다(App은 `HiFiShifter --mcp-stdio`를 사용하고, 플러그인은 번들에 포함된 `hfs-mcp-bridge --mcp-plugin`을 사용하며 토큰이 켜져 있으면 자동으로 토큰이 포함됩니다).
3. 기본값은 읽기 전용입니다. **Agent에게 프로젝트 편집 허용**을 켜면 편집 권한이 부여됩니다. **추가 권한...**에서는 **Agent에게 재생 및 선택 제어 허용**과 **Agent에게 기존 파일 덮어쓰기 허용**을 추가로 켤 수 있고, **허용된 폴더**로 미리듣기, 내보내기 및 `.mid` 파일 읽기 / 쓰기 허용 디렉터리를 지정합니다.
4. 고급 설정에서 **로컬 서비스 테스트**를 누릅니다. 메인 화면 상태 표시줄에 Agent 연결됨, 편집 중 또는 렌더링 중이 표시됩니다. Agent의 모든 변경은 실행 취소 기록에 「Agent: ...」로 표시되며 **실행 취소**로 되돌릴 수 있습니다. **Agent 연결 허용**을 끄거나 App을 종료하면 연결이 즉시 무효화됩니다. 액세스 토큰이 켜져 있으면 다시 활성화할 때마다 새 토큰이 발급되므로 구성을 다시 복사해야 합니다.
5. 전체 도구, 권한 및 안전 경계를 확인하려면 Agent가 `hfs_get_guide(topic="start")`를 호출하게 하거나 [MCP 사용 안내](../mcp.md) 및 [API 참조](../mcp-api-reference.md)를 읽으세요. 설치 패키지에는 로컬 사본과 `skills/hfs-use` 스크립트도 포함되어 있으며, 설치 후 **옵션 → Agent MCP**에서 **MCP 문서 열기**를 클릭할 수 있습니다.

### 헤드리스 명령줄(`hifs`)

설치 패키지에는 선택적으로 `hifs`를 설치할 수 있으며, 동일한 오프라인 커널, MCP 도구 계약 및 편집 플래너를 창 없는 프로세스로 옮겨 스크립트 편집, 일괄 처리 및 렌더링에 사용합니다:

- `hifs flow` / `hifs batch`: 하나 이상의 오디오 파일에 내장 또는 사용자 지정 매개변수화된 흐름을 실행하거나, 매니페스트에 따라 도구 단계를 일괄 실행합니다.
- `hifs project new` / `hifs query` / `hifs edit`: 새 프로젝트를 생성하고, 타임라인을 조회하며, 프로젝트 편집 작업을 적용합니다.
- `hifs render` / `hifs preview`: 믹스다운 오디오를 내보내거나 미리듣기 구간을 렌더링합니다.
- `hifs mcp`: stdio 또는 로컬 HTTP로 공유 MCP 서비스를 제공합니다(`surface: "headless"`).
- `hifs describe` / `hifs guide` / `hifs capabilities` / `hifs completions`: 기계 판독 가능한 기능 목록과 내장 가이드를 확인하고 셸 완성 스크립트를 생성합니다.

자주 쓰는 흐름과 기계 판독 가능한 JSON 봉투는 [헤드리스 명령줄 매뉴얼](../headless-cli.md) 및 [스크립트 가이드](../headless-scripting.md)를 참고하고, Agent 대상 범용 작업 프로토콜은 [Headless Agent 프로토콜](../headless-agent-protocol.md)을 참고하세요.

## 개발

이 섹션은 개발자를 위한 것입니다. 일반 사용자는 건너뛸 수 있습니다.

### 1. 리포지토리 클론

```bash
git clone https://github.com/ARounder-183/HiFiShifter.git
cd HiFiShifter
```

### 2. 종속성 설치

#### Windows

다음 도구가 설치되어 있는지 확인하세요:

- **Node.js**(권장 20+, CI는 24) 및 npm
- **Rust 툴체인**(`rust-toolchain.toml` 참조)
- **Tauri 2 CLI**: `cargo install tauri-cli --version "^2"`
- **CMake**(SoundTouch 라이브러리 컴파일용)

ONNX Runtime (DirectML)은 ort crate가 빌드 시 자동으로 다운로드하므로 추가 설정이 필요하지 않습니다.

`scripts/setup/install_deps_windows.ps1`을 실행할 수도 있습니다. Chocolatey로 NSIS / CMake / LLVM을 설치한 뒤 tauri-cli를 설치합니다(Chocolatey가 미리 설치되어 있어야 합니다).

프런트엔드 종속성 설치:

```bash
npm --prefix frontend install
```

#### macOS

```bash
chmod +x ./scripts/setup/install_deps_macos.sh
SKIP_FRONTEND=0 bash ./scripts/setup/install_deps_macos.sh
```

#### Linux

다음 도구가 설치되어 있는지 확인하세요:

- **Node.js**(권장 20+, CI는 24) 및 npm
- **Rust 툴체인**(`rust-toolchain.toml` 참조, 프로젝트가 `rust-toolchain.toml`에 고정된 툴체인 버전을 사용합니다)
- **Tauri 2 CLI**: `cargo install tauri-cli --version "^2"`
- **CMake**, **pkg-config** 및 시스템 빌드 도구
- **GTK3, WebKit2GTK, ALSA** 등 Tauri 런타임 개발 라이브러리(자세한 내용은 설치 스크립트 참조)

원클릭 설치 스크립트 실행:

```bash
chmod +x ./scripts/setup/install_deps_linux.sh
bash ./scripts/setup/install_deps_linux.sh
```

스크립트가 시스템 종속성, Node.js(없는 경우), appimagetool 및 프런트엔드 npm 종속성을 자동으로 설치합니다.

프런트엔드 종속성 설치(스크립트를 사용하지 않는 경우):

```bash
npm --prefix frontend ci
```

### 3. 서드파티 소스

서드파티 소스는 두 가지 범주로 나뉩니다:

- **리포지토리에 포함(vendored)**: WORLD 보코더, Signalsmith Stretch(`signalsmith-linear` 포함), vslib 가져오기 라이브러리는 모두 `backend/src-tauri/third_party/`에 들어 있어 리포지토리를 클론하면 바로 얻을 수 있으며 빌드 시 네트워크가 필요하지 않습니다.
- **빌드 시점에 가져옴**: SoundTouch(codeberg)는 첫 빌드 때 자동으로 얕은 클론됩니다. ARA / VST3 두 SDK(GitHub, 라이선스가 이 리포지토리의 MIT와 다르므로 **리포지토리에 포함되지 않음**)는 `scripts/env/plugin-sdks.json`에 revision이 고정되어 있으며 `third_party/sdk/`로 다운로드됩니다(해당 디렉터리는 gitignore 대상). VST3 플러그인을 처음 빌드하기 전에 다음을 한 번 실행하세요:

```powershell
.\scripts\setup\prepare-plugin-sdks.ps1
```

스크립트는 revision에 맞춰 얕은 클론을 수행하고 리포지토리 + commit + tree 세 겹 검증을 하며, 반복 실행해도 멱등합니다. 캐시와 미러 경로의 단일 진실 공급원은 `scripts/env/sdk-env.ps1`(빌드에 필요한 `ARA_SDK_DIR` / `ARA_VST3_SDK_DIR` 두 환경 변수도 함께 정의)이며, 빌드 스크립트와 CI가 모두 여기서 값을 가져오고 각자 하드코딩하지 않습니다.

#### 네트워크가 없거나 GitHub에 연결할 수 없을 때 빌드

소스 가져오기에 실시간 GitHub 접근은 필요하지 않습니다. 소스가 이미 로컬(캐시 또는 미러)에 있으면 가져오기 단계에서 전혀 네트워크를 사용하지 않습니다. 이를 위해 **로컬 SDK 미러** — `ARA_SDK`, `vst3sdk`, `soundtouch`를 포함해 통째로 복사할 수 있는 소스 캐시 — 를 제공합니다:

```powershell
# 1) 네트워크에 연결된 머신에서 미러 내보내기(기본 third_party/sdk-mirror, gitignore 대상)
.\scripts\setup\export-sdk-mirror.ps1
#    USB 메모리 / 네트워크 공유에 직접 기록: -MirrorDirectory E:\hfs-sdk-mirror

# 2) 오프라인 머신에서 미러를 지정해 빌드(HIFISHIFTER_OFFLINE=1은 가져오기 단계의 모든 네트워크 접근을 금지)
$env:HIFISHIFTER_SDK_MIRROR = 'E:\hfs-sdk-mirror'
$env:HIFISHIFTER_OFFLINE = '1'
.\build.bat
```

`HIFISHIFTER_OFFLINE=1`은 SDK 가져오기, SoundTouch 자동 클론 및 `cargo`(로컬 registry 캐시 사용)에 동시에 적용됩니다. 따라서 오프라인 빌드에는 한 번의 온라인 빌드로 남은 Cargo 의존성 캐시와 이미 설치된 `frontend/node_modules`가 추가로 필요합니다. 캐시 또는 미러가 고정 revision과 다르면 가져오기 단계에서 즉시 실패하고 어떤 명령을 실행해야 하는지 알려 주며, git이 네트워크에 접속하도록 두지 않습니다.

#### 모델 가중치(필요할 때 가져오기)

리포지토리에는 매니페스트 `backend/src-tauri/resources/models/models.json`만 커밋되어 있습니다. 가중치 자체는 릴리스 자산 `models-<清单版本>.zip`으로 배포됩니다(크기는 매니페스트의 `bytes`를 기준으로 하며, 버전은 내용 해시이므로 잘못된 버전을 받으면 파일별 검증에서 즉시 실패합니다). 빌드 스크립트가 가져오기 스크립트를 자동으로 호출하며, 멱등하고 이미 완료되어 있으면 디렉터리 스캔만 수행합니다:

```bash
python scripts/setup/fetch-models.py                # 없으면 가져오기
python scripts/setup/fetch-models.py --check        # 확인만
python scripts/setup/fetch-models.py --source DIR   # 오프라인: 기존 모델 디렉터리에서 복사
python scripts/setup/fetch-models.py --fetch-game    # GAME 노트 청크 가중치(선택 사항)
```

`HIFISHIFTER_MODELS_BASE_URL`로 미러 사이트를 지정할 수 있습니다. 사용자는 로컬 데이터 디렉터리의 `models-user`에 사용자 지정 가중치를 넣어 해당 파일을 덮어쓸 수 있으며, 매니페스트를 수정하거나 다시 패키징할 필요가 없습니다.

### 4. 개발 및 빌드

```bash
# 개발 모드(핫 리로드)
cd backend
cargo tauri dev

# Release 빌드
# Windows / macOS(기본 features: onnx + vslib)
cargo tauri build

# Linux AppImage(vslib은 Windows 전용이므로 기본 feature 제외)
cargo tauri build --bundles appimage --config tauri.linux.x86_64.conf.json -- --no-default-features --features onnx  # x86_64
cargo tauri build --bundles appimage -- --no-default-features --features onnx  # arm64 (no dawn resource)
# 또는 보조 스크립트 사용: bash scripts/build/build-linux-appimage.sh

# Linux 네이티브 패키지(deb + rpm) + 포터블 패키지:
# HIFISHIFTER_EXTERNAL_MODELS=1 bash scripts/build/linux-appimage.sh package backend/target/release
# bash scripts/build/unix/package.sh --reuse-frontend \
#   --appimage backend/target/release/bundle/appimage/HiFiShifter_*.AppImage
# 결과물은 dist/HiFiShifter_v<版本>_<플랫폼>-packages/: deb 4개, rpm 4개, AppImage, 포터블 tar.xz 및 SHA256SUMS;
# 패키지 정의는 scripts/release/linux-packages/, 포터블 설치 관리자는 scripts/release/linux-portable/에 있습니다.

# macOS 3-in-1(.app + VST3/CLAP + 공유 모델 라이브러리):
# cargo tauri build --bundles app -- --locked --no-default-features --features onnx
# bash scripts/build/unix/package.sh --reuse-frontend \
#   --app-bundle backend/target/release/bundle/macos/HiFiShifter.app
# 결과물은 두 가지: -unified.pkg(구성 요소 선택 설치 마법사)와 -uninstaller.zip(Uninstall HiFiShifter.app);
# 설치 마법사 문구와 .lproj 페이지는 scripts/release/build-macos-pkg.mjs가 frontend/src/i18n에서 생성합니다.

# Windows: 통합 설치 관리자(App + VST3 + 모델 라이브러리) + 포터블 ZIP, 결과물은 모두 dist\
.\build.bat

# VST3만 / App만 / 설치 관리자만 다시 패키징
.\build.bat -Target Plugin
.\build.bat -Target App
.\build.bat -Target Installer
```

AppImage에 포함할 내용은 `scripts/build/linux-appimage.sh` 한곳에서 통합 결정되며 로컬과 빌드 파이프라인이 동일한 로직을 공유합니다. 먼저 **호스트가 제공해야 하는** WebKitGTK / GStreamer / GL / Wayland 라이브러리를 번들에서 제거하고, `ldd`로 실행 파일이 실제로 호스트의 사본을 참조하는지 검증한 뒤 다시 패키징합니다. 로컬에서는 기본적으로 헤드리스 명령줄 기동 스모크 테스트도 한 번 수행하며, CI는 빌드만 하고 `HIFISHIFTER_SKIP_SMOKE=1`로 스모크 테스트를 건너뜁니다. 개별 단계를 따로 재사용하려면 `bash scripts/build/linux-appimage.sh package <Tauri 产物目录>`(또는 `verify <AppDir>`로 검증만)를 실행하세요.

`build.bat`을 더블 클릭하면 전체 빌드(통합 설치 관리자 + 포터블 패키지)가 수행됩니다. 인자는 `scripts/build/build.ps1`을 참고하세요.

`TAURI_UI_MODE` 환경 변수로 프런트엔드 시작 모드를 전환할 수 있습니다:

- `dev`: 개발 모드(기본값, Vite dev server 사용, 핫 리로드 지원)
- `build`: 빌드 모드(프런트엔드 정적 자산을 먼저 빌드한 뒤 시작)

Linux/macOS(bash/zsh):

```bash
cd backend
TAURI_UI_MODE=build cargo tauri dev
```

Windows PowerShell:

```powershell
cd backend
$env:TAURI_UI_MODE='build'; cargo tauri dev
```

**참고:** 첫 컴파일에는 긴 시간이 걸리므로 기다려 주세요.

**코드 스타일 및 포맷팅**: 프런트엔드는 Prettier가 관장합니다(`frontend/` 내 `npm run format` 및 `npm run format:check`; 저장소 수준 `scripts/`는 루트 `.prettierrc.json`과 `format:scripts` 게이트가 관장). Rust는 `cargo fmt`가 관장합니다(workspace와 `backend/hfs-gui` 두 기준). **CI workflow의 yml은 의도적으로 Prettier 범위에서 제외됩니다**: YAML 재배치가 GitHub Actions 표현식(`${{ }}`) 및 여러 줄 run 스크립트와 잘 어울리지 않기 때문이며, 결정 기록은 루트 `.prettierignore`의 머리 주석에 있습니다.

### 5. GPU 가속

HiFiShifter는 지원되는 플랫폼에서 자동으로 GPU 추론 가속을 활성화합니다. 메뉴 표시줄의 **추론 장치**에서 Auto / CPU / GPU를 선택하고 **벤치마크 실행...**으로 각 장치의 추론 지연 시간을 비교할 수 있습니다.

| 플랫폼                      | GPU 기술                     | 설명                                                              |
| ------------------------------- | -------------------------------- | --------------------------------------------------------------------- |
| Windows x86_64 / ARM64      | DirectML (DirectX 12)        | 성숙하고 안정적인 GPU 경로, NVIDIA / AMD / Intel Arc 지원         |
| macOS ARM64 (Apple Silicon) | CoreML + WebGPU (Dawn/Metal) | CoreML은 Apple Neural Engine을 활용, WebGPU는 보조 GPU 백엔드     |
| macOS x86_64 (Intel)        | —                            | CPU 전용(ort-tract 대체 백엔드 사용)                              |
| Linux x86_64                | WebGPU (Dawn/Vulkan)         | Dawn이 Vulkan API로 GPU를 사용하며 GPU가 없으면 CPU로 자동 폴백   |
| Linux ARM64                 | —                            | CPU 전용(해당 타깃용 사전 빌드 WebGPU ONNX Runtime 바이너리 없음) |

> **참고**: Windows에서는 아직 WebGPU를 활성화하지 않습니다. Dawn/D3D12 백엔드가 일부 GPU / 드라이버 조합에서 네이티브 크래시 위험이 있습니다. DirectML이 Windows에서 성숙하고 안정적인 GPU 경로입니다.

ONNX Runtime 바이너리는 ort crate가 `download-binaries` 기능으로 빌드 시 자동 다운로드하므로 수동 설치가 필요하지 않습니다. GPU 제공자(DirectML / WebGPU / CoreML) 코드는 대상 플랫폼에 따라 컴파일 시 자동으로 활성화되므로 추가 `--features` 플래그가 필요하지 않습니다.

**WSL2 사용자**:

- WSL2는 Linux 하위 환경에 하드웨어 Vulkan을 노출하지 않습니다. WebGPU/Dawn은 Lavapipe(CPU 소프트웨어 렌더링)만 사용할 수 있어 성능이 매우 떨어집니다. GPU 가속이 필요하면 Windows 네이티브 버전(DirectML)을 사용하세요.
- FUSE 지원이 없어 Tauri bundler의 linuxdeploy 단계가 실패할 수 있습니다(오류: `failed to run linuxdeploy`). 이는 WSL2의 알려진 제한이며 실제 AppImage 결과물에는 영향을 주지 않습니다 — AppDir은 `target/release/bundle/appimage/`에 올바르게 조립되어 있습니다. `APPIMAGE_EXTRACT_AND_RUN=1`을 설정한 뒤 `appimagetool`을 수동으로 실행해 패키징할 수 있습니다. 실제 Linux 머신이나 CI에서는 이 문제가 발생하지 않습니다.

### 6. 로컬 검증

GitHub Actions는 빌드와 패키징만 수행하며 **단위 테스트와 정적 게이트는 실행하지 않습니다**. 커밋 전에 로컬에서 다음을 실행하세요:

```bash
python scripts/checks/run-fast-gates.py      # 19개 플랫폼 간 빠른 정적 게이트
python scripts/checks/verify-changed.py --run # 변경 범위에 따라 단위 테스트 및 타입 검사 실행
```

Windows에서는 `python`을 `py -3`으로 바꾸거나 그대로 `python`을 실행하세요. 자세한 테스트 진입점은 [docs/testing.md](../testing.md) 및 [docs/ci.md](../ci.md)를 참고하세요.

## 로그 및 문제 해결

앱은 **도움말 → 로그 상세 수준** 하위 메뉴에서 네 가지 단일 선택 항목(없음 / 낮음 / 중간 / 높음, 공장 기본값은 `低`)을 제공합니다. 1단계 메뉴에는 현재 수준을 담은 한 줄만 표시되며, 펼치면 이 네 항목만 나타납니다. 변경은 즉시 적용되며 App을 다시 시작하거나 DAW를 다시 열 필요가 없습니다. 독립 실행형 App과 플러그인은 동일한 설정과 로그 디렉터리를 공유하지만 서로 다른 파일 이름을 사용합니다.

| 수준       | 내용                                                                                                                                    |
| -------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| 없음       | 엄격히 출력 없음: 로그 파일 / 디렉터리를 만들지 않고, stderr를 가로채지 않으며, 콘솔에 에코하지 않고, 프런트엔드가 오류를 보고하지 않음 |
| 낮음(기본) | 장애 신호: panic, 명령 실패, 호스트 거부, 리소스 누락, 프런트엔드 예외                                                                  |
| 중간       | 낮음 + 세션 경계, 사용자 작업, 주요 수명 주기, 설정 변경, 진단 내보내기                                                                 |
| 높음       | 중간 + 콜백 / 블록 단위 추적, ORT / 렌더 캐시 상세, 프런트엔드 개발 진단(여전히 속도 제한)                                              |

`无`을 선택한 뒤에도 도움말 메뉴에서 설정을 읽어 다시 바꿀 수 있습니다. 수준이 시작 인수나 환경 변수로 덮어써진 경우 하위 메뉴의 네 단일 선택 항목은 비활성화됩니다.

로그 파일은 시스템 표준 로그 디렉터리에 기록됩니다:

| 시스템  | 로그 디렉터리                      |
| ----------- | -------------------------------------- |
| Windows | `%LOCALAPPDATA%\HiFiShifter\logs`  |
| macOS   | `~/Library/Logs/HiFiShifter`       |
| Linux   | `$XDG_STATE_HOME/HiFiShifter/logs` |

- 앱 내 **도움말 → 로그 폴더 열기**로 로그 위치를 바로 열 수 있고, **도움말 → 진단 정보 내보내기...**로 진단 패키지(시스템 정보 + 전체 로그 + 추론 장치 벤치마크 결과)를 한 번에 생성할 수 있으니 이슈 제출 시 첨부하세요.
- 로그는 크기 기준으로 자동 순환됩니다: 파일당 상한 8 MiB, `低/中`은 이전 파일 3개, `高`는 5개를 보관하며, 각 줄에는 길이 상한이 있고 버퍼링 기록으로 I/O 증폭을 줄입니다.
    - 고빈도로 반복되는 오류 / 경고는 자동으로 속도 제한됩니다: 동일 위치의 로그는 기본적으로 10초당 최대 한 줄만 출력되며, 억제된 건수는 다음 출력 전에 `[throttled]` 요약 줄로 기록됩니다.
- 프런트엔드와 백엔드 오류가 모두 동일한 로그 파일에 통합 기록되어 시간축으로 대조하며 문제를 추적할 수 있습니다.

고급 옵션:

- 시작 인수 `--log-file=<path>`: 로그를 지정한 경로에 기록합니다. `--log-file=-`은 파일 로그를 명시적으로 끕니다.
- 시작 인수 `--log-verbosity=off|low|medium|high` 또는 환경 변수 `HIFISHIFTER_LOG_VERBOSITY`: 문제 해결 시 UI 설정을 덮어씁니다(우선순위 최상).
- 이전 환경 변수 `HIFISHIFTER_LOG=off|error|warn|info|debug|trace`도 호환되며 순서대로 없음 / 낮음 / 낮음 / 중간 / 높음 / 높음으로 매핑됩니다.
- 환경 변수 `HIFISHIFTER_LOG_DIR`: 기본 로그 디렉터리를 덮어씁니다.
- 환경 변수 `HIFISHIFTER_GDK_BACKEND=x11|wayland`: AppImage에서 기본으로 강제되는 `x11`을 덮어씁니다. Wayland 데스크톱에서 화면 확대가 흐릿하거나 입력기 문제가 있으면 `wayland`를 시도해 보세요.
- 환경 변수 `HIFISHIFTER_SAFE_GL=1`: GPU 드라이버 문제로 화면이 뜨지 않을 때 WebKit 컴포지터를 끄고 소프트웨어 렌더링을 강제합니다(화면은 표시되지만 그리기가 느려집니다).
- 시작 로그에는 항상 두 줄의 그래픽 진단이 남습니다: `[linux] session:`(GTK 백엔드 / `DISPLAY` / `WAYLAND_DISPLAY` / AppImage 여부)과 `[linux] egl:`(EGL vendor 및 버전). 그래픽 관련 이슈를 제출할 때 이 두 줄을 첨부하세요.
- 터미널에서 `HiFiShifter --benchmark` 실행: 추론 장치 벤치마크를 바로 실행하고 JSON 결과를 출력합니다.

### 데이터 디렉터리

로그 외의 사용자 데이터 위치는 다음과 같습니다(독립 실행형 App과 플러그인이 동일한 디렉터리 세트를 공유합니다):

| 용도                                     | Windows                                     | macOS                                                      | Linux                                                                                        |
| -------------------------------------------- | ----------------------------------------------- | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| 설정                                     | `%APPDATA%\HiFiShifter`                     | `~/Library/Application Support/HiFiShifter`                | `$XDG_CONFIG_HOME/HiFiShifter`(기본 `~/.config/HiFiShifter`)                                 |
| 캐시(파형 / 전체 렌더)                   | `%LOCALAPPDATA%\HiFiShifter\cache`          | `~/Library/Caches/HiFiShifter`                             | `$XDG_CACHE_HOME/HiFiShifter`(기본 `~/.cache/HiFiShifter`)                                   |
| 저장되지 않은 세션의 가져온 미디어       | `%LOCALAPPDATA%\HiFiShifter\unsaved\<会话>` | `~/Library/Application Support/HiFiShifter/unsaved/<会话>` | `$XDG_DATA_HOME/HiFiShifter/unsaved/<会话>`                                                  |
| 공유 모델 라이브러리(설치 관리자가 기록) | `%PROGRAMDATA%\HiFiShifter\models\<版本>`   | `/Library/Application Support/HiFiShifter/models/<版本>`   | `$XDG_DATA_HOME/HiFiShifter/models/<版本>` 또는 `/usr/local/share/HiFiShifter/models/<版本>` |

- 저장된 프로젝트의 가져온 미디어는 프로젝트 파일 옆의 `<工程名>_media` 디렉터리에 들어 있으므로 프로젝트와 함께 복사하면 됩니다.
- 이전 버전에서 업그레이드하면 첫 실행 시 기존 `com.arounder.hifishifter` 디렉터리를 새 위치로 자동 이동합니다. 새로 이동한 디렉터리와 기존 디렉터리가 동시에 있으면 **병합하지 않고**(양쪽을 그대로 유지) 로그에 안내 한 줄을 기록합니다.

## 문서

- 사용자 매뉴얼: [简体中文](USERMANUAL.md) · [繁體中文](USERMANUAL_zh-TW.md) · [English](USERMANUAL_en.md) · [日本語](USERMANUAL_ja.md) · [한국어](USERMANUAL_ko.md)

스크립트 및 자동화용:

- 헤드리스 명령줄(Headless CLI, `hifs`): [docs/headless-cli.md](../headless-cli.md)
- 헤드리스 명령줄 스크립트 가이드: [docs/headless-scripting.md](../headless-scripting.md)
- Headless Agent 프로토콜: [docs/headless-agent-protocol.md](../headless-agent-protocol.md)

개발자용:

- 확장(Extension) API: [docs/extension-api.md](../extension-api.md)
- UI 문구 스타일 가이드(i18n Style Guide): [docs/i18n/style-guide.md](style-guide.md)
- MCP / Agent 문서 거버넌스 및 언어 정책: [docs/documentation-governance.md](../documentation-governance.md)
- 모델 가중치(가져오기 및 배포): [docs/models.md](../models.md)

## 감사의 말

이 프로젝트는 다음 오픈 소스 라이브러리의 코드 또는 모델 구조를 사용합니다:

- [WORLD](https://github.com/mmorise/World) - 고품질 음성 분석 및 합성 시스템
- [SoundTouch](https://www.surina.net/soundtouch/) - 오디오 타임 스트레치 및 피치 시프트 라이브러리(LGPL)
- [Signalsmith Stretch](https://github.com/Signalsmith-Audio/signalsmith-stretch) - 고품질 오디오 타임 스트레치 라이브러리(MIT)
- [VocalShifter Library (vslib)](https://ackiesound.ifdef.jp/) - 음성 분석 및 합성 라이브러리
- [SingingVocoders](https://github.com/openvpi/SingingVocoders) - 노래 합성 보코더(OpenVPI)
- [HiFi-GAN](https://github.com/jik876/hifi-gan) - 고충실도 생성적 적대 신경망(GAN) 보코더
- [vocal-remover (hnsep)](https://github.com/stakira/vocal-remover) - 하모닉 / 노이즈 분리 모델(하모닉 분리에 사용)

## License

이 프로젝트의 창작 코드는 [MIT License](../../LICENSE)에 따라 배포됩니다. 배포물에는 서드파티 구성 요소의 라이선스 전문과 고지를 함께 동봉하며,
[`licenses/`](../../licenses/README.md)를 참고하세요: SoundTouch(LGPL-2.1, 동적 링크, 수정되지 않은 업스트림 버전),
ARA SDK 등(Apache-2.0), DiffSinger 보코더 가중치(CC BY-NC-SA 4.0, 비상업적 용도 전용).
[LICENSE](../../LICENSE)의 Third-Party Notices가 전체 구성 요소 목록입니다.
