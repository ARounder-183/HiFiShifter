# HiFiShifter

[简体中文](../../README.md) | [繁體中文](README_zh-TW.md) | [English](README_en.md) | [日本語](README_ja.md) | [한국어](README_ko.md)

HiFiShifter はグラフィカルなボーカル編集・合成ツールです。マルチトラックのオーディオクリップ処理をサポートし、トラックグループ単位で複数のボコーダーを使用してボーカルのピッチ補正やパラメータ調整を行い、人力 VOCALOID 制作における拼調（編集と調声）を一体化します。

**現在このプロジェクトは開発反復中であり、全経路のテストは完了していません。多くのバグや不安定な問題が存在する可能性があります。**

![プレビュー](../preview.png)

HiFiShifter は、共通の Rust オフラインカーネルとフロントエンド画面を共有する 4 つの利用形態を提供します：

- **スタンドアロン App**：マルチトラックタイムライン、パラメータエディタ、内蔵ファイルブラウザー、録音、MIDI 編集を備え、オフラインでスプライシングと調声を完結できます。
- **VST3 / ARA2 プラグイン**：REAPER などの DAW 内で ARA2 によってホストのオーディオを読み込み、編集結果をホストプロジェクトへ直接同期します。REAPER Take のピッチエンベロープのインポート / エクスポートにも対応します。
- **CLAP プラグイン**：同じエディターのインサートエフェクト形態。ホストが ARA を提供しない場合、ツールバーの「キャプチャ」ボタンでホストの再生内容を録音できます。
- **ヘッドレスコマンドライン `hifs`**：プロジェクトファイルのスクリプト編集、バッチ処理、レンダリングを行え、ローカル MCP サービスとしても動作します。

## インストール

[Releases](https://github.com/ARounder-183/HiFiShifter/releases) ページから、お使いの OS とアーキテクチャに対応したインストーラーをダウンロードしてください。

- **Windows**：NSIS インストーラー（`installer`）またはポータブル版アーカイブ（`portable`）で、x86_64 と arm64 を提供します。インストーラーはスタンドアロン App、VST3/CLAP プラグイン、全マシン共有のモデルライブラリを一度にインストールします。
- **macOS**：`macos-universal` の 3-in-1 `.pkg`（Intel と Apple Silicon 共通）で `/Applications/HiFiShifter.app`、VST3/CLAP プラグイン、共有モデルライブラリをインストールします。インストールウィザードでは必要なプラグイン形式だけを選択でき、App とモデルライブラリは必須です。インストール後は `/Applications/Uninstall HiFiShifter.app` で App、プラグイン、モデルライブラリ、キャッシュをワンクリックで削除できます（同じバージョンの `-uninstaller.zip` も併せて公開されます）。プロジェクト、音声ファイル、設定には触れません。パッケージは未署名のため、初回インストール時に手動で許可する必要があります。「ファイルが破損しています」と表示された場合は、[ユーザーマニュアル](USERMANUAL_ja.md#一インストール)の手順に従ってください。
- **Linux**：ディストリビューションごとのネイティブパッケージ（x86*64 / arm64）を提供します。Debian/Ubuntu では `.deb` を `sudo apt install ./hifishifter*.deb`、またはファイルマネージャーでダブルクリックしてソフトウェアセンターから開いてください。Fedora/RHEL では `.rpm` を `sudo dnf install ./hifishifter*.rpm` でインストールします。ダウンロードには 5 つのパッケージがあります —— `hifishifter`（本体とデスクトップ項目）、`hifishifter-models`（共有モデルライブラリ）、`hifishifter-vst3`、`hifishifter-clap`、`hifs`（オプションの Headless CLI、コマンド名は `hifs`）。まとめてインストールすれば完了で、プラグインは `/usr/lib/vst3` と `/usr/lib/clap` に入ります。インストール後に DAW でプラグインを再スキャンしてください。アンインストールは `sudo apt remove hifishifter hifishifter-vst3 hifishifter-clap`（モデルライブラリはその後 `apt autoremove` で削除されます）または対応する `dnf remove` です。設定、プロジェクト、ご自身で追加したモデル（`~/.local/share/HiFiShifter/models-user`）は削除されません。該当するパッケージがないディストリビューションでは、ポータブル版 `HiFiShifter*...\_linux-<アーキテクチャ>-portable.tar.xz` を使用します。展開後に `./install-user.sh` を実行すると現在のユーザー向け（`~/.local`、`~/.vst3`、`~/.clap`、`--yes` で無人実行）にすべてインストールでき、`~/.local/bin/hifishifter-uninstall` でアンインストールできます。パッケージ内の AppImage を直接実行することもできます。ネイティブパッケージは依存関係を宣言します。AppImage とポータブル版はホスト側に `webkit2gtk-4.1` を要求します（Arch/CachyOS、Ubuntu 24.04+、Fedora 39+、Debian 13+ などで提供済み。Ubuntu 22.04 は `webkit2gtk-4.0` のみのため非対応）。

**VST3 / ARA2 と CLAP プラグイン**：3 プラットフォームのインストーラーに VST3 と CLAP プラグインが含まれます。REAPER では VST3 を ARA2 の埋め込みインターフェースとして使用してください（現在は主に REAPER で検証済み）。CLAP プラグインは同じエディターのインサートエフェクト形態で、REAPER ではキャプチャモードで動作します。インストール方法、実行時依存、既知の制限については、[ユーザーマニュアル](USERMANUAL_ja.md#九dawホスト向け-vst3clap-プラグイン)のプラグイン章を参照してください。

GPU アクセラレーション：Windows では DirectML（DirectX 12）、macOS（Apple Silicon）では CoreML + WebGPU、Linux x86_64 では WebGPU（Dawn/Vulkan）を使用し、その他のプラットフォームでは CPU にフォールバックします。アプリ内の `オプション → 推論デバイス` でデバイスを切り替え、ベンチマークを実行できます。

## 基本原理

HiFiShifter は UTAU に類似したオフラインレンダリング方式を使用し、タイムライン上の各オーディオクリップを処理・レンダリング・キャッシュしてから再生システムへ送り込みます。そのため短いクリップほど処理効率が高くなります。

HiFiShifter は統一されたレンダリングインターフェースを提供し、今後のアルゴリズム追加を容易にしています。

## 推奨ワークフロー

推奨するワークフローは次の通りです：

1. 他の DAW やスライスソフトウェアで、人力ボーカルに必要な短いクリップ音源を準備する
2. HiFiShifter でオーディオのスプライシングと調声を完了する

すでに REAPER で作業している場合は、[VST3 / ARA2 プラグイン](USERMANUAL_ja.md#九dawホスト向け-vst3clap-プラグイン)を使って REAPER プロジェクト内でそのままスプライシングと調声を完了でき、オーディオをスタンドアロン App へ改めてインポートする必要はありません。

もちろん、HiFiShifter は他のソフトウェアのプロジェクトからの移行を容易にする以下の操作もサポートしています：

1. VocalShifter プロジェクトを直接開く。
2. Reaper プロジェクトを直接開く。
3. VocalShifter クリップボードの内容を解析し、VocalShifter のパラメータを HiFiShifter のパラメータ領域に貼り付ける。
4. Reaper クリップボードの内容を解析し、Reaper の Items を HiFiShifter に直接貼り付ける。

## 機能紹介

### レイアウト紹介

HiFiShifter は大きく上部のトラックパネルと下部のパラメータパネルに分かれます。トラックパネルはオーディオクリップの処理を、パラメータパネルはオーディオのパラメータ調整を担当します。各パネルはドッキング・フロート・再配置が可能です（`表示 → ウィンドウ / レイアウト`）。

### トラックパネル

HiFiShifter は基本的に完成したトラックパネルとオーディオクリップ機能を提供します。操作は多くの現代的な DAW に似ています。

#### オーディオのインポート

HiFiShifter は 3 つの方法でオーディオをインポートできます：

1. OS のファイルマネージャーからトラックへ直接ドラッグ＆ドロップする
2. ツールバーのフォルダーアイコンをクリックして内蔵ファイルブラウザーを開き、オーディオをトラックへドラッグする
3. `Ctrl + F` でクイック検索を開き、オーディオを選んでトラックへインポートする（クイック検索のファイルパスは内蔵ファイルブラウザーの現在のパスと同期しています）

#### オーディオの編集

- **グリッドスナップ**：クリップの移動 / トリミングは既定でグリッドにスナップします。`Shift` を押すと一時的にスナップを無効化できます。
- **トリミング / 伸縮範囲**：クリップの左右端をドラッグしてトリミングまたは延長します。
- **ストレッチ（Time Stretch）**：`Alt` + マウス左ボタンでクリップの左右端をドラッグするとオーディオをストレッチします。
- **内部オフセット（Slip-Edit）**：`Alt` + マウス左ボタンでクリップ本体をドラッグすると、クリップ内部の内容を左右にスライドできます。
- **フェードイン / フェードアウト**：クリップの左上隅 / 右上隅をドラッグしてフェードイン / フェードアウトの長さを調整します。クロスフェードとフェードカーブの編集にも対応します。
- **ゲイン（dB）**：クリップ左上隅のノブを上下にドラッグしてゲインを調整します。クリップ右上隅に現在の dB が表示されます。
- **クリップのミュート（M）**：クリップ左上隅の `M` ボタンでそのクリップをミュートします。ミュートするとクリップ全体がグレーになります。
- **範囲選択（複数選択）**：タイムラインの空き領域でマウス右ボタンを押しながらドラッグすると、複数のクリップを範囲選択できます。
- **コピードラッグ**：`Ctrl` を押しながらクリップをドラッグすると、元のクリップをそのままにしてコピーを作成します（コピーはボタンを離した時点で確定します）。
- **グルー**：クリップを右クリックしてメニューから「グルー」を選択します（同一トラック上に 2 個以上のクリップが必要）。
- **分割**：クリップを選択して `S` を押すと、再生ヘッド位置で分割します。
- **コピー＆ペースト**：クリップを選択して `Ctrl + C` でアプリ内クリップボードへコピーします。`Ctrl + V` は「選択クリップのうち最も左の開始位置」を再生ヘッド位置に揃え、他のクリップは相対的な間隔を維持します。
- **その他**：Take 管理、グループ化、無音検出、リップル編集、テンポマップ（BPM / 拍子記号 / 音階）、メトロノームと録音。

特に注意すべき点として、トラックは入れ子に対応しており、あるトラックを別のトラックの下へドラッグして子トラックとすることでトラックグループを形成できます。このトラックグループは、次の調声作業で非常に役立ちます。

### パラメータパネル

HiFiShifter のパラメータパネルは、VocalShifter に近い操作感でパラメータを調整できるように設計されています。

なお、HiFiShifter のトラックには特別な `C` ボタンがあり、このボタンを押したトラックのオーディオのみが以降のパラメータ処理の対象になります。

調声では HiFiShifter はトラックグループ単位で動作し、ルートトラックの `C` をオンにすることで決定されます。1 つのトラックグループは 1 つのアルゴリズムと 1 組のパラメータラインを共有し、パラメータラインは位置に応じて各オーディオクリップへ適用されます。

HiFiShifter の各アルゴリズムには調整可能なパラメータが異なりますが、共通のパラメータはピッチです。

初回起動時、HiFiShifter はクリップのピッチ解析に少し時間を要します。解析完了後、パネルの実線はそのトラックグループ全体の現在のピッチ、破線は全体の元のピッチ、色付きの線は各クリップ自身の元のピッチを表します。

他のパネルもピッチパネルと同様ですが、各クリップ自身の元のピッチは表示されません。

パネル横の小さな目のアイコンで、非選択時のそのパネルの表示 / 非表示を切り替えられます。

パラメータエディタは描画 / 直線 / ビブラートツール、複数選択範囲の編集、ビブラートプリセット管理に対応し、子トラックでは `セント差` / `度数差` / `フォルマント差` を重ねてハーモニーを作成できます。MIDI は音高リファレンスブロック / MIDI クリップ / 音高パラメータ / テンポマップとしてインポートでき、MIDI クリップは内蔵の MIDI ノートエディターで直接編集でき、ピッチラインを MIDI としてエクスポートすることもできます。

### アルゴリズム

現在 HiFiShifter は 3 種類のアルゴリズムで処理をサポートしています。

#### World アルゴリズム

定番のボコーダーです。`ピッチ`、`ボリューム`、`ダイナミクス`、`パン` パラメータの編集に対応します。

#### PC-NSF-HiFiGAN

OpenVPI がオープンソースで公開している歌声特化の HiFi-GAN ボコーダー（画面のアルゴリズム一覧では `nsf-hifigan` と表示）で、既定のアルゴリズムです。`ピッチ`、`フォルマントシフト`、`ブレスゲイン`、`テンション`、`グロウル`、`ボリューム`、`ダイナミクス`、`パン` パラメータの編集に対応します。

なお、`ブレスゲイン`、`テンション`、`グロウル` の編集には `ハーモニック分離` スイッチを別途オンにする必要があります。オンにすると hnsep モデルでオーディオクリップの倍音 / ノイズ分離を行い、**レンダリングコストが増加します**（初回は各クリップごとに分離が必要なため、時間がかかることがあります）。オフの場合、これら 3 つのパラメータはグレーアウトされ、カーブは表示されたまま編集できず、合成にも関与しません。

#### Vslib

VocalShifter が提供するアルゴリズムライブラリ（画面のアルゴリズム一覧では `vslib` と表示）。`ピッチ`、`フォルマントシフト`、`ブレッシネス`、`ボリューム`、`ダイナミクス`、`パン`、`合成モード` パラメータの編集に対応します。

**Windows x86_64 版のみ利用可能**です。公式ライブラリの dll はファイル IO のみに対応するため、VocalShifter 本体と比べてメモリ上の PCM を一時 WAV に書き出して vslib に再解析させる必要があり、処理時間が長くなります。引き続きオフライン / プリレンダー方式であり、リアルタイムストリーミングには適していません。

トラックパネルとパラメータパネルの詳細な操作（フェード編集、スナップ設定、ビブラートプリセット、エクスポートや録音など）は[ユーザーマニュアル](USERMANUAL_ja.md)を参照してください。

### 相互運用、エクスポートなど

HiFiShifter は REAPER（`.rpp`）と VocalShifter（`.vshp` / `.vsp`）プロジェクトをインポートでき、REAPER と VocalShifter のクリップボードを双方向で読み書きします。一般的なオーディオ / 動画フォーマットのインポート（動画からは音声トラックを自動抽出）、プロジェクトと分離トラックの `wav` / `mp3` / `flac` でのエクスポート（サンプルレート、ビット深度、VBR / CBR、ID3 タグ、ディザ、プレースホルダーパスに対応）にも対応します。

さらに、内蔵ファイルブラウザーとクイック検索、ノートと操作履歴、自動バックアップ、多言語 UI（简体中文 / 繁體中文 / English / 日本語 / 한국어）、ライト / ダークテーマ、推論デバイスの選択とベンチマーク、ログからの診断情報エクスポート（[ログとトラブルシューティング](#ログとトラブルシューティング)を参照）を提供します。

## よく使うショートカット早見表

> ショートカットはすべてアプリ内の `オプション → キーボードショートカット...` でカスタマイズできます。下表は既定値です。macOS では `Ctrl` が `⌘`、`Alt` が `⌥` に対応します。macOS の Delete キーは `⌫` で、既定の Delete / Backspace ショートカットは `⌫` として動作します（`Fn+Delete` が前方削除）。

| 操作                                                    | ショートカット / マウス                                                                                                                                                              |
| :------------------------------------------------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 再生 / 一時停止（再生開始位置に戻らない）               | `Space`                                                                                                                                                                              |
| 再生 / 停止（再生開始位置に戻る）                       | `Enter`                                                                                                                                                                              |
| メトロノームの切り替え                                  | `K`                                                                                                                                                                                  |
| ビューのパン（タイムライン）                            | マウス中ボタンのドラッグ                                                                                                                                                             |
| タイムラインのスクロール                                | マウスホイール（2 軸自由スクロール）                                                                                                                                                 |
| 横 / 縦スクロール                                       | `Shift` / `Alt` + マウスホイール                                                                                                                                                     |
| 縦方向のズーム（トラック高さ / パラメータ軸）           | `Ctrl` + マウスホイール                                                                                                                                                              |
| 元に戻す / やり直す                                     | `Ctrl + Z` / `Ctrl + Shift + Z`（または `Ctrl + Y`）                                                                                                                                 |
| 切り取り / コピー / 貼り付け                            | `Ctrl + X` / `Ctrl + C` / `Ctrl + V`                                                                                                                                                 |
| 選択クリップを削除                                      | `Delete`                                                                                                                                                                             |
| クリップを分割（再生ヘッド位置）                        | `S`                                                                                                                                                                                  |
| グループ化 / グループ解除                               | `G` / `U`                                                                                                                                                                            |
| Take を循環切り替え                                     | `T`（`Shift + T` で前の Take）                                                                                                                                                       |
| 範囲選択（複数選択）                                    | タイムラインの空き領域でマウス右ボタンを押しながらドラッグ                                                                                                                           |
| コピードラッグ                                          | `Ctrl` を押しながらクリップをドラッグ                                                                                                                                                |
| ストレッチ / Slip 編集                                  | `Alt` を押しながらクリップの端 / 本体をドラッグ                                                                                                                                      |
| スナップの一時切り替え                                  | `Shift` を押しながらドラッグ                                                                                                                                                         |
| 新規プロジェクト / プロジェクトを開く                   | `Ctrl + N` / `Ctrl + Shift + O`                                                                                                                                                      |
| メディアファイルをインポート / オーディオをエクスポート | `Ctrl + O` / `Ctrl + E`                                                                                                                                                              |
| 保存 / 名前を付けて保存                                 | `Ctrl + S` / `Ctrl + Shift + S`                                                                                                                                                      |
| トラックを追加 / 録音                                   | `Ctrl + T` / `Ctrl + R`                                                                                                                                                              |
| モード切替（選択 / 描画）                               | `Tab`                                                                                                                                                                                |
| クイック検索                                            | `Ctrl + F`                                                                                                                                                                           |
| パラメータライン全体を上 / 下へ移動                     | `=` / `-`（選択範囲は `[` / `]`）、`Shift` で大幅移動、`Ctrl` で微調整                                                                                                               |
| パラメータエディタの複数選択範囲                        | `Ctrl` を押しながらドラッグで選択範囲を追加、既存の選択範囲をクリックで解除                                                                                                          |
| MIDI ノートエディターを開く                             | MIDI クリップをダブルクリック（または右クリックメニューから「MIDI を編集...」を選択）                                                                                                |
| MIDI ノート：描画 / 削除 / 選択                         | 空き領域を左ドラッグ = 描画；ノートをダブルクリックまたは `Alt` + 左ドラッグ = 削除；クリック = 選択、`Ctrl` クリック = 切り替え、`Shift` クリック = 範囲選択、右ドラッグ = 範囲選択 |
| MIDI ノート：移動 / コピー / スナップ無効               | ノートを左ドラッグ = 移動；`Ctrl` ドラッグ = コピー；`Shift` ドラッグ = スナップ無効                                                                                                 |
| MIDI スナップの切り替え                                 | ツールバーの磁石ボタン（左クリックで切り替え、右クリックで分割を選択）；タイムラインのスナップとは**互いに独立**                                                                     |
| 自動スクロールの切り替え                                | `F`（メインツールバーの自動スクロールボタンと同じ状態）                                                                                                                              |

完全なショートカットと修飾キーの一覧は、[ユーザーマニュアル](USERMANUAL_ja.md#三トラックインターフェース)またはアプリ内のショートカット設定を参照してください。

## Agent MCP とヘッドレスコマンドライン

### Agent MCP（ローカル Agent 接続）

HiFiShifter のスタンドアロン App はローカル MCP サービスとして動作し、MCP 対応の Agent からプロジェクトの確認、トラックや MIDI の編集、オフライン試聴、エクスポートができます。既定は読み取り専用で、接続と書き込みの権限は明示的に有効にする必要があります。アクセストークンは既定で無効で、設定で有効化できます。プラグインもプロセス単位の MCP Hub を提供し、現在の ARA ドキュメントや Capture セッションに対して制御された編集を行います。権限は target ごとに個別に付与され、App とはトークンや権限を共有しません。

1. **オプション → Agent MCP** を開き、「Agent の接続を許可」をオンにします。サービスはループバックアドレスのみで待ち受けます。優先ポート（既定 39393、0 で自動選択）、アクセストークン（既定で無効）、「HiFiShifter の起動時に MCP を自動で有効にする」は展開後の「詳細設定」にあります。
2. 「Agent に接続」欄で Agent の視覚的な MCP フォームに従って入力します：名前、起動コマンド、引数（ローカルコマンド）または URL、認証（URL）。フィールド横の「コピー」でそのまま貼り付けられます。「接続設定をコピー」で完全な JSON をコピーすることもできます（アクセストークン有効時は `Authorization: Bearer ...` ヘッダーを含み、無効時は `url` のみ）。stdio のみ対応のクライアントは「詳細設定」の「ローカルコマンド設定をコピー」を利用できます（App は `HiFiShifter --mcp-stdio`、プラグインは同梱の `hfs-mcp-bridge --mcp-plugin` を使用し、トークン有効時は自動的にトークンが付与されます）。
3. 既定は読み取り専用です。「Agent にプロジェクトの編集を許可」をオンにすると編集を許可します。「その他の権限...」ではさらに「Agent に再生と選択の制御を許可」「Agent に既存ファイルの上書きを許可」をオンにでき、「アクセスを許可するフォルダー」で試聴、エクスポート、`.mid` ファイルの読み書きを許可するディレクトリを指定できます。
4. 「詳細設定」の「ローカルサービスをテスト」をクリックします。メイン画面のステータスバーに Agent の接続中・編集中・レンダリング中が表示されます。Agent による変更はすべて元に戻す履歴に「Agent：...」として記録され、「元に戻す」で取り消せます。「Agent の接続を許可」をオフにするか App を終了すると接続は即座に無効になります。アクセストークンを有効にしている場合、再起動のたびに新しいトークンが発行されるため、設定をコピーし直してください。
5. 完全なツール、権限、安全境界を確認するには、Agent に `hfs_get_guide(topic="start")` を呼ばせるか、[MCP 使用説明](../mcp.md) と [API リファレンス](../mcp-api-reference.md) を参照してください。インストーラーにはローカルコピーと `skills/hfs-use` スクリプトも同梱されており、インストール後は **オプション → Agent MCP** の「MCP ドキュメントを開く」から開けます。

### ヘッドレスコマンドライン（`hifs`）

インストーラーでは `hifs` のインストールを選択できます。同じオフラインカーネル、MCP ツール契約、編集プランナーをウィンドウのないプロセスに移し、スクリプト編集、バッチ処理、レンダリングに使用します：

- `hifs flow` / `hifs batch`：1 つまたは複数のオーディオファイルに対し、内蔵またはカスタムのパラメータ化フローを実行するか、マニフェストに従ってツールステップを一括実行します。
- `hifs project new` / `hifs query` / `hifs edit`：新規プロジェクトの作成、タイムラインの問い合わせ、プロジェクト編集操作の適用。
- `hifs render` / `hifs preview`：ミックスオーディオのエクスポート、または試聴用クリップのレンダリング。
- `hifs mcp`：stdio またはローカル HTTP で共有 MCP サービスを提供します（`surface: "headless"`）。
- `hifs describe` / `hifs guide` / `hifs capabilities` / `hifs completions`：機械可読な能力一覧と内蔵ガイドの確認、シェル補完スクリプトの生成。

よく使うフローと機械可読な JSON エンベロープは [ヘッドレスコマンドラインマニュアル](../headless-cli.md) と [スクリプトガイド](../headless-scripting.md) に、Agent 向けの共通操作プロトコルは [Headless Agent プロトコル](../headless-agent-protocol.md) にあります。

## 開発

このセクションは開発者向けです。一般ユーザーはスキップしてください。

### 1. リポジトリのクローン

```bash
git clone https://github.com/ARounder-183/HiFiShifter.git
cd HiFiShifter
```

### 2. 依存関係のインストール

#### Windows

以下のツールがインストールされていることを確認してください：

- **Node.js**（推奨 20+、CI では 24）と npm
- **Rust ツールチェーン**（`rust-toolchain.toml` を参照）
- **Tauri 2 CLI**：`cargo install tauri-cli --version "^2"`
- **CMake**（SoundTouch ライブラリのビルドに必要）

ONNX Runtime (DirectML) は ort crate がビルド時に自動的にダウンロードします。追加設定は不要です。

`scripts/setup/install_deps_windows.ps1` を実行することもできます。Chocolatey で NSIS / CMake / LLVM をインストールし、tauri-cli を導入します（Chocolatey が事前にインストールされている必要があります）。

フロントエンドの依存関係をインストールします：

```bash
npm --prefix frontend install
```

#### macOS

```bash
chmod +x ./scripts/setup/install_deps_macos.sh
SKIP_FRONTEND=0 bash ./scripts/setup/install_deps_macos.sh
```

#### Linux

以下のツールがインストールされていることを確認してください：

- **Node.js**（推奨 20+、CI では 24）と npm
- **Rust ツールチェーン**（`rust-toolchain.toml` を参照。プロジェクトは rust-toolchain.toml で固定されたツールチェーンを使用します）
- **Tauri 2 CLI**：`cargo install tauri-cli --version "^2"`
- **CMake**、**pkg-config**、およびシステムビルドツール
- **GTK3、WebKit2GTK、ALSA** などの Tauri ランタイム開発ライブラリ（インストールスクリプトを参照）

ワンクリックインストールスクリプトを実行します：

```bash
chmod +x ./scripts/setup/install_deps_linux.sh
bash ./scripts/setup/install_deps_linux.sh
```

このスクリプトはシステム依存関係、Node.js（未インストールの場合）、appimagetool、フロントエンドの npm 依存関係を自動でインストールします。

フロントエンドの依存関係をインストールする（スクリプトを使わない場合）：

```bash
npm --prefix frontend ci
```

### 3. サードパーティのソースコード

サードパーティのソースコードは 2 種類に分かれます：

- **リポジトリに同梱（vendored）**：WORLD ボコーダー、Signalsmith Stretch（`signalsmith-linear` を含む）、vslib インポートライブラリは `backend/src-tauri/third_party/` にあり、クローン時点で揃うためビルド時にネットワークを必要としません。
- **ビルド時に取得**：SoundTouch（codeberg）は初回ビルド時に自動で浅いクローンされます。ARA / VST3 の 2 つの SDK（GitHub。ライセンスは本リポジトリの MIT とは異なり、**リポジトリには同梱されません**）は `scripts/env/plugin-sdks.json` で revision が固定され、`third_party/sdk/`（gitignore 対象）へダウンロードされます。VST3 プラグインの初回ビルド前に以下を 1 回実行してください：

```powershell
.\scripts\setup\prepare-plugin-sdks.ps1
```

このスクリプトは revision に従って浅いクローンを行い、リポジトリ + commit + tree の三重検証を実施します。繰り返し実行しても冪等です。キャッシュとミラーパスの唯一の情報源は `scripts/env/sdk-env.ps1`（ビルドに必要な `ARA_SDK_DIR` / `ARA_VST3_SDK_DIR` もここで定義）で、ビルドスクリプトと CI はいずれもそこから参照します。

#### ネットワークなし / GitHub に接続できない場合のビルド

ソース取得にリアルタイムの GitHub アクセスは不要です。ソースがローカル（キャッシュまたはミラー）にあれば、取得ステップは一切ネットワークに触れません。そのために**ローカル SDK ミラー** —— `ARA_SDK`、`vst3sdk`、`soundtouch` を含む丸ごとコピー可能なソースキャッシュ —— を用意しています：

```powershell
# 1) ネットワークに接続できるマシンでミラーを書き出す（既定 third_party/sdk-mirror、gitignore 対象）
.\scripts\setup\export-sdk-mirror.ps1
#    USB メモリ / ネットワーク共有へ直接書き出す場合：-MirrorDirectory E:\hfs-sdk-mirror

# 2) オフラインのマシンでミラーを指定してビルド（HIFISHIFTER_OFFLINE=1 で取得時の通信をすべて禁止）
$env:HIFISHIFTER_SDK_MIRROR = 'E:\hfs-sdk-mirror'
$env:HIFISHIFTER_OFFLINE = '1'
.\build.bat
```

`HIFISHIFTER_OFFLINE=1` は SDK 取得、SoundTouch の自動クローン、`cargo`（ローカル registry キャッシュを使用）のすべてに作用します。したがってオフラインビルドには、以前のオンラインビルドで残った Cargo 依存関係キャッシュと、インストール済みの `frontend/node_modules` も必要です。キャッシュまたはミラーが固定 revision と一致しない場合、取得ステップは git で通信を試みる前に高速で失敗し、実行すべきコマンドを表示します。

#### モデル重み（必要時に取得）

リポジトリにコミットされているのはマニフェスト `backend/src-tauri/resources/models/models.json` のみです。重み本体は release アセット `models-<マニフェストバージョン>.zip` として配布されます（サイズはマニフェストの `bytes` を基準とします。バージョンは内容ハッシュなので、誤ったバージョンを取得するとファイル単位の検証で即座に失敗します）。ビルドスクリプトが取得スクリプトを自動で呼びます。これは冪等で、揃っていればディレクトリ走査のみ行います：

```bash
python scripts/setup/fetch-models.py                # 無ければ取得
python scripts/setup/fetch-models.py --check        # 確認のみ
python scripts/setup/fetch-models.py --source DIR   # オフライン：既存のモデルディレクトリからコピー
python scripts/setup/fetch-models.py --fetch-game    # GAME 音符チャンク重み（任意）
```

`HIFISHIFTER_MODELS_BASE_URL` でミラーサイトを指定できます。ユーザーはローカルデータディレクトリの `models-user` にカスタム重みを置いて該当ファイルを上書きすることもでき、マニフェストの変更や再パッケージ化は不要です。

### 4. 開発とビルド

```bash
# 開発モード（ホットリロード）
cd backend
cargo tauri dev

# リリースビルド
# Windows / macOS（既定 features：onnx + vslib）
cargo tauri build

# Linux AppImage（vslib は Windows のみのため、既定 feature を除外）
cargo tauri build --bundles appimage --config tauri.linux.x86_64.conf.json -- --no-default-features --features onnx  # x86_64
cargo tauri build --bundles appimage -- --no-default-features --features onnx  # arm64 (no dawn resource)
# または補助スクリプト：bash scripts/build/build-linux-appimage.sh

# Linux ネイティブパッケージ（deb + rpm）+ ポータブル版：
# HIFISHIFTER_EXTERNAL_MODELS=1 bash scripts/build/linux-appimage.sh package backend/target/release
# bash scripts/build/unix/package.sh --reuse-frontend \
#   --appimage backend/target/release/bundle/appimage/HiFiShifter_*.AppImage
# 生成物は dist/HiFiShifter_v<バージョン>_<プラットフォーム>-packages/：deb 4 種、rpm 4 種、AppImage、ポータブル tar.xz、SHA256SUMS。
# パッケージ定義は scripts/release/linux-packages/、ポータブル版インストーラーは scripts/release/linux-portable/。

# macOS 3-in-1（.app + VST3/CLAP + 共有モデルライブラリ）：
# cargo tauri build --bundles app -- --locked --no-default-features --features onnx
# bash scripts/build/unix/package.sh --reuse-frontend \
#   --app-bundle backend/target/release/bundle/macos/HiFiShifter.app
# 生成物は 2 種類：-unified.pkg（コンポーネント選択付きインストールウィザード）と -uninstaller.zip（Uninstall HiFiShifter.app）。
# ウィザードの文案と .lproj ページは scripts/release/build-macos-pkg.mjs が frontend/src/i18n から生成します。

# Windows：統合インストーラー（App + VST3 + モデルライブラリ）+ ポータブル ZIP、生成物はすべて dist\
.\build.bat

# VST3 のみ / App のみ / インストーラーのみ再パッケージ
.\build.bat -Target Plugin
.\build.bat -Target App
.\build.bat -Target Installer
```

AppImage に含める内容は `scripts/build/linux-appimage.sh` が一箇所で決定し、ローカルとビルドパイプラインで同じロジックを共有します。まず **ホストが提供すべき** WebKitGTK / GStreamer / GL / Wayland などのライブラリをバンドルから除外し、`ldd` で実行ファイルがホスト側のコピーを参照していることを検証してから再パッケージします。ローカルでは既定でヘッドレスコマンドラインの起動スモークテストも行います。CI はビルドのみで、`HIFISHIFTER_SKIP_SMOKE=1` によりスモークテストをスキップします。個別の手順を再利用する場合は `bash scripts/build/linux-appimage.sh package <Tauri 生成物ディレクトリ>`（`verify <AppDir>` で検証のみ）を実行してください。

`build.bat` をダブルクリックすると完全なビルド（統合インストーラー + ポータブル版）が実行されます。パラメータは `scripts/build/build.ps1` を参照してください。

フロントエンドの起動モードは環境変数 `TAURI_UI_MODE` で切り替えられます：

- `dev`：開発モード（既定。Vite dev server を使用し、ホットリロードに対応）
- `build`：ビルドモード（フロントエンドの静的アセットを先にビルドしてから起動）

Linux/macOS（bash/zsh）：

```bash
cd backend
TAURI_UI_MODE=build cargo tauri dev
```

Windows PowerShell：

```powershell
cd backend
$env:TAURI_UI_MODE='build'; cargo tauri dev
```

**注意：** 初回コンパイルには非常に長い時間がかかります。しばらくお待ちください。

**コードスタイルとフォーマット**：フロントエンドは Prettier が管理します（`frontend/` 内で `npm run format` および `npm run format:check`、リポジトリ全体の `scripts/` はルートの `.prettierrc.json` と `format:scripts` ゲートが管理）。Rust は `cargo fmt` が管理します（workspace と `backend/hfs-gui` の 2 口径）。**CI workflow の yml は意図的に Prettier の対象外**です。YAML の並び替えが GitHub Actions の式（`${{ }}`）や複数行の run スクリプトと相性が良くないためで、判断の記録はルート `.prettierignore` の先頭コメントにあります。

### 5. GPU アクセラレーション

HiFiShifter は対応プラットフォームで自動的に GPU 推論アクセラレーションを有効にします。メニューバーの **推論デバイス（Inference Device）** で Auto / CPU / GPU を選択し、**ベンチマークを実行...（Run Benchmark）** で各デバイスの推論遅延を比較できます。

| プラットフォーム            | GPU 技術                     | 説明                                                                                |
| :-------------------------- | :--------------------------- | :---------------------------------------------------------------------------------- |
| Windows x86_64 / ARM64      | DirectML (DirectX 12)        | 成熟した安定した GPU パス。NVIDIA / AMD / Intel Arc に対応                          |
| macOS ARM64 (Apple Silicon) | CoreML + WebGPU (Dawn/Metal) | CoreML は Apple Neural Engine を活用。WebGPU は補助的な GPU バックエンド            |
| macOS x86_64 (Intel)        | —                            | CPU only（`ort-tract` 代替バックエンドを使用）                                      |
| Linux x86_64                | WebGPU (Dawn/Vulkan)         | Dawn が Vulkan API 経由で GPU を使用。GPU がない場合は自動的に CPU へフォールバック |
| Linux ARM64                 | —                            | CPU only（WebGPU ONNX Runtime のプリビルドバイナリがまだないため）                  |

> **注意**：Windows では WebGPU を有効にしていません。Dawn/D3D12 バックエンドが一部の GPU / ドライバの組み合わせでネイティブクラッシュを起こす恐れがあるためです。Windows では DirectML が成熟した安定した GPU パスです。

ONNX Runtime のバイナリは ort crate がビルド時に `download-binaries` 機能により自動でダウンロードするため、手動インストールは不要です。GPU プロバイダ（DirectML / WebGPU / CoreML）のコードはターゲットプラットフォームに応じてコンパイル時に自動で有効化され、追加の `--features` フラグは不要です。

**WSL2 ユーザー**：

- WSL2 は Linux サブ環境にハードウェア Vulkan を公開しません。WebGPU/Dawn は Lavapipe（CPU ソフトウェアレンダリング）しか使えず、性能が著しく低下します。GPU アクセラレーションが必要な場合は Windows ネイティブ版（DirectML）を使用してください。
- FUSE サポートがないため、Tauri bundler の linuxdeploy ステップが失敗することがあります（エラー：`failed to run linuxdeploy`）。これは WSL2 の既知の制限で、実際の AppImage 生成には影響しません —— AppDir は `target/release/bundle/appimage/` に正しく組み立てられています。`APPIMAGE_EXTRACT_AND_RUN=1` を設定してから手動で `appimagetool` を実行してパッケージ化できます。実際の Linux マシンや CI ではこの問題は起きません。

### 6. ローカル検証

GitHub Actions はビルドとパッケージングのみを行い、**単体テストと静的ゲートは実行しません**。コミット前にローカルで以下を実行してください：

```bash
python scripts/checks/run-fast-gates.py      # 19 項目のクロスプラットフォーム高速静的ゲート
python scripts/checks/verify-changed.py --run # 変更範囲に応じた単体テストと型チェック
```

Windows では `python` を `py -3` に置き換えるか、そのまま `python` を実行してください。詳細なテスト入口は [docs/testing.md](../testing.md) と [docs/ci.md](../ci.md) を参照してください。

## ログとトラブルシューティング

アプリは **ヘルプ → ログの詳細度** サブメニューに 4 段階の単一選択項目を提供します（なし / 低 / 中 / 高、出荷時の既定は「低」）。一級メニューには現在の段階を示す 1 行だけが表示され、展開するとこの 4 項目のみです。変更は App や DAW を再起動せず即座に反映されます。スタンドアロン App とプラグインは設定とログディレクトリを共有しますが、ファイル名は異なります。

| 段階       | 内容                                                                                                                                     |
| :--------- | :--------------------------------------------------------------------------------------------------------------------------------------- |
| なし       | 完全に無出力：ログファイル / ディレクトリを作成せず、stderr も引き継がず、コンソールへも出力せず、フロントエンドからエラーを報告しません |
| 低（既定） | 故障信号：panic、コマンド失敗、ホストによる拒否、リソース欠落、フロントエンド例外                                                        |
| 中         | 低 + セッション境界、ユーザー操作、重要なライフサイクル、設定変更、診断情報のエクスポート                                                |
| 高         | 中 + コールバック / ブロック単位のトレース、ORT / レンダーキャッシュの詳細、フロントエンド開発診断（引き続きレート制限あり）             |

「なし」を選択してもヘルプメニューから設定を読み直して元に戻せます。段階が起動引数または環境変数で上書きされている場合、サブメニューの 4 つの単一選択項目は無効になります。

ログファイルはシステム標準のログディレクトリに書き込まれます：

| システム | ログディレクトリ                   |
| :------- | :--------------------------------- |
| Windows  | `%LOCALAPPDATA%\HiFiShifter\logs`  |
| macOS    | `~/Library/Logs/HiFiShifter`       |
| Linux    | `$XDG_STATE_HOME/HiFiShifter/logs` |

- アプリ内で **ヘルプ → ログフォルダーを開く** からログの場所を直接開けます。**ヘルプ → 診断情報をエクスポート...** で診断パッケージ（システム情報 + 全ログ + 推論デバイスのベンチマーク結果）をワンクリックで生成でき、issue 提出時に添付できます。
- ログはサイズに応じて自動ローテーションされます：1 ファイルの上限は 8 MiB、「低 / 中」では履歴を 3 世代、「高」では 5 世代保持します。各行に長さ上限があり、バッファリング書き込みで I/O の増幅を抑えます。
    - 高頻度で繰り返されるエラー / 警告は自動的にスロットリングされます：同一箇所のログは既定で 10 秒に最大 1 件出力され、抑制された件数は次の出力前に `[throttled]` の集計行として追記されます。
- フロントエンドとバックエンドのエラーは同じ 1 つのログファイルに統一して記録されるため、時系列に沿って照合しながら調査できます。

詳細オプション：

- 起動引数 `--log-file=<path>`：ログを指定パスに書き込みます。`--log-file=-` でファイルログを明示的に無効化します。
- 起動引数 `--log-verbosity=off|low|medium|high`、または環境変数 `HIFISHIFTER_LOG_VERBOSITY`：トラブルシュート時に UI 設定を上書きします（最優先）。
- 旧環境変数 `HIFISHIFTER_LOG=off|error|warn|info|debug|trace` も互換のために残っており、順に なし / 低 / 低 / 中 / 高 / 高 へマップされます。
- 環境変数 `HIFISHIFTER_LOG_DIR`：既定のログディレクトリを上書きします。
- 環境変数 `HIFISHIFTER_GDK_BACKEND=x11|wayland`：AppImage で既定的に強制される `x11` を上書きします。Wayland デスクトップで拡大がぼやける / IME の問題が起きる場合は `wayland` を試してください。
- 環境変数 `HIFISHIFTER_SAFE_GL=1`：GPU ドライバに問題があり画面が起動しない場合に使用します。WebKit のコンポジターを無効にしてソフトウェア描画を強制します（画面は表示されますが、描画は遅くなります）。
- 起動ログには固定で 2 行のグラフィック診断が出力されます：`[linux] session:`（GTK バックエンド / `DISPLAY` / `WAYLAND_DISPLAY` / AppImage かどうか）と `[linux] egl:`（EGL の vendor とバージョン）。描画関連の issue を報告する際はこの 2 行を添付してください。
- ターミナルで `HiFiShifter --benchmark` を実行すると、推論デバイスのベンチマークを直接実行し、JSON 結果を出力します。

### データディレクトリ

ログ以外のユーザーデータは次の場所にあります（スタンドアロン App とプラグインは同じディレクトリを共有します）：

| 用途                                             | Windows                                           | macOS                                                            | Linux                                                                                                      |
| :----------------------------------------------- | :------------------------------------------------ | :--------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------- |
| 設定                                             | `%APPDATA%\HiFiShifter`                           | `~/Library/Application Support/HiFiShifter`                      | `$XDG_CONFIG_HOME/HiFiShifter`（既定 `~/.config/HiFiShifter`）                                             |
| キャッシュ（波形 / 全体レンダー）                | `%LOCALAPPDATA%\HiFiShifter\cache`                | `~/Library/Caches/HiFiShifter`                                   | `$XDG_CACHE_HOME/HiFiShifter`（既定 `~/.cache/HiFiShifter`）                                               |
| 未保存セッションのインポート素材                 | `%LOCALAPPDATA%\HiFiShifter\unsaved\<セッション>` | `~/Library/Application Support/HiFiShifter/unsaved/<セッション>` | `$XDG_DATA_HOME/HiFiShifter/unsaved/<セッション>`                                                          |
| 共有モデルライブラリ（インストーラーが書き込み） | `%PROGRAMDATA%\HiFiShifter\models\<バージョン>`   | `/Library/Application Support/HiFiShifter/models/<バージョン>`   | `$XDG_DATA_HOME/HiFiShifter/models/<バージョン>` または `/usr/local/share/HiFiShifter/models/<バージョン>` |

- 保存済みプロジェクトのインポート素材は、プロジェクトファイルの隣の `<プロジェクト名>_media` ディレクトリに置かれます。プロジェクトと一緒にコピーしてください。
- 旧バージョンからアップグレードすると、初回起動時に従来の `com.arounder.hifishifter` ディレクトリが新しい場所へ自動で移動されます。新旧のディレクトリが同時に存在する場合は**統合しません**（両方そのまま残します）し、ログに 1 行記録します。

## ドキュメント

- ユーザーマニュアル：[简体中文](USERMANUAL.md) · [繁體中文](USERMANUAL_zh-TW.md) · [English](USERMANUAL_en.md) · [日本語](USERMANUAL_ja.md) · [한국어](USERMANUAL_ko.md)

スクリプトと自動化向け：

- ヘッドレスコマンドライン（Headless CLI、`hifs`）：[docs/headless-cli.md](../headless-cli.md)
- ヘッドレスコマンドライン スクリプトガイド：[docs/headless-scripting.md](../headless-scripting.md)
- Headless Agent プロトコル：[docs/headless-agent-protocol.md](../headless-agent-protocol.md)

開発者向け：

- 拡張（Extension）API：[docs/extension-api.md](../extension-api.md)
- UI 文案スタイルガイド（i18n Style Guide）：[docs/i18n/style-guide.md](style-guide.md)
- MCP / Agent ドキュメント治理と言語戦略：[docs/documentation-governance.md](../documentation-governance.md)
- モデル重み（取得と公開）：[docs/models.md](../models.md)

## 謝辞

このプロジェクトは以下のオープンソースライブラリのコードまたはモデル構造を使用しています：

- [WORLD](https://github.com/mmorise/World) - 高品質な音声分析・合成システム
- [SoundTouch](https://www.surina.net/soundtouch/) - オーディオタイムストレッチ・ピッチシフトライブラリ（LGPL）
- [Signalsmith Stretch](https://github.com/Signalsmith-Audio/signalsmith-stretch) - 高品質オーディオタイムストレッチライブラリ（MIT）
- [VocalShifter Library (vslib)](https://ackiesound.ifdef.jp/) - 音声解析・合成ライブラリ
- [SingingVocoders](https://github.com/openvpi/SingingVocoders) - 歌声合成ボコーダー（OpenVPI）
- [HiFi-GAN](https://github.com/jik876/hifi-gan) - 高忠実度生成対敵ネットワーク（GAN）ボコーダー
- [vocal-remover (hnsep)](https://github.com/stakira/vocal-remover) - 倍音 / ノイズ分離モデル（ハーモニック分離に使用）

## License

本プロジェクトのオリジナルコードは [MIT License](../../LICENSE) の下で公開されています。リリース物にはサードパーティコンポーネントのライセンス全文と告知を同梱しており、
[`licenses/`](../../licenses/README.md) を参照してください：SoundTouch（LGPL-2.1、動的リンク、未改変の上流版）、
ARA SDK など（Apache-2.0）、DiffSinger ボコーダー重み（CC BY-NC-SA 4.0、非商用利用のみ）。
[LICENSE](../../LICENSE) の Third-Party Notices が完全なコンポーネント一覧です。
