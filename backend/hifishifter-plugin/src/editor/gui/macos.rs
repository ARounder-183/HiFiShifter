//! macOS 原语：子 `NSView` + `WKWebView`。
//!
//! 【为什么是"加一个子视图"而不是开窗口】宿主给的是它自己的 `NSView*`
//! （`kPlatformTypeNSView`，坐标是**逻辑点**）。我们在它里面放一个容器视图，
//! 容器里放 `WKWebView` —— 于是宿主的布局、缩放、隐藏、Tab 顺序全都照旧生效，
//! 我们不需要管任何窗口生命周期。
//!
//! 【为什么不跑自己的 run loop】`NSApplication` 已经在跑。回执泵挂在
//! `NSTimer`（20 ms，与 Windows 的 `WM_TIMER` 同频）上，加入
//! `NSRunLoopCommonModes` —— 默认模式在拖拽/菜单跟踪时会停，回执就会卡住。
//!
//! 【为什么用 `hfs-plugin://` 而不是 `file://`】三条硬理由：ES module 的跨源加载需要
//! 非公开偏好；`file://` 的 origin 是 opaque，`localStorage` 直接抛；CSP 里的
//! `'self'` 在 `file://` 下语义含混。见方案 `5.3`。

use super::client::{self, EditorClient};
use super::port::{EditorHost, EditorPort, GuiFidelity, NativeWindow};
use super::protocol;
use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{
    define_class, msg_send, AllocAnyThread, DefinedClass, MainThreadMarker, MainThreadOnly,
};
use objc2_app_kit::{
    NSAutoresizingMaskOptions, NSDragOperation, NSDraggingDestination, NSDraggingInfo,
    NSPasteboardType, NSPasteboardTypeFileURL, NSView,
};
use objc2_foundation::{
    NSArray, NSData, NSError, NSHTTPURLResponse, NSMutableDictionary, NSRunLoop,
    NSRunLoopCommonModes, NSString, NSTimer, NSURLRequest, NSURL,
};
use objc2_web_kit::{
    WKNavigation, WKNavigationAction, WKNavigationActionPolicy, WKNavigationDelegate,
    WKScriptMessage, WKScriptMessageHandler, WKURLSchemeHandler, WKURLSchemeTask,
    WKUserContentController, WKUserScript, WKUserScriptInjectionTime, WKWebView,
    WKWebViewConfiguration, WKWebsiteDataStore,
};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// 回执泵的节拍：与 Windows 的 `WM_TIMER`、Linux 的 `g_timeout_add` 同频。
const TICK: f64 = 0.02;

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);
static LIVE_VIEWS: AtomicUsize = AtomicUsize::new(0);

/// 脚本消息通道名。必须与 `gui/bridge.js` 里的 `messageHandlers.hfs` 一致。
const HANDLER: &str = "hfs";

// ─────────────────────── 四个 ObjC 小类 ───────────────────────
//
// 【为什么每个类只持有一个 `Rc<RefCell<EditorClient>>`】回调必须能找回判定状态，
// 而 Policy 是 `!Send` 的普通 Rust 结构。VST3 保证 `IPlugView` 与 WebKit 的
// 主线程回调都在同一线程上，所以 `Rc` 在这里是安全的；`MainThreadOnly` 把它钉在
// 类型层面（这类对象只能在主线程创建/使用）。

struct ScriptIvars {
    client: Rc<RefCell<EditorClient>>,
}
define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = ScriptIvars]
    struct HFSScriptHandler;

    unsafe impl NSObjectProtocol for HFSScriptHandler {}

    unsafe impl WKScriptMessageHandler for HFSScriptHandler {
        #[unsafe(method(userContentController:didReceiveScriptMessage:))]
        fn did_receive(&self, _controller: &WKUserContentController, message: &WKScriptMessage) {
            // 只接受主 frame 的字符串消息：与 Windows 的 `Source` 来源校验同义。
            // SAFETY: 两个访问器都只读；回调由 WebKit 在主线程上发出。
            let is_main_frame = unsafe { message.frameInfo().isMainFrame() };
            if !is_main_frame {
                return;
            }
            let body = unsafe { message.body() };
            let Ok(text) = body.downcast::<NSString>() else {
                return;
            };
            let text = text.to_string();
            if text.len() > protocol::MAX_MESSAGE_BYTES {
                return;
            }
            // 【为什么回调里什么都不做，只转给 Policy】与 Windows 的
            // `WebMessageReceived` 同一条纪律：UI 回调不得分析、推理、读文件或等待 worker。
            let client = self.ivars().client.clone();
            client::on_message(&client, &text);
        }
    }
);

struct NavigationIvars {
    client: Rc<RefCell<EditorClient>>,
}
define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = NavigationIvars]
    struct HFSNavigation;

    unsafe impl NSObjectProtocol for HFSNavigation {}

    unsafe impl WKNavigationDelegate for HFSNavigation {
        #[unsafe(method(webView:decidePolicyForNavigationAction:decisionHandler:))]
        fn decide(
            &self,
            _webview: &WKWebView,
            action: &WKNavigationAction,
            handler: &block2::Block<dyn Fn(WKNavigationActionPolicy)>,
        ) {
            let allowed = unsafe { action.request() }
                .URL()
                .and_then(|url| url.absoluteString())
                .is_some_and(|uri| protocol::is_allowed_navigation(&uri.to_string()));
            let policy = if allowed {
                WKNavigationActionPolicy::Allow
            } else {
                WKNavigationActionPolicy::Cancel
            };
            handler.call((policy,));
        }

        #[unsafe(method(webView:didFinishNavigation:))]
        fn did_finish(&self, _webview: &WKWebView, _navigation: &WKNavigation) {
            let client = self.ivars().client.clone();
            client.borrow_mut().on_page_ready();
        }

        /// `WKWebView` 的渲染进程崩溃（内存压力、GPU 进程重启）。**不要**自动 reload：
        /// 那会重放一整套 `plugin_health` 握手，用户看到界面闪一下并丢失当前选中。
        #[unsafe(method(webViewWebContentProcessDidTerminate:))]
        fn terminated(&self, _webview: &WKWebView) {
            let client = self.ivars().client.clone();
            client
                .borrow_mut()
                .mark_dead("the web content process terminated");
        }
    }
);

/// 容器视图：宿主的 `NSView` 里放它，它里面放 `WKWebView`。
///
/// 【为什么必须是子类】拖放要接 `NSDraggingDestination`，而那是 `NSView` 上的
/// **协议**方法 —— 普通的 `NSView` 实例不会响应它们。于是容器成了本模块里唯一
/// "有行为"的视图：它什么都不画，只负责把拖进来的文件翻译成 `native_drop` 事件。
///
/// 【为什么只认 `public.file-url` 的字符串形式】多文件要 `readObjectsForClasses:options:`
/// （一个 `NSArray<AnyClass>` + `NSArray` 的向下转型），而本地没有任何 macOS 可以验证
/// 那串类型体操。`public.file-url` 对 Finder 拖出的**每一个**文件都在，取第一条路径
/// 就能让"拖一个 wav 进来"成立 —— 拿不到就返回 `false`，与今天（完全没有拖放）
/// 一样，不会有更坏的形态。
/// 读取拖拽粘贴板里的第一个文件 URL。只读粘贴板，不做文件系统 I/O。
fn dragged_file_path(sender: &ProtocolObject<dyn NSDraggingInfo>) -> Option<String> {
    let pasteboard = sender.draggingPasteboard();
    // SAFETY: `NSPasteboardTypeFileURL` 是 AppKit 提供的常量字符串。
    let file_url_type = unsafe { NSPasteboardTypeFileURL };
    let text = pasteboard.stringForType(file_url_type)?;
    let url = NSURL::URLWithString(&text)?;
    let path = url.path()?;
    Some(path.to_string())
}

/// 把窗口坐标换算成 WebView 客户区 CSS 像素（左上角为原点）。
///
/// `NSDraggingInfo.draggingLocation()` 是窗口基座标（左下角原点）；容器视图未翻转，
/// 所以先用 `convertPoint:fromView:nil` 换到容器本地，再把 y 翻成顶左原点。
/// AppKit 的坐标是逻辑点，与 WebKit 的 CSS 像素一一对应，不乘 backingScaleFactor。
fn container_drag_position(
    view: &HFSContainerView,
    sender: &ProtocolObject<dyn NSDraggingInfo>,
) -> (f64, f64) {
    let point = view.convertPoint_fromView(sender.draggingLocation(), None);
    let bounds = view.bounds();
    (point.x, bounds.size.height - point.y)
}

/// 发一条 `native_file_drag` 事件。平台侧只翻译路径与坐标，不判断导入类型、
/// 不探时长、不写时间线。
fn post_native_file_drag(
    client: &Rc<RefCell<EditorClient>>,
    phase: &str,
    paths: Vec<String>,
    position: Option<(f64, f64)>,
) {
    let view_id = client.borrow().view_id.clone();
    let payload = match position {
        Some((x, y)) => serde_json::json!({
            "phase": phase,
            "paths": paths,
            "position": { "x": x, "y": y },
        }),
        None => serde_json::json!({ "phase": phase, "paths": paths }),
    };
    client.borrow_mut().post(serde_json::json!({
        "version": 1,
        "viewId": view_id,
        "event": "native_file_drag",
        "payload": payload,
    }));
}

struct ContainerIvars {
    client: Rc<RefCell<EditorClient>>,
}
define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[ivars = ContainerIvars]
    struct HFSContainerView;

    unsafe impl NSObjectProtocol for HFSContainerView {}

    unsafe impl NSDraggingDestination for HFSContainerView {
        #[unsafe(method(draggingEntered:))]
        fn dragging_entered(&self, sender: &ProtocolObject<dyn NSDraggingInfo>) -> NSDragOperation {
            crate::guard_ffi(NSDragOperation::Copy, || {
                let paths = dragged_file_path(sender).into_iter().collect::<Vec<_>>();
                let position = container_drag_position(self, sender);
                post_native_file_drag(&self.ivars().client, "enter", paths, Some(position));
                NSDragOperation::Copy
            })
        }

        #[unsafe(method(draggingUpdated:))]
        fn dragging_updated(&self, sender: &ProtocolObject<dyn NSDraggingInfo>) -> NSDragOperation {
            crate::guard_ffi(NSDragOperation::Copy, || {
                let paths = dragged_file_path(sender).into_iter().collect::<Vec<_>>();
                let position = container_drag_position(self, sender);
                post_native_file_drag(&self.ivars().client, "over", paths, Some(position));
                NSDragOperation::Copy
            })
        }

        #[unsafe(method(draggingExited:))]
        fn dragging_exited(&self, _sender: Option<&ProtocolObject<dyn NSDraggingInfo>>) {
            crate::guard_ffi((), || {
                post_native_file_drag(&self.ivars().client, "leave", Vec::new(), None);
            });
        }

        #[unsafe(method(performDragOperation:))]
        fn perform_drop(&self, sender: &ProtocolObject<dyn NSDraggingInfo>) -> bool {
            // 【为什么包一层立即执行的闭包】`define_class!` 把方法体内联进一个
            // `extern "C-unwind" fn ... -> Bool` 的 imp 函数，方法体里的 `return` 会从
            // **那个**函数返回 —— 于是 `return false` 被要求是 `Bool` 而不是 `bool`。
            // 闭包把 `return` 收回到自己的作用域，整个方法体就只剩一个 `bool` 表达式。
            crate::guard_ffi(false, || {
                let Some(path) = dragged_file_path(sender) else {
                    return false;
                };
                let paths = vec![path];
                let position = container_drag_position(self, sender);
                let client = self.ivars().client.clone();
                // 新通道：带坐标的 drop，供时间轴按落点/吸附导入。
                post_native_file_drag(&client, "drop", paths.clone(), Some(position));
                // 兼容旧前端/旧后端：保留 `native_drop`（无坐标，落到播放头）。
                let view_id = client.borrow().view_id.clone();
                client.borrow_mut().post(serde_json::json!({
                    "version": 1,
                    "viewId": view_id,
                    "event": "native_drop",
                    "payload": { "paths": paths },
                }));
                true
            })
        }
    }
);

struct SchemeIvars {
    root: std::path::PathBuf,
}
define_class!(
    #[unsafe(super(NSObject))]
    // 【为什么也标 MainThreadOnly】`WKURLSchemeHandler` 的回调由 WebKit 在主线程发出，
    // 而 `alloc(marker)` 这种构造方式只有 MainThreadOnly 的类才有 —— 标上它，构造与
    // 调用就都落在同一套约束里，不需要再写一个 `unsafe impl Send`。
    #[thread_kind = MainThreadOnly]
    #[ivars = SchemeIvars]
    struct HFSSchemeHandler;

    unsafe impl NSObjectProtocol for HFSSchemeHandler {}

    unsafe impl WKURLSchemeHandler for HFSSchemeHandler {
        #[unsafe(method(webView:startURLSchemeTask:))]
        fn start(&self, _webview: &WKWebView, task: &ProtocolObject<dyn WKURLSchemeTask>) {
            serve_asset(&self.ivars().root, task);
        }

        #[unsafe(method(webView:stopURLSchemeTask:))]
        fn stop(&self, _webview: &WKWebView, _task: &ProtocolObject<dyn WKURLSchemeTask>) {}
    }
);

/// 把 `hfs-plugin://local/<path>` 映射到 bundle 里的真实文件。
fn serve_asset(root: &std::path::Path, task: &ProtocolObject<dyn WKURLSchemeTask>) {
    let request = unsafe { task.request() };
    let Some(url) = request.URL() else {
        return;
    };
    let path = url.path().map(|path| path.to_string()).unwrap_or_default();
    let (status, mime, body) = match protocol::resolve_asset(root, &path) {
        Some(file) => match std::fs::read(&file) {
            Ok(bytes) => (200_i32, protocol::mime_for(&file), bytes),
            Err(error) => (
                500,
                "text/plain",
                format!("unreadable: {path} ({error})").into_bytes(),
            ),
        },
        // 【为什么给一条明确的 body 而不是静默失败】缺一个 asset 的包是最常见的
        // "打包漏了"，而空白响应会让它表现成"页面什么都不显示"。
        None => (404, "text/plain", format!("not found: {path}").into_bytes()),
    };
    let headers = NSMutableDictionary::<NSString, NSString>::new();
    // 【为什么要先绑到局部变量再 `&*`】`NSMutableDictionary::insert` 的键是泛型
    // `&CopiedKey`，解引用强转只对**具体类型**生效；直接写 `&NSString::from_str(..)`
    // 得到的是 `&Retained<NSString>`，而 `Retained` 既不是 `NSCopying` 也不是
    // `CopyingHelper`，于是报两条看着毫不相干的 trait 错误。
    let content_type = NSString::from_str("Content-Type");
    let content_length = NSString::from_str("Content-Length");
    let mime = NSString::from_str(mime);
    let length = NSString::from_str(&body.len().to_string());
    headers.insert(&*content_type, &mime);
    headers.insert(&*content_length, &length);
    let version = NSString::from_str("HTTP/1.1");
    // 【为什么状态码要显式转型】`statusCode:` 是 `NSInteger`（isize），我们算出来的是
    // `i32`；不转就是一条类型错误，而不是隐式提升。
    let response = NSHTTPURLResponse::initWithURL_statusCode_HTTPVersion_headerFields(
        NSHTTPURLResponse::alloc(),
        &url,
        status as objc2_foundation::NSInteger,
        Some(&version),
        Some(&headers),
    );
    // 初始化失败（URL 非法等）时不要往 task 上写半条响应：让它以失败收场，
    // 页面会拿到一个明确的网络错误，而不是一段看似成功的空数据。
    let Some(response) = response else {
        crate::gui_log_line(&format!("could not build a response for {path}"));
        return;
    };
    let data = NSData::from_vec(body);
    // SAFETY: 三个调用都发生在同一个 `WKURLSchemeTask` 生命周期内，且顺序正确
    // （先 response，再 data，最后 finish）。
    unsafe {
        task.didReceiveResponse(&response);
        task.didReceiveData(&data);
        task.didFinish();
    }
}

// ─────────────────────── 端口与视图 ───────────────────────

struct MacPort {
    webview: RefCell<Option<Retained<WKWebView>>>,
    closed: Cell<bool>,
}

impl EditorPort for MacPort {
    fn post_message(&self, text: &str) -> bool {
        if self.closed.get() {
            return false;
        }
        let webview = self.webview.borrow().clone();
        let Some(webview) = webview else {
            return false;
        };
        let script = NSString::from_str(&protocol::js_expression(text));
        // SAFETY: 回调只记日志；它不持有任何 Rust 借用。
        unsafe {
            let handler = RcBlock::new(move |_value: *mut AnyObject, error: *mut NSError| {
                if !error.is_null() {
                    crate::gui_log_line("page delivery failed");
                }
            });
            webview.evaluateJavaScript_completionHandler(&script, Some(&handler));
        }
        true
    }

    fn show_error(&self, text: &str) {
        crate::gui_log_line(&format!("Native editor error: {text}"));
        // WebKit 没有"画一个错误控件"的接口；把错误写进页面，用户至少能看到一行字。
        let webview = self.webview.borrow().clone();
        if let Some(webview) = webview {
            let text = text.replace('\\', " ").replace('\'', " ");
            let script = NSString::from_str(&format!(
                "document.title = 'HiFiShifter editor: {text}'; if (document.body) {{ document.body.textContent = 'HiFiShifter editor: {text}'; }}"
            ));
            unsafe {
                webview.evaluateJavaScript_completionHandler(&script, None);
            }
        }
    }

    fn close(&self) {
        self.closed.set(true);
        *self.webview.borrow_mut() = None;
    }
}

/// 宿主持有的句柄。只含一个 token —— 真实对象在 `VIEWS`（主线程 thread_local）里。
pub(super) struct MacHost {
    token: usize,
}

impl EditorHost for MacHost {
    fn fidelity(&self) -> GuiFidelity {
        GuiFidelity::Embedded
    }

    fn resize(&self, width: i32, height: i32) -> Result<(), String> {
        with_view(self.token, |view| {
            // 【为什么是逻辑点】`iplugview.h` 对 macOS 明写坐标是逻辑单位；
            // Windows/Linux 是物理像素。这里**不要**乘 `backingScaleFactor`。
            let size = objc2_foundation::NSSize {
                width: width as f64,
                height: height as f64,
            };
            view.container.setFrameSize(size);
            Ok(())
        })
        .unwrap_or(Ok(()))
    }

    fn focus(&self) -> Result<(), String> {
        with_view(self.token, |view| {
            // 让 `WKWebView` 自己成为第一响应者；不改变宿主窗口的 key 状态。
            if let Some(window) = view.webview.window() {
                let _ = window.makeFirstResponder(Some(&view.webview));
            }
            Ok(())
        })
        .unwrap_or(Ok(()))
    }

    fn forward_edit_key(&self, _key: char, _mods: i16, _down: bool) -> bool {
        // macOS 上键盘事件沿响应链直达 `WKWebView`，宿主不会先把 Ctrl+C 交给
        // `IPlugView::keyDown` —— 这条通路在本平台不存在（与 Linux 同）。
        false
    }

    fn host_tick(&self) {
        // 定时器就在主线程上，已经由 `NSTimer` 做过。
    }

    fn close(&self) {
        close_view(self.token);
    }
}

struct View {
    client: Rc<RefCell<EditorClient>>,
    port: Rc<MacPort>,
    container: Retained<HFSContainerView>,
    webview: Retained<WKWebView>,
    timer: Retained<NSTimer>,
    /// 委托对象必须被**我们自己**持有：`WKUserContentController` 与 `WKWebView` 的
    /// delegate 都是 `weak`（`addScriptMessageHandler` 除外，那是强引用）。
    delegates: Vec<Retained<AnyObject>>,
}

thread_local! {
    static VIEWS: RefCell<HashMap<usize, View>> = RefCell::new(HashMap::new());
}

fn with_view<T>(token: usize, action: impl FnOnce(&View) -> T) -> Option<T> {
    VIEWS.with(|views| views.borrow().get(&token).map(action))
}

impl MacHost {
    pub(super) fn attach(
        parent: NativeWindow,
        width: i32,
        height: i32,
        link: std::sync::Arc<crate::editor::routing::EditorLink>,
    ) -> Result<Self, String> {
        let marker = MainThreadMarker::new()
            .ok_or_else(|| "the editor view must be created on the main thread".to_string())?;
        let root = crate::editor::resources::frontend_directory()?;
        let token = NEXT_TOKEN.fetch_add(1, Ordering::Relaxed) as usize;

        let configuration = unsafe { WKWebViewConfiguration::new(marker) };
        // 【为什么用非持久 store】插件窗口的用户数据是**每进程临时**的（与 Windows 的
        // 每进程 profile 目录同义）：偏好靠后端配置文件持久化，WebView 自己不该往
        // 宿主的容器目录里写东西。
        unsafe {
            configuration.setWebsiteDataStore(&WKWebsiteDataStore::nonPersistentDataStore(marker));
        }
        let scheme = HFSSchemeHandler::alloc(marker).set_ivars(SchemeIvars { root: root.clone() });
        let scheme: Retained<HFSSchemeHandler> = unsafe { msg_send![super(scheme), init] };
        unsafe {
            configuration.setURLSchemeHandler_forURLScheme(
                Some(ProtocolObject::from_ref(&*scheme)),
                &NSString::from_str(protocol::SCHEME),
            );
        }

        let frame = objc2_foundation::NSRect {
            origin: objc2_foundation::NSPoint { x: 0.0, y: 0.0 },
            size: objc2_foundation::NSSize {
                width: width as f64,
                height: height as f64,
            },
        };
        // 判定状态先建：容器要把它的 `Rc` 塞进 ivars（拖放回调要用）。
        let client = EditorClient::open(link);
        let webview = unsafe {
            WKWebView::initWithFrame_configuration(WKWebView::alloc(marker), frame, &configuration)
        };
        let container = {
            let this = marker
                .alloc::<HFSContainerView>()
                .set_ivars(ContainerIvars {
                    client: client.clone(),
                });
            // SAFETY: `initWithFrame:` 是 `NSView` 的指定初始化器，this 已装好 ivars。
            let container: Retained<HFSContainerView> =
                unsafe { msg_send![super(this), initWithFrame: frame] };
            container
        };
        container.setAutoresizesSubviews(true);
        container.setAutoresizingMask(
            NSAutoresizingMaskOptions::ViewWidthSizable
                | NSAutoresizingMaskOptions::ViewHeightSizable,
        );
        webview.setAutoresizingMask(
            NSAutoresizingMaskOptions::ViewWidthSizable
                | NSAutoresizingMaskOptions::ViewHeightSizable,
        );
        // 只有登记过的类型才会触发 `draggingEntered:`；`public.file-url` 是 Finder 的
        // 标准类型（拖文件、拖目录都是它）。
        // SAFETY: 常量由 AppKit 提供；数组在本调用期间存活。
        unsafe {
            container.registerForDraggedTypes(&NSArray::<NSPasteboardType>::from_slice(&[
                NSPasteboardTypeFileURL,
            ]));
        }
        container.addSubview(&webview);
        let port = Rc::new(MacPort {
            webview: RefCell::new(Some(webview.clone())),
            closed: Cell::new(false),
        });
        let dyn_port: Rc<dyn EditorPort> = port.clone();
        {
            let mut state = client.borrow_mut();
            state.set_port(dyn_port);
            state.set_window(token);
        }

        // 消息通道 + 两份 document-start 脚本（桥接**先于** bootstrap）
        // SAFETY: 只读访问器；configuration 在本次调用期间存活。
        let controller = unsafe { configuration.userContentController() };
        let script_handler = HFSScriptHandler::alloc(marker).set_ivars(ScriptIvars {
            client: client.clone(),
        });
        let script_handler: Retained<HFSScriptHandler> =
            unsafe { msg_send![super(script_handler), init] };
        unsafe {
            controller.addScriptMessageHandler_name(
                ProtocolObject::from_ref(&*script_handler),
                &NSString::from_str(HANDLER),
            );
        }
        add_script(&controller, marker, BRIDGE);
        let boot = {
            let state = client.borrow();
            client::bootstrap_json(&state.link, &state.view_id)
        };
        add_script(
            &controller,
            marker,
            &format!("window.__HFS_PLUGIN_BOOTSTRAP__={boot};"),
        );

        // 导航策略
        let navigation = HFSNavigation::alloc(marker).set_ivars(NavigationIvars {
            client: client.clone(),
        });
        let navigation: Retained<HFSNavigation> = unsafe { msg_send![super(navigation), init] };
        unsafe {
            webview.setNavigationDelegate(Some(ProtocolObject::from_ref(&*navigation)));
        }

        // 20 ms 回执泵
        let weak = Rc::downgrade(&client);
        let block = RcBlock::new(move |_timer: NonNull<NSTimer>| {
            if let Some(client) = weak.upgrade() {
                client::tick(&client);
            }
        });
        let timer = unsafe { NSTimer::timerWithTimeInterval_repeats_block(TICK, true, &block) };
        // 【为什么加入 CommonModes】默认模式在拖拽/菜单跟踪时会停 —— 那时回执会卡住，
        // 而用户正按着鼠标拖片段。
        unsafe {
            NSRunLoop::mainRunLoop().addTimer_forMode(&timer, NSRunLoopCommonModes);
        }

        VIEWS.with(|views| {
            views.borrow_mut().insert(
                token,
                View {
                    client: client.clone(),
                    port: port.clone(),
                    container: container.clone(),
                    webview: webview.clone(),
                    timer,
                    delegates: vec![script_handler.into(), navigation.into(), scheme.into()],
                },
            );
        });
        LIVE_VIEWS.fetch_add(1, Ordering::AcqRel);

        // 挂到宿主给的父视图里。
        let parent = parent as *mut NSView;
        if parent.is_null() {
            return Err("parent is not a live NSView".into());
        }
        // SAFETY: `attached` 的 parent 由宿主保证在本次调用期间存活（VST3 契约）。
        let parent = unsafe { &*parent };
        parent.addSubview(&container);

        // 页面
        let url = NSURL::URLWithString(&NSString::from_str(protocol::PAGE_URL))
            .ok_or_else(|| "invalid editor page URL".to_string())?;
        unsafe {
            webview.loadRequest(&NSURLRequest::requestWithURL(&url));
        }
        crate::gui_log_line(&format!("wkwebview {token} created ({}x{})", width, height));
        Ok(Self { token })
    }
}

fn add_script(controller: &WKUserContentController, marker: MainThreadMarker, source: &str) {
    // SAFETY: 脚本对象只在 documentStart 注入到主 frame；字符串在调用期间存活。
    unsafe {
        let script = WKUserScript::initWithSource_injectionTime_forMainFrameOnly(
            WKUserScript::alloc(marker),
            &NSString::from_str(source),
            WKUserScriptInjectionTime::AtDocumentStart,
            true,
        );
        controller.addUserScript(&script);
    }
}

fn close_view(token: usize) {
    let view = VIEWS.with(|views| views.borrow_mut().remove(&token));
    let Some(view) = view else {
        return;
    };
    view.timer.invalidate();
    view.client.borrow_mut().close();
    // 【顺序】先摘 `messageHandler` 再拆视图：`addScriptMessageHandler` 是**强引用**，
    // 不摘就会每开一次窗口泄漏一个 webview（方案 `5.4` 的循环引用警告）。
    //
    // 【为什么用 `view.webview` 而不是端口的】`MacPort::close()` 会把端口的 webview
    // 置 `None` —— 先 close 再摘，`if let Some` 永远落空，摘 handler 的三步成了
    // 死代码，每开/关一次窗口泄漏一整个 WKWebView（第 5 轮审查 P1-4）。`View`
    // 自持的 Retained 不受端口关闭影响。
    let webview = view.webview.clone();
    // SAFETY: 全部在 `removed()` 的主线程调用路径上，且顺序正确（先摘 handler，
    // 再停加载、摘 delegate）。
    unsafe {
        let controller = webview.configuration().userContentController();
        controller.removeScriptMessageHandlerForName(&NSString::from_str(HANDLER));
        webview.stopLoading();
        webview.setNavigationDelegate(None);
    }
    view.port.close();
    view.webview.removeFromSuperview();
    view.container.removeFromSuperview();
    drop(view.delegates);
    LIVE_VIEWS.fetch_sub(1, Ordering::AcqRel);
}

/// 卸载前收尾：还有活视图就明确拒绝（留着一个指向已卸载代码段的委托 = 野跳转）。
pub(super) fn shutdown() -> bool {
    if LIVE_VIEWS.load(Ordering::Acquire) != 0 {
        crate::gui_log_line("ExitDll refused: native editor views still alive");
        return false;
    }
    true
}

/// 平台垫片：让 WebKit 假装成 WebView2 的那个 `chrome.webview`。
const BRIDGE: &str = include_str!("bridge.js");
