//! HiFiShifter 的手写 VST3 模块 ABI：产品级插件外壳（工厂 + 组件/音频处理器 +
//! 编辑控制器 + 连接点）。
//!
//! 宿主加载本 cdylib 后有两种可能：支持 ARA 的（REAPER 等）会把 ARA 对象推给
//! `ara2-bridge` 的文档控制器（见 `model.rs` 的计数）；不支持的则只当作常规 VST3
//! 插件实例化，走 `capture` 通路。两条路共用本文件的工厂与组件实现。渲染调度、
//! 快照输出与编辑器生命周期都在本文件与 `render/`、`editor/` 模块里落地。
//!
//! 这里为什么手写 vtbl 而不引入 `vst3-sys`：cargo 缓存里没有现成的 VST3 绑定，
//! 且只用得到少量接口。vtbl 的槽位顺序、结构体布局与调用约定都按锁定的
//! VST3 SDK `v3.8.0_build_66` 头文件逐条对齐（`ipluginbase.h` / `ivstcomponent.h` /
//! `ivstaudioprocessor.h` / `funknown.h`）。ARA 侧的接口（`IMainFactory`、
//! `IPlugInEntryPoint`、`IPlugInEntryPoint2`）不在这里实现，而是转发给
//! `ara2-bridge-companion` 的 C++ 适配器，避免重复实现引用计数语义。

use crate::ara_entry::HostEntry;
use hifishifter_plugin::audio_abi::ProcessSetup;
use hifishifter_plugin::render::extension::ExtensionOwner;
// ABI 词汇（TResult / K_* / TUID 布局 / iid_matches）的唯一来源是共享层的
// `vst3_abi`：`host/reaper`、`editor/routing`、`editor/gui/linux` 等共享代码也消费
// 它，而依赖方向（壳 → 共享层）决定了词汇不能住在本模块。本模块只保留工厂 /
// 组件 / 处理器 / 控制器的实现与自己的类 ID、接口 IID。
use ara2_bridge::companion::vst3::ffi::{
    ara2_vst3_interface_id, ara2_vst3_main_factory_category, Ara2Vst3InterfaceId,
    Ara2Vst3InterfaceKind, ARA2_VST3_OK,
};
use ara2_bridge::companion::vst3::Vst3MainFactoryAdapter;
use ara2_bridge::companion::CompanionRoles;
use hifishifter_plugin::vst3_abi::{
    iid_matches, platform_iid, TResult, Tuid, UnknownVtbl, K_INVALID_ARGUMENT, K_NOT_IMPLEMENTED,
    K_NO_INTERFACE, K_RESULT_FALSE, K_RESULT_OK,
};
use std::ffi::{c_char, c_void};
use std::mem::offset_of;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::Arc;

/// `PClassInfo::kManyInstances`。
const K_MANY_INSTANCES: i32 = 0x7FFF_FFFF;

/// 控制器 `getState` 的占位标记：组件那一份已经写出了完整文档。
///
/// 【为什么是 1 字节】它必须**不可能**被误认成一份真载荷：状态容器以 `HFS5` 开头、
/// v4 旧档以 `{` 开头，两者都不是大写 `C`。同时它足够小 —— 宿主把两份 state
/// 都塞进工程文件时，第二份的代价从一个完整文档降到 1 字节。
const CONTROLLER_STATE_MARKER: &[u8] = b"C";

/// 处理器 / 控制器 / ARA 工厂的身份**字**（四个 32 位字，与 C++ 侧 `DECLARE_CLASS_IID` 同形）。
///
/// 【为什么存"字"而不是存"字节"】宿主把类 ID 写进工程时用的是**平台自己的文本化规则**：
/// Windows 按 COM/GUID 展开（首字小端、第二三字拆成 u16 小端），macOS / Linux 按
/// `COM_COMPATIBLE=0` 逐字大端展开。**同一串字节在两个平台上文本化出来的字符串不同**，
/// 而宿主认工程里那个字符串 —— 这就是"macOS 存的工程在 Windows 上打开时插件丢失"的根因。
/// 实测（REAPER 7.85，同一个 RPP）：Windows 只接受 `9C3A4F1700001E8B00004D02B7A13C6E`，
/// 把 macOS 写的那串 `174F3A9C00008B1E00004D02B7A13C6E` 原样丢回来就是"效果不可用"；
/// 只把这一串换掉、别的一个字节不动，同一个文件立刻加载。
///
/// 【为什么是 `platform_iid`，而不是"让两边都等于 macOS 那串"】判据是"两个平台文本化出
/// 同一个字符串"，`alternate_iid` 与 `platform_iid` 两种布局都能满足 —— 区别只在于
/// **落在哪一串上**：
///
/// * `platform_iid`（当前选择）→ 两边都落在 `9C3A4F17…`，**就是 Windows 现役产物与
///   存量工程用的那串**。Windows 侧字节零变化：已扫描的缓存、已保存的工程、用户机器上
///   的每一个实例都不受影响；
/// * 另一种布局 → 两边都落在 `174F3A9C…`，只有 0.2.0 的 macOS 产物用过它。
///
/// 产品存量在 Windows，所以取前者。macOS 侧字节会变（`uid_guid` → `uid_be`），0.2.0
/// 的 macOS 工程因此认不回来 —— 那批工程用
/// `scripts/migrate/vst3-identity.py` 改一行文本即可（把工程里的 `174F3A9C…` 换成
/// `9C3A4F17…`），不需要重装或重建插件。
///
/// 【这三个值一旦发布就再也不能改】它们写在宿主工程里，换掉等于让所有已存在的实例
/// 认不出来（表现为"插件丢失"）。当前仍是开发期（从未分发），因此这一轮把探针时代的
/// 名字一并换掉；此后的任何改动都必须视为破坏性变更。
const PROCESSOR_WORDS: [u32; 4] = [0x9C3A_4F17, 0x1E8B, 0x4D02, 0xB7A1_3C6E];
const CONTROLLER_WORDS: [u32; 4] = [0x9C3A_4F18, 0x1E8B, 0x4D02, 0xB7A1_3C6E];
const FACTORY_WORDS: [u32; 4] = [0x9C3A_4F19, 0x1E8B, 0x4D02, 0xB7A1_3C6E];

const PROCESSOR_CID: Tuid = platform_iid(PROCESSOR_WORDS);
/// 编辑器控制器类 ID。
const CONTROLLER_CID: Tuid = platform_iid(CONTROLLER_WORDS);
/// ARA 主工厂类 ID。
const FACTORY_CID: Tuid = platform_iid(FACTORY_WORDS);

/// `Component Controller Class`（`kVstComponentControllerClass`）。
const COMPONENT_CONTROLLER_CLASS: &str = "Component Controller Class";

const IID_FUNKNOWN: [u32; 4] = [0x0000_0000, 0x0000_0000, 0xC000_0000, 0x0000_0046];
const IID_IPLUGIN_BASE: [u32; 4] = [0x2288_8DDB, 0x156E_45AE, 0x8358_B348, 0x0819_0625];
const IID_IPLUGIN_FACTORY: [u32; 4] = [0x7A4D_811C, 0x5211_4A1F, 0xAED9_D2EE, 0x0B43_BF9F];
const IID_IPLUGIN_FACTORY2: [u32; 4] = [0x0007_B650, 0xF24B_4C0B, 0xA464_EDB9, 0xF00B_2ABB];
/// `IPluginFactory3`（`ipluginbase.h`）。它只比 `IPluginFactory2` 多一个
/// `getClassInfoUnicode`，但 Steinberg 自家宿主（Cubase / Nuendo）会**主动查询**它：
/// 实测日志里 `factory queryInterface miss iid=ABA2554523C1574E9B12291036878931` 就是
/// 它。此前我们回 `K_NO_INTERFACE`，等于对宿主说"这个工厂没有你认识的那版接口"。
const IID_IPLUGIN_FACTORY3: [u32; 4] = [0x4555_A2AB, 0xC123_4E57, 0x9B12_2910, 0x3687_8931];
const IID_ICOMPONENT: [u32; 4] = [0xE831_FF31, 0xF2D5_4301, 0x928E_BBEE, 0x2569_7802];
const IID_IAUDIO_PROCESSOR: [u32; 4] = [0x4204_3F99, 0xB7DA_453C, 0xA569_E79D, 0x9AAE_C33D];
const IID_IEDIT_CONTROLLER: [u32; 4] = [0xDCD7_BBE3, 0x7742_448D, 0xA874_AACC, 0x979C_759E];

/// `Vst::IProcessContextRequirements`（`ivstaudioprocessor.h`，VST 3.7 起）。
///
/// 【为什么这个 IID 是必需的，而不是"锦上添花"】SDK 对该接口的原文：
/// "To get accurate process context information (Vst::ProcessContext), it is now required
/// to implement this interface and return the desired bit mask of flags which your audio
/// effect needs. **If you do not implement this interface, you may not get any information
/// at all of the process function!**" 此前插件从不实现它，却依赖 `ProcessContext` 的
/// `kPlaying` 与 `projectTimeSamples` —— 那是在赌宿主发一件我们没声明要的东西。
/// 3.7 之前的 SDK 会无条件发全量，所以旧行为在旧宿主上"碰巧能用"。
const IID_IPROCESS_CONTEXT_REQUIREMENTS: [u32; 4] =
    [0x2A654303, 0xEF764E3D, 0x95B5FE83, 0x730EF6D0];

/// 把 16 字节标识转成十六进制，便于在日志里核对宿主实际请求的 IID。
fn hex16(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(32);
    for byte in bytes.iter().take(16) {
        out.push_str(&format!("{byte:02X}"));
    }
    out
}

/// 读取宿主传入的 16 字节 IID 并转成十六进制（空指针时返回 `"<null>"`）。
unsafe fn hex_iid(iid: *const u8) -> String {
    if iid.is_null() {
        return "<null>".to_owned();
    }
    // SAFETY: 调用方保证 iid 指向可读的 16 字节 TUID。
    hex16(unsafe { std::slice::from_raw_parts(iid, 16) })
}

/// 记录一次"查询未命中"，同一接口每 10 秒最多一条。
///
/// 【为什么要限流】宿主会成批查询它认识的每一个接口（Cubase 一次会话里就有几十条），
/// 全部记 INFO 会把真正有用的行冲掉。**首次仍然记** —— 未命中的接口清单是判断"宿主
/// 想用什么"的第一手证据（例如 Cubase 查询 `IPluginFactory3` 而未命中）；重复项交给
/// 内核限流器汇总成 `[throttled] N message(s) suppressed`，信息不丢，只是不重复。
///
/// 【为什么按接口分桶】不同接口的未命中是不同的事实。用一个粗桶会让"新出现的未命中"
/// 被已有噪音吞掉 —— 那正是需要看见的时刻。
fn log_query_interface_miss(owner: &str, iid: *const u8) {
    // SAFETY: 调用方保证 iid 指向可读的 16 字节 TUID（或为空）。
    let iid = unsafe { hex_iid(iid) };
    // 探一个可选接口没命中是**正常**的（这里会逐个试很多 IID），属于跟踪信息。
    // 【为什么是进程级首次】同一个 IID 在一轮枚举里会被查询几十次（每个对象各一次），
    // 重复行不携带任何新事实。首次一行足够回答"宿主想用什么"；后续重复交给 trace 档。
    static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> =
        std::sync::OnceLock::new();
    let seen = SEEN.get_or_init(|| std::sync::Mutex::new(std::collections::HashSet::new()));
    let first = seen
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .insert(iid.clone());
    if first {
        log::debug!("[vst3] {owner} queryInterface miss iid={iid}");
    } else {
        log::trace!("[vst3] {owner} queryInterface miss iid={iid}");
    }
}

/// 读取 companion 侧声明的 ARA 接口 IID（四个 32 位字）。
fn ara_iid_words(kind: Ara2Vst3InterfaceKind) -> Option<[u32; 4]> {
    let mut id = Ara2Vst3InterfaceId { words: [0; 4] };
    // SAFETY: 输出槽可写，kind 是合法的枚举值。
    let result = unsafe { ara2_vst3_interface_id(kind, &mut id) };
    if result == ARA2_VST3_OK {
        Some(id.words)
    } else {
        None
    }
}

/// `PFactoryInfo`。
#[repr(C)]
pub struct PFactoryInfo {
    /// 厂商名（64 字节）。
    pub vendor: [c_char; 64],
    /// 厂商 URL（256 字节）。
    pub url: [c_char; 256],
    /// 联系邮箱（128 字节）。
    pub email: [c_char; 128],
    /// `PFactoryInfo::FactoryFlags`。
    pub flags: i32,
}

/// `PClassInfo`。
#[repr(C)]
pub struct PClassInfo {
    /// 类 ID。
    pub cid: Tuid,
    /// 基数（多实例用 `kManyInstances`）。
    pub cardinality: i32,
    /// 类类别（32 字节，如 `Audio Module Class`）。
    pub category: [c_char; 32],
    /// 类名（64 字节，必须等于 ARA 工厂的 plugInName）。
    pub name: [c_char; 64],
}

/// `PClassInfo2`（`IPluginFactory2::getClassInfo2`）。
#[repr(C)]
pub struct PClassInfo2 {
    /// 类 ID。
    pub cid: Tuid,
    /// 基数。
    pub cardinality: i32,
    /// 类类别。
    pub category: [c_char; 32],
    /// 类名。
    pub name: [c_char; 64],
    /// 类别标志。
    pub class_flags: u32,
    /// 子类别（128 字节）。当前是 `"Fx"`（见 `class_declaration` 的说明）。
    pub sub_categories: [c_char; 128],
    /// 厂商覆盖（64 字节）。
    pub vendor: [c_char; 64],
    /// 版本（64 字节）。
    pub version: [c_char; 64],
    /// SDK 版本（64 字节）。
    pub sdk_version: [c_char; 64],
}

/// `PClassInfoW`（`IPluginFactory3::getClassInfoUnicode`）。
///
/// 与 [`PClassInfo2`] 同形，差别只在 `name` / `vendor` / `version` / `sdk_version`
/// 是 UTF-16（`char16`）。
#[repr(C)]
pub struct PClassInfoW {
    /// 类 ID。
    pub cid: Tuid,
    /// 基数。
    pub cardinality: i32,
    /// 类类别。
    pub category: [c_char; 32],
    /// 类名（UTF-16，64 个 char16）。
    pub name: [u16; 64],
    /// 类别标志。
    pub class_flags: u32,
    /// 子类别（128 字节）。当前是 `"Fx"`（见 `class_declaration` 的说明）。
    pub sub_categories: [c_char; 128],
    /// 厂商覆盖（UTF-16）。
    pub vendor: [u16; 64],
    /// 版本（UTF-16）。
    pub version: [u16; 64],
    /// SDK 版本（UTF-16）。
    pub sdk_version: [u16; 64],
}

/// 一个 VST3 类的声明内容 —— `getClassInfo` / `getClassInfo2` /
/// `getClassInfoUnicode` 三个入口共用**同一份事实**。
///
/// 【为什么必须共用】ARA 契约要求处理器类的 `PClassInfo.name` 与
/// `ARAFactory.plugInName` 一致，宿主据此把 ARA 主工厂与音频处理器配成一对
/// （见 `ARAVST3.h` 的 `IMainFactory` 说明）。三个入口各写一份字面量时，任何一处
/// 漂移都会让宿主配不上对 —— 而症状是"插件能加载但从不进入 ARA"，极难定位。
struct ClassDeclaration {
    cid: Tuid,
    category: String,
    name: &'static str,
    class_flags: u32,
    sub_categories: &'static str,
    vendor: &'static str,
    version: &'static str,
    sdk_version: &'static str,
}

/// 类别索引 → 声明内容；越界返回 `None`（宿主只该问 0..=2）。
///
/// 索引与 `factory_count_classes` 的注释一致：0 = 音频处理器组件，1 = ARA 主工厂，
/// 2 = 编辑器控制器。
fn class_declaration(index: i32) -> Option<ClassDeclaration> {
    /// 所有类共用的 SDK 版本串。
    const SDK_VERSION: &str = "VST 3.8.0";
    const VENDOR: &str = "HiFiShifter";

    let (cid, category, sub_categories, class_flags) = match index {
        0 => (
            PROCESSOR_CID,
            AUDIO_MODULE_CLASS.to_owned(),
            // 【为什么不再是 `Fx|OnlyARA`】`kOnlyARA` 的语义是"必须 ARA 才能工作，
            // 作为普通插入插件不工作"（`ivstaudioprocessor.h`）。这在**当时**是事实：
            // 非 ARA 插入时没有文档、没有授权 PCM，`audio_process` 只能输出静音。
            //
            // 现在它不再是事实 —— 插件有了 **Capture** 通路：在非 ARA 实例上，
            // 音频从 VST3 输入总线实时（或离线）捕获，按 `ProcessContext` 的
            // `projectTimeSamples` 对到插件自己的时间轴上，再照常处理并输出。
            // 于是"作为普通插入插件"是**真的能工作**的，继续声明 `OnlyARA`
            // 会变成一句会误导宿主的谎：多数宿主据此不把插件列进普通 FX 列表，
            // 用户连试都试不了。
            //
            // 【为什么绝不能顺手加 `kNoOfflineProcess`】bounce / 导出是 Capture 的
            // 第二条（且质量最好的）通路：宿主以 `kOffline` 快于实时地跑完整个区间。
            // 声明"我不参与离线处理"等于自断一臂。
            //
            // 【与 ARA 配对的关系】ARA 契约要求处理器类名与 `ARAFactory.plugInName`
            // 一致（见 `ClassDeclaration` 的说明）；subCategories 不参与那个配对，
            // 改它不会让 ARA 入口失效。
            "Fx",
            0,
        ),
        1 => {
            // 主工厂的类别串由适配器给出（与 shim 的常量同源）；取不到时退回规范字面量。
            let mut buffer = [0 as c_char; 32];
            // SAFETY: 适配器返回常驻 NUL 结尾 C 字符串（或 null），缓冲足够。
            unsafe { copy_str_ptr(&mut buffer, ara2_vst3_main_factory_category()) };
            let category = if buffer[0] == 0 {
                "ARA Main Factory Class".to_owned()
            } else {
                let bytes = buffer
                    .iter()
                    .take_while(|byte| **byte != 0)
                    .map(|byte| *byte as u8)
                    .collect::<Vec<u8>>();
                String::from_utf8_lossy(&bytes).into_owned()
            };
            (FACTORY_CID, category, "", 0)
        }
        2 => (CONTROLLER_CID, COMPONENT_CONTROLLER_CLASS.to_owned(), "", 0),
        _ => return None,
    };
    Some(ClassDeclaration {
        cid,
        category,
        name: hifishifter_plugin::CLASS_NAME,
        class_flags,
        sub_categories,
        vendor: VENDOR,
        version: crate::VERSION,
        sdk_version: SDK_VERSION,
    })
}

/// `Vst::BusInfo`。
#[repr(C)]
pub struct BusInfo {
    /// `Vst::MediaTypes`。
    pub media_type: i32,
    /// `Vst::BusDirections`。
    pub direction: i32,
    /// 通道数。
    pub channel_count: i32,
    /// 总线名（UTF-16，128 个 char16）。
    pub name: [u16; 128],
    /// `Vst::BusTypes`。
    pub bus_type: i32,
    /// `Vst::BusInfo::BusFlags`。
    pub flags: u32,
}

/// `Vst::RoutingInfo`。
#[repr(C)]
pub struct RoutingInfo {
    /// `Vst::MediaTypes`。
    pub media_type: i32,
    /// 总线下标。
    pub bus_index: i32,
    /// 通道（-1 表示全部）。
    pub channel: i32,
}

// `Vst::ProcessSetup` 与其余缓冲/时间结构镜像同住 `audio_abi`：布局基准
// （`expected_layout`）逐项枚举它，壳只消费。

/// 把 UTF-8 字符串按 NUL 补齐写入定长 `c_char` 缓冲。
fn copy_str<const N: usize>(dst: &mut [c_char; N], src: &str) {
    for (slot, byte) in dst.iter_mut().zip(src.bytes()) {
        *slot = byte as c_char;
    }
}

/// 把 `&str` 按 UTF-16 写入定长 `char16` 缓冲（`PClassInfoW` 的字段用）。
///
/// 与 [`copy_str`] 同一纪律：只填前 N 个码元，剩余留给调用方清零的尾部。
fn copy_wide_str<const N: usize>(dst: &mut [u16; N], src: &str) {
    for (slot, unit) in dst.iter_mut().zip(src.encode_utf16()) {
        *slot = unit;
    }
}

/// 把 C 字符串指针按 NUL 补齐写入定长缓冲。
unsafe fn copy_str_ptr<const N: usize>(dst: &mut [c_char; N], src: *const c_char) {
    if src.is_null() {
        return;
    }
    for (index, slot) in dst.iter_mut().enumerate() {
        if index + 1 >= N {
            break;
        }
        // SAFETY: 调用方保证 src 是以 NUL 结尾的可读 C 字符串。
        let byte = unsafe { *src.add(index) };
        if byte == 0 {
            break;
        }
        *slot = byte;
    }
}

// ---------------------------------------------------------------------------
// 工厂对象
// ---------------------------------------------------------------------------

/// `IPluginFactory3` 的超集 vtbl（只 advertise `FUnknown`/`IPluginFactory`/`IPluginFactory2`）。
///
/// 注意：`IPluginFactory` 直接继承自 `FUnknown`（**不是** `IPluginBase`），
/// 因此 release 之后紧接 `getFactoryInfo`，中间没有 `initialize`/`terminate`。
#[repr(C)]
pub struct PluginFactoryVtbl {
    /// `FUnknown::queryInterface`。
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const u8, *mut *mut c_void) -> TResult,
    /// `FUnknown::addRef`。
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    /// `FUnknown::release`。
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    /// `IPluginFactory::getFactoryInfo`。
    pub get_factory_info: unsafe extern "system" fn(*mut c_void, *mut PFactoryInfo) -> TResult,
    /// `IPluginFactory::countClasses`。
    pub count_classes: unsafe extern "system" fn(*mut c_void) -> i32,
    /// `IPluginFactory::getClassInfo`。
    pub get_class_info: unsafe extern "system" fn(*mut c_void, i32, *mut PClassInfo) -> TResult,
    /// `IPluginFactory::createInstance`。
    pub create_instance: unsafe extern "system" fn(
        *mut c_void,
        *const c_char,
        *const c_char,
        *mut *mut c_void,
    ) -> TResult,
    /// `IPluginFactory2::getClassInfo2`。
    pub get_class_info2: unsafe extern "system" fn(*mut c_void, i32, *mut PClassInfo2) -> TResult,
    /// `IPluginFactory3::getClassInfoUnicode`。
    pub get_class_info_unicode: unsafe extern "system" fn(*mut c_void, i32, *mut c_void) -> TResult,
    /// `IPluginFactory3::setHostContext`（探针不 advertise 该接口）。
    pub set_host_context: unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult,
}

/// 进程级单例工厂对象。
#[repr(C)]
struct PluginFactoryObj {
    vtbl: *const PluginFactoryVtbl,
    refcount: AtomicI32,
}

// SAFETY: 工厂对象只在进程内共享；vtbl 指向常驻静态表，引用计数是原子的。
unsafe impl Send for PluginFactoryObj {}
// SAFETY: 同上，见 Send 说明。
unsafe impl Sync for PluginFactoryObj {}

static FACTORY: PluginFactoryObj = PluginFactoryObj {
    vtbl: &FACTORY_VTBL,
    refcount: AtomicI32::new(1),
};

unsafe extern "system" fn factory_query_interface(
    this: *mut c_void,
    iid: *const u8,
    obj: *mut *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_NO_INTERFACE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_NO_INTERFACE, || {
            if obj.is_null() {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: obj 是宿主提供的输出槽。
            unsafe { *obj = std::ptr::null_mut() };
            // 接受的接口 → 名字。**命中与未命中都记**：未命中的清单是判断"宿主想用
            // 什么"的第一手证据，命中的则回答"宿主拿走了哪一版工厂接口"。
            let accepted = [
                (IID_FUNKNOWN, "FUnknown"),
                (IID_IPLUGIN_FACTORY, "IPluginFactory"),
                (IID_IPLUGIN_FACTORY2, "IPluginFactory2"),
                (IID_IPLUGIN_FACTORY3, "IPluginFactory3"),
            ];
            let Some(name) = accepted
                .iter()
                .find(|(words, _)| unsafe { iid_matches(iid, *words) })
                .map(|(_, name)| *name)
            else {
                log_query_interface_miss("factory", iid);
                return K_NO_INTERFACE;
            };
            let factory = this as *const PluginFactoryObj;
            // SAFETY: this 是形如 PluginFactoryObj 的常驻单例。
            unsafe { (*factory).refcount.fetch_add(1, Ordering::AcqRel) };
            // SAFETY: 输出槽非空。
            unsafe { *obj = this };
            hifishifter_plugin::log_line(&format!("factory queryInterface hit {name}"));
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn factory_add_ref(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || {
            let factory = this as *const PluginFactoryObj;
            // SAFETY: this 是形如 PluginFactoryObj 的常驻单例。
            unsafe { (*factory).refcount.fetch_add(1, Ordering::AcqRel) as u32 + 1 }
        })
    }
}

unsafe extern "system" fn factory_release(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || {
            let factory = this as *const PluginFactoryObj;
            // SAFETY: this 是形如 PluginFactoryObj 的常驻单例；探针不销毁它。
            let previous = unsafe { (*factory).refcount.fetch_sub(1, Ordering::AcqRel) };
            (previous - 1) as u32
        })
    }
}

unsafe extern "system" fn factory_get_factory_info(
    _this: *mut c_void,
    info: *mut PFactoryInfo,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            if info.is_null() {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: info 是宿主提供的可写 PFactoryInfo。
            let info = unsafe { &mut *info };
            copy_str(&mut info.vendor, "HiFiShifter");
            copy_str(&mut info.url, "https://github.com/ARounder-183/HiFiShifter");
            copy_str(&mut info.email, "");
            // kUnicode = 1 << 4
            info.flags = 1 << 4;
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn factory_count_classes(_this: *mut c_void) -> i32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || {
            // 0: 音频处理器组件，1: ARA 主工厂类，2: 编辑器控制器。
            hifishifter_plugin::log_line("factory countClasses -> 3");
            3
        })
    }
}

/// 以下两个类共用的静态元数据。
const AUDIO_MODULE_CLASS: &str = "Audio Module Class";

unsafe fn fill_class_info(info: *mut PClassInfo, index: i32) {
    // SAFETY: info 是宿主提供的可写 PClassInfo；先清零再写字段。
    let info = unsafe { &mut *info };
    // SAFETY: 整个结构体是 POD，可直接清零。
    unsafe { std::ptr::write_bytes(info as *mut PClassInfo, 0, 1) };
    info.cardinality = K_MANY_INSTANCES;
    // `PClassInfo` 是精简版：只有 cid / cardinality / category / name。
    let Some(declaration) = class_declaration(index) else {
        return;
    };
    info.cid = declaration.cid;
    copy_str(&mut info.category, &declaration.category);
    copy_str(&mut info.name, declaration.name);
}

unsafe extern "system" fn factory_get_class_info(
    _this: *mut c_void,
    index: i32,
    info: *mut PClassInfo,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            if info.is_null() || !(0..=2).contains(&index) {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: info 是宿主提供的可写 PClassInfo。
            unsafe { fill_class_info(info, index) };
            hifishifter_plugin::log_line(&format!("factory getClassInfo({index}) ok"));
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn factory_get_class_info2(
    _this: *mut c_void,
    index: i32,
    info: *mut PClassInfo2,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            if info.is_null() || !(0..=2).contains(&index) {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: info 是宿主提供的可写 PClassInfo2。
            let info = unsafe { &mut *info };
            // SAFETY: POD 清零。
            unsafe { std::ptr::write_bytes(info as *mut PClassInfo2, 0, 1) };
            info.cardinality = K_MANY_INSTANCES;
            let Some(declaration) = class_declaration(index) else {
                return K_INVALID_ARGUMENT;
            };
            info.cid = declaration.cid;
            copy_str(&mut info.category, &declaration.category);
            copy_str(&mut info.name, declaration.name);
            // 二期编辑会话在宿主本进程，不宣称跨进程 processor/controller 分布。
            info.class_flags = declaration.class_flags;
            copy_str(&mut info.sub_categories, declaration.sub_categories);
            copy_str(&mut info.vendor, declaration.vendor);
            copy_str(&mut info.version, declaration.version);
            copy_str(&mut info.sdk_version, declaration.sdk_version);
            K_RESULT_OK
        })
    }
}

/// `IPluginFactory3::getClassInfoUnicode`。
///
/// 【为什么必须真的实现】Steinberg 自家宿主会**主动查询** `IPluginFactory3`（实测
/// Cubase 日志里 `factory queryInterface miss iid=ABA25545…`）。此前这个入口回
/// `K_NOT_IMPLEMENTED`，且 `factory_query_interface` 也不接受该接口 —— 对宿主而言
/// 就是"这个工厂没有你认识的那版接口"。名字走 UTF-16 是这套接口存在的唯一理由，
/// 因此内容与 [`factory_get_class_info2`] **同源**（见 [`class_declaration`]），
/// 不另写一份字面量。
unsafe extern "system" fn factory_get_class_info_unicode(
    _this: *mut c_void,
    index: i32,
    info: *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            if info.is_null() || !(0..=2).contains(&index) {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: info 是宿主提供的可写 PClassInfoW。
            let info = unsafe { &mut *info.cast::<PClassInfoW>() };
            // SAFETY: POD 清零。
            unsafe { std::ptr::write_bytes(info as *mut PClassInfoW, 0, 1) };
            info.cardinality = K_MANY_INSTANCES;
            let Some(declaration) = class_declaration(index) else {
                return K_INVALID_ARGUMENT;
            };
            info.cid = declaration.cid;
            copy_str(&mut info.category, &declaration.category);
            copy_wide_str(&mut info.name, declaration.name);
            info.class_flags = declaration.class_flags;
            copy_str(&mut info.sub_categories, declaration.sub_categories);
            copy_wide_str(&mut info.vendor, declaration.vendor);
            copy_wide_str(&mut info.version, declaration.version);
            copy_wide_str(&mut info.sdk_version, declaration.sdk_version);
            hifishifter_plugin::log_line(&format!("factory getClassInfoUnicode({index}) ok"));
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn factory_set_host_context(
    _this: *mut c_void,
    _context: *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || K_RESULT_OK)
    }
}

unsafe extern "system" fn factory_create_instance(
    _this: *mut c_void,
    cid: *const c_char,
    iid: *const c_char,
    obj: *mut *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            if obj.is_null() {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: obj 是宿主提供的输出槽。
            unsafe { *obj = std::ptr::null_mut() };
            if cid.is_null() || iid.is_null() {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: cid 指向宿主从 getClassInfo 拿到的 16 字节 TUID。
            let cid = unsafe { std::slice::from_raw_parts(cid as *const u8, 16) };
            hifishifter_plugin::log_line(&format!(
                "factory createInstance cid={} iid={}",
                hex16(cid),
                unsafe { hex_iid(iid as *const u8) }
            ));
            if cid == PROCESSOR_CID {
                let Some(processor) = Processor::create() else {
                    return K_NO_INTERFACE;
                };
                let base = Box::into_raw(processor) as *mut c_void;
                // SAFETY: base 是新分配的 Processor，iid/obj 来自宿主。
                let result = unsafe { component_query_interface(base, iid as *const u8, obj) };
                if result != K_RESULT_OK {
                    // 宿主没有要任何我们实现的接口：按 VST3 约定销毁刚创建的对象。
                    // SAFETY: 引用计数仍为 1，且未把指针交给宿主。
                    unsafe { drop(Box::from_raw(base as *mut Processor)) };
                } else {
                    // queryInterface 已交出一个宿主引用；工厂必须消耗自己的初始引用。
                    // SAFETY: 宿主 owning 引用仍保留对象，此处仅减少工厂的那一份。
                    unsafe { processor_release(base as *mut Processor) };
                }
                return result;
            }
            if cid == FACTORY_CID {
                let Some(adapter) = new_main_factory_adapter() else {
                    return K_NO_INTERFACE;
                };
                // VST3 契约：`createInstance` 只交付宿主**确实请求**的接口；请求的 IID
                // 不受支持时必须销毁刚建的对象并回 `kNoInterface`。此前这里无条件交出
                // 主接口 —— 宿主若问的是别的接口，就会拿着**错误的 vtable** 去调用方法，
                // 而故障点会落在宿主的代码里（实测 Cubase 15 在 `araservice.dll` 内
                // 空指针写入崩溃，我们的模块既不在栈上、也不在崩溃进程的模块表里，
                // 正是"宿主用了不属于它的接口"这类问题的典型形态）。
                //
                // 适配器支持的两个接口：`ARA::IMainFactory`（自身）与 `FUnknown`（基类，
                // 同一对象基址）。两者都直接把主接口交出去。
                let supported = unsafe { iid_matches(iid as *const u8, IID_FUNKNOWN) }
                    || ara_iid_words(Ara2Vst3InterfaceKind::MainFactory)
                        .is_some_and(|words| unsafe { iid_matches(iid as *const u8, words) });
                if !supported {
                    // `adapter` 在此 drop：消耗它唯一的 COM 引用，宿主拿不到对象。
                    hifishifter_plugin::log_line(
                        "factory createInstance ARA main factory: unsupported iid",
                    );
                    return K_NO_INTERFACE;
                }
                // 【为什么记这一行】创建 ARA 主工厂是宿主**明确要走 ARA 路径**的第一个
                // 信号（Cubase 实测：加载前创建了它两次）。把它与"之后是否真的绑定了
                // 文档控制器"放在同一条时间线上，一眼就能看出宿主走到哪一步停住。
                hifishifter_plugin::log_line("factory createInstance ARA main factory");
                let raw = adapter.as_raw();
                // 交付成功：把适配器泄漏给宿主管理引用计数，直到最终 release。
                std::mem::forget(adapter);
                // SAFETY: obj 是宿主提供的输出槽。
                unsafe { *obj = raw };
                return K_RESULT_OK;
            }
            if cid == CONTROLLER_CID {
                let controller = Box::into_raw(Box::new(EditController::new())) as *mut c_void;
                // SAFETY: controller 是新分配的控制器对象。
                let result =
                    unsafe { edit_controller_query_interface(controller, iid as *const u8, obj) };
                if result != K_RESULT_OK {
                    // 宿主没有要任何我们实现的接口：按 VST3 约定销毁刚创建的对象。
                    // SAFETY: 引用计数仍为 1，且未把指针交给宿主。
                    unsafe { drop(Box::from_raw(controller as *mut EditController)) };
                } else {
                    // queryInterface 已交出一个宿主引用；工厂必须消耗自己的初始引用。
                    // 此前漏掉这一步：每交付一个控制器实例就永久泄漏一份
                    // ConnectionState（含 Arc 与两个 Mutex），宿主反复插拔 FX 时慢性增长。
                    // SAFETY: 宿主 owning 引用仍保留对象，此处仅减少工厂的那一份。
                    unsafe { edit_controller_release(controller) };
                }
                return result;
            }
            K_INVALID_ARGUMENT
        })
    }
}

static FACTORY_VTBL: PluginFactoryVtbl = PluginFactoryVtbl {
    query_interface: factory_query_interface,
    add_ref: factory_add_ref,
    release: factory_release,
    get_factory_info: factory_get_factory_info,
    count_classes: factory_count_classes,
    get_class_info: factory_get_class_info,
    create_instance: factory_create_instance,
    get_class_info2: factory_get_class_info2,
    get_class_info_unicode: factory_get_class_info_unicode,
    set_host_context: factory_set_host_context,
};

/// 返回进程级单例工厂指针（每次调用增加一个引用，符合 VST3 约定）。
pub fn get_plugin_factory() -> *mut c_void {
    hifishifter_plugin::log_line("GetPluginFactory called");
    FACTORY.refcount.fetch_add(1, Ordering::AcqRel);
    &FACTORY as *const PluginFactoryObj as *mut c_void
}

// ---------------------------------------------------------------------------
// 处理器组件对象（IComponent + IAudioProcessor + ARA 入口点转发）
// ---------------------------------------------------------------------------

/// `IComponent` 的 vtbl（含继承自 `IPluginBase` / `FUnknown` 的槽位）。
#[repr(C)]
pub struct ComponentVtbl {
    /// `FUnknown::queryInterface`。
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const u8, *mut *mut c_void) -> TResult,
    /// `FUnknown::addRef`。
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    /// `FUnknown::release`。
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    /// `IPluginBase::initialize`。
    pub initialize: unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult,
    /// `IPluginBase::terminate`。
    pub terminate: unsafe extern "system" fn(*mut c_void) -> TResult,
    /// `IComponent::getControllerClassId`。
    pub get_controller_class_id: unsafe extern "system" fn(*mut c_void, *mut u8) -> TResult,
    /// `IComponent::setIoMode`。
    pub set_io_mode: unsafe extern "system" fn(*mut c_void, i32) -> TResult,
    /// `IComponent::getBusCount`。
    pub get_bus_count: unsafe extern "system" fn(*mut c_void, i32, i32) -> i32,
    /// `IComponent::getBusInfo`。
    pub get_bus_info:
        unsafe extern "system" fn(*mut c_void, i32, i32, i32, *mut BusInfo) -> TResult,
    /// `IComponent::getRoutingInfo`。
    pub get_routing_info:
        unsafe extern "system" fn(*mut c_void, *mut RoutingInfo, *mut RoutingInfo) -> TResult,
    /// `IComponent::activateBus`。
    pub activate_bus: unsafe extern "system" fn(*mut c_void, i32, i32, i32, i8) -> TResult,
    /// `IComponent::setActive`。
    pub set_active: unsafe extern "system" fn(*mut c_void, i8) -> TResult,
    /// `IComponent::setState`。
    pub set_state: unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult,
    /// `IComponent::getState`。
    pub get_state: unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult,
}

/// `IAudioProcessor` 的 vtbl（独立的子对象，避免与 `IComponent` 槽位冲突）。
#[repr(C)]
pub struct AudioProcessorVtbl {
    /// `FUnknown::queryInterface`。
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const u8, *mut *mut c_void) -> TResult,
    /// `FUnknown::addRef`。
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    /// `FUnknown::release`。
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    /// `IAudioProcessor::setBusArrangements`。
    pub set_bus_arrangements:
        unsafe extern "system" fn(*mut c_void, *mut u64, i32, *mut u64, i32) -> TResult,
    /// `IAudioProcessor::getBusArrangement`。
    pub get_bus_arrangement: unsafe extern "system" fn(*mut c_void, i32, i32, *mut u64) -> TResult,
    /// `IAudioProcessor::canProcessSampleSize`。
    pub can_process_sample_size: unsafe extern "system" fn(*mut c_void, i32) -> TResult,
    /// `IAudioProcessor::getLatencySamples`。
    pub get_latency_samples: unsafe extern "system" fn(*mut c_void) -> u32,
    /// `IAudioProcessor::setupProcessing`。
    pub setup_processing: unsafe extern "system" fn(*mut c_void, *mut ProcessSetup) -> TResult,
    /// `IAudioProcessor::setProcessing`。
    pub set_processing: unsafe extern "system" fn(*mut c_void, i8) -> TResult,
    /// `IAudioProcessor::process`。
    pub process: unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult,
    /// `IAudioProcessor::getTailSamples`。
    pub get_tail_samples: unsafe extern "system" fn(*mut c_void) -> u32,
}

/// `Vst::IProcessContextRequirements` 的 vtbl。
///
/// 【为什么是**独立子对象**而不是给 `AudioProcessorVtbl` 追加第 12 个槽】
/// SDK 的原声明是 `class IProcessContextRequirements : public FUnknown` ——
/// 它**不**继承 `IAudioProcessor`（对比 `IComponentHandler2 : public FUnknown`、
/// `IComponentHandler3 : public FUnknown`，这是 VST3 对"扩展接口"的一贯写法）。
/// 因此它的 vtable 只有 4 个槽：`FUnknown` 的 3 个 + `getProcessContextRequirements`。
/// 若误按"继承 IAudioProcessor"去追加第 12 槽，宿主会在**槽 3** 上调
/// `getProcessContextRequirements`，而那里是 `setBusArrangements` —— 宿主会拿着
/// 一个返回值当位掩码用。这类错误在宿主里表现为随机的图优化异常，极难归因。
///
/// 返回指针沿用 `connection_vtbl` 的既有手法：指向对象内嵌的 vtbl 字段，
/// 由 `base_from_context_requirements` 反解回 `Processor`。
#[repr(C)]
pub struct ProcessContextRequirementsVtbl {
    pub base: UnknownVtbl,
    /// `IProcessContextRequirements::getProcessContextRequirements`。
    pub get_process_context_requirements: unsafe extern "system" fn(*mut c_void) -> u32,
}

/// 处理器对象。
///
/// 前三个字段（组件 vtbl 指针、共享引用计数、处理器子对象 vtbl 指针）是布局契约：
/// `IComponent*` 指向对象首地址，`IAudioProcessor*` 指向 `audio_vtbl` 字段地址。
/// 其余字段只被 Rust 侧使用。
#[repr(C)]
struct Processor {
    component_vtbl: *const ComponentVtbl,
    refcount: AtomicI32,
    audio_vtbl: *const AudioProcessorVtbl,
    entry: Option<HostEntry>,
    extension_owner: Arc<ExtensionOwner>,
    active: AtomicI32,
    connection_vtbl: *const crate::connection::ConnectionVtbl,
    connection: crate::connection::ConnectionState,
    /// `IProcessContextRequirements` 子对象（见该 vtbl 的说明）。
    ///
    /// 【为什么每个实例一份而不是共享静态】子对象身份必须与拥有者一一对应：
    /// 宿主可能对同一模块的多个实例各查一次，而 `queryInterface` 返回的指针
    /// 要能被反解回**正确的那个** `Processor`。共享一个静态对象会让两个实例
    /// 拿到同一个地址。
    context_requirements_vtbl: *const ProcessContextRequirementsVtbl,
    route: hifishifter_plugin::editor::RouteLease,
}

impl Processor {
    /// 建立处理器：为每个实例单独建一个 companion 处理器绑定 + ARA 入口适配器，
    /// 这样多个实例不会互相抢同一次绑定。
    fn create() -> Option<Box<Processor>> {
        let runtime = hifishifter_plugin::runtime::runtime()?;
        // 【音频线程零分配】这两个开关用环境变量初始化（会分配 String）。
        // 在组件创建时（宿主 UI 线程）预热，音频回调第一次进入时就不再分配。
        let _ = hifishifter_plugin::audio_stats::buffer_audit_enabled();
        // 【宿主身份必须在 create 解析一次】initialize 不一定会被调用，getName 也
        // 可能返回 unknown；预览判定不能挂在一个只在 initialize 写的诊断字段上。
        crate::connection::resolve_and_record_host_identity();
        let extension_owner = Arc::new(ExtensionOwner::default());
        extension_owner.warm_audio_caches();
        let route = hifishifter_plugin::editor::RouteLease::new(&extension_owner);
        // 【为什么把 factory/roles 交给 HostEntry】companion 的 "already bound" 是
        // 处理器级的：宿主重开工程会复用同一个 `Processor`，而上一份文档关闭后
        // 这个一次性标志仍然为真。`HostEntry` 必须在同一个位置重建一个等价绑定，
        // 所以它需要原始构造参数，而不是只拿一次创建好的对象。
        let entry = HostEntry::new(
            runtime.companion.clone(),
            CompanionRoles::all(),
            hifishifter_plugin::CLASS_NAME,
            extension_owner.clone(),
        )
        .ok()?;
        Some(Box::new(Processor {
            component_vtbl: &COMPONENT_VTBL,
            refcount: AtomicI32::new(1),
            audio_vtbl: &AUDIO_VTBL,
            entry: Some(entry),
            extension_owner,
            active: AtomicI32::new(0),
            connection_vtbl: &PROCESSOR_CONNECTION_VTBL,
            connection: Default::default(),
            context_requirements_vtbl: &PROCESS_CONTEXT_REQUIREMENTS_VTBL,
            route,
        }))
    }
}

/// 处理器子对象相对对象基址的偏移。
fn audio_offset() -> usize {
    offset_of!(Processor, audio_vtbl)
}

/// 从 `IAudioProcessor*` 回到对象基址。
unsafe fn base_from_audio(audio: *mut c_void) -> *mut Processor {
    // SAFETY: audio 由 audio_ptr 生成，指向 Processor 的 audio_vtbl 字段。
    unsafe { (audio as *mut u8).sub(audio_offset()) as *mut Processor }
}

/// 取 `IAudioProcessor*`（即 audio_vtbl 字段地址）。
unsafe fn audio_ptr(processor: *mut Processor) -> *mut c_void {
    // SAFETY: processor 是活动对象，addr_of 不产生引用。
    unsafe { std::ptr::addr_of!((*processor).audio_vtbl) as *mut c_void }
}

/// 递增共享引用计数。
unsafe fn processor_add_ref(processor: *mut Processor) -> u32 {
    // SAFETY: processor 是活动对象。
    unsafe { (*processor).refcount.fetch_add(1, Ordering::AcqRel) as u32 + 1 }
}

/// 递减共享引用计数，归零时销毁对象。
unsafe fn processor_release(processor: *mut Processor) -> u32 {
    // SAFETY: processor 是活动对象。
    let previous = unsafe { (*processor).refcount.fetch_sub(1, Ordering::AcqRel) };
    let remaining = previous - 1;
    if remaining == 0 {
        unsafe {
            (*processor).extension_owner.stop_editor();
        }
        // SAFETY: 引用计数归零，且没有其它持有者。
        unsafe { drop(Box::from_raw(processor)) };
    }
    remaining as u32
}

unsafe extern "system" fn component_query_interface(
    this: *mut c_void,
    iid: *const u8,
    obj: *mut *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_NO_INTERFACE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_NO_INTERFACE, || {
            if obj.is_null() {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: obj 是宿主提供的输出槽。
            unsafe { *obj = std::ptr::null_mut() };
            let processor = this as *mut Processor;
            if unsafe { crate::connection::is_connection(iid) } {
                unsafe {
                    processor_add_ref(processor);
                    *obj = std::ptr::addr_of_mut!((*processor).connection_vtbl).cast();
                }
                return K_RESULT_OK;
            }
            // `IProcessContextRequirements`（VST 3.7 起 mandatory）。宿主在 Setup Done 时
            // 查一次并缓存，因此这里必须**先于**通用未命中日志返回，否则日志会把它
            // 记成"宿主查了个我们不认识的接口"。
            if unsafe { iid_matches(iid, IID_IPROCESS_CONTEXT_REQUIREMENTS) } {
                hifishifter_plugin::log_line(
                    "component queryInterface hit IProcessContextRequirements",
                );
                unsafe {
                    processor_add_ref(processor);
                    *obj = std::ptr::addr_of_mut!((*processor).context_requirements_vtbl).cast();
                }
                return K_RESULT_OK;
            }
            // FUnknown / IPluginBase / IComponent 共用对象基址。
            if unsafe { iid_matches(iid, IID_FUNKNOWN) }
                || unsafe { iid_matches(iid, IID_IPLUGIN_BASE) }
                || unsafe { iid_matches(iid, IID_ICOMPONENT) }
            {
                if unsafe { iid_matches(iid, IID_ICOMPONENT) } {
                    hifishifter_plugin::log_line("component queryInterface hit IComponent");
                }
                // SAFETY: processor 是活动对象。
                unsafe { processor_add_ref(processor) };
                // SAFETY: 输出槽非空。
                unsafe { *obj = this };
                return K_RESULT_OK;
            }
            if unsafe { iid_matches(iid, IID_IAUDIO_PROCESSOR) } {
                hifishifter_plugin::log_line("component queryInterface hit IAudioProcessor");
                // SAFETY: processor 是活动对象。
                unsafe { processor_add_ref(processor) };
                // SAFETY: 输出槽非空。
                unsafe { *obj = audio_ptr(processor) };
                return K_RESULT_OK;
            }
            // ARA 入口点：转发给 companion 适配器，由它做 IID 匹配与引用计数。
            // 关键：必须先按宿主**实际请求的 IID** 判断，不能无条件转发 ——
            // companion 的 query_interface(kind) 是按给定 kind 去问"你支持这个 ARA 接口吗"，
            // 它永远会成功。若宿主问的是别的接口（实测会问 IEditController），
            // 无条件返回 ARA 指针会让宿主用错误的 vtable 调用方法而崩溃。
            // SAFETY: processor 是活动对象；entry 在对象生命周期内有效。
            // 【宿主兼容闸门】VEGAS 家族（ACID Pro 11 实测）的 VST3 桥会把扫描期命中
            // ARA 入口点的模块记成 ARA 插件，随后在添加路径里因自家基础设施缺失直接
            // 拒绝加载（0x8004E204，模块根本不被加载）——对该家族隐藏入口点，让插件
            // 以普通插入形态加载。证据链与开关见
            // `hifishifter_plugin::host_identity::hide_ara_entry_points`；
            // `HIFISHIFTER_NO_ARA=1` 仍是不分宿主的全局探针。
            let ara_hidden = hifishifter_plugin::host_identity::hide_ara_entry_points();
            let mut requested_ara_kind = None;
            for kind in [
                Ara2Vst3InterfaceKind::PluginEntry,
                Ara2Vst3InterfaceKind::PluginEntry2,
            ] {
                let Some(words) = ara_iid_words(kind) else {
                    continue;
                };
                if unsafe { iid_matches(iid, words) } {
                    requested_ara_kind = Some(kind);
                    break;
                }
            }
            if let Some(kind) = requested_ara_kind {
                if !ara_hidden {
                    if let Some(entry) = unsafe { (*processor).entry.as_ref() } {
                        if let Ok(interface) = entry.query_interface(kind) {
                            hifishifter_plugin::log_line(&format!(
                                "component queryInterface ARA hit iid={}",
                                unsafe { hex_iid(iid) }
                            ));
                            // SAFETY: 输出槽非空。
                            unsafe { *obj = interface };
                            return K_RESULT_OK;
                        }
                    }
                } else {
                    // 命中 ARA IID 但被闸门隐藏：单独记一行，把"为什么 miss"说清楚，
                    // 不落进泛泛的 queryInterface miss。
                    hifishifter_plugin::log_line(&format!(
                        "component queryInterface ARA hidden for this host (vegas-family bridge rejects ARA-flagged modules; HIFISHIFTER_FORCE_ARA=1 overrides) iid={}",
                        unsafe { hex_iid(iid) }
                    ));
                }
            }
            log_query_interface_miss("component", iid);
            K_NO_INTERFACE
        })
    }
}

unsafe extern "system" fn component_add_ref(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || {
            // SAFETY: this 是组件接口指针（对象基址）。
            unsafe { processor_add_ref(this as *mut Processor) }
        })
    }
}

unsafe extern "system" fn component_release(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || {
            // SAFETY: this 是组件接口指针（对象基址）。
            unsafe { processor_release(this as *mut Processor) }
        })
    }
}

unsafe extern "system" fn component_initialize(this: *mut c_void, context: *mut c_void) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            // QI/GetApi可重入释放宿主组件引用；短引用只保活本次调用的插件存储，不保活project/take。
            struct CallReference(*mut c_void);
            impl Drop for CallReference {
                fn drop(&mut self) {
                    unsafe {
                        component_release(self.0);
                    }
                }
            }
            unsafe {
                component_add_ref(this);
            }
            let _call_reference = CallReference(this);
            let owner = unsafe { (*this.cast::<Processor>()).extension_owner.clone() };
            owner.startup_stage(hifishifter_plugin::startup::Stage::Component);
            if owner.is_closed() {
                return K_RESULT_FALSE;
            }
            unsafe {
                (*(this as *mut Processor)).connection.initialize(context);
            }
            if owner.is_closed() {
                // QI可能先重入close再返回新引用；拒绝初始化时不能把该引用留在closed connection。
                unsafe {
                    (*this.cast::<Processor>()).connection.close();
                }
                return K_RESULT_FALSE;
            }
            unsafe {
                owner.bind_host_adapter(context);
            }
            if owner.is_closed() {
                unsafe {
                    (*this.cast::<Processor>()).connection.close();
                }
                return K_RESULT_FALSE;
            }
            // 走到这里说明组件没有在 QI/bind 期间被重入关闭；此时才读一次宿主应用名
            // （只用于诊断，见 `connection::host_application_name`）。
            unsafe {
                (*this.cast::<Processor>()).connection.record_host_name();
            }
            hifishifter_plugin::log_line("IComponent::initialize");
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn component_terminate(this: *mut c_void) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            unsafe {
                let processor = &*(this as *mut Processor);
                processor.connection.close();
                processor.extension_owner.component_terminated();
            }
            hifishifter_plugin::log_line("IComponent::terminate");
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn component_get_controller_class_id(
    _this: *mut c_void,
    class_id: *mut u8,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            if class_id.is_null() {
                return K_INVALID_ARGUMENT;
            }
            // 探针提供一个最小编辑器控制器：REAPER 需要它才能完成 ARA 插入。
            // SAFETY: class_id 是宿主提供的可写 TUID。
            unsafe { std::ptr::copy_nonoverlapping(CONTROLLER_CID.as_ptr(), class_id, 16) };
            hifishifter_plugin::log_line("IComponent::getControllerClassId -> controller class id");
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn component_set_io_mode(_this: *mut c_void, _mode: i32) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || K_RESULT_OK)
    }
}

unsafe extern "system" fn component_get_bus_count(
    _this: *mut c_void,
    media_type: i32,
    _direction: i32,
) -> i32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || if media_type == 0 { 1 } else { 0 })
    }
}

unsafe extern "system" fn component_get_bus_info(
    this: *mut c_void,
    media_type: i32,
    direction: i32,
    index: i32,
    bus: *mut BusInfo,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            if bus.is_null() || media_type != 0 || index != 0 {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: bus 是宿主提供的可写 BusInfo。
            let bus = unsafe { &mut *bus };
            // SAFETY: POD 清零。
            unsafe { std::ptr::write_bytes(bus as *mut BusInfo, 0, 1) };
            bus.media_type = 0;
            bus.direction = direction;
            // 如实报告**协商结果**：`setBusArrangements` 接受宿主给出的任意扬声器布局
            // （值是位掩码：kMono=1、kStereo=3、5.1=63…），声道数即置位数。此前
            // `1 => 1, _ => 2` 的映射只认 mono/stereo —— 宿主协商 5.1 时
            // `getBusArrangement` 回 6、这里却报 2，注释与两处实现互相矛盾。渲染面已
            // 泛化到任意声道数（`copy_block` 只处理前两个声道，`audio_abi::clear_outputs`
            // 按 `num_channels` 清零其余），所以这里照实报即可。未协商时
            // `bus_arrangement` 默认 kStereo(3) ⇒ 2。
            bus.channel_count = if this.is_null() {
                2
            } else {
                // SAFETY: `this` 是存活 component（即 `Processor`）。
                unsafe {
                    (*this.cast::<Processor>())
                        .extension_owner
                        .bus_arrangement(direction)
                }
                .count_ones() as i32
            };
            bus.bus_type = 0;
            bus.flags = 1; // kDefaultActive

            // 【为什么用共享常量】宿主的路由界面把总线名直接显示给用户；CLAP 的端口名
            // 是同一件事的另一种 ABI。此前这里写死单字符 'M'、CLAP 那边是空串 ——
            // 同一个插件在两种外壳里显示成两个名字。
            copy_wide_str(&mut bus.name, hifishifter_plugin_core::MAIN_BUS_NAME);
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn component_get_routing_info(
    _this: *mut c_void,
    _in_info: *mut RoutingInfo,
    _out_info: *mut RoutingInfo,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || K_NOT_IMPLEMENTED)
    }
}

unsafe extern "system" fn component_activate_bus(
    _this: *mut c_void,
    _media_type: i32,
    _direction: i32,
    _index: i32,
    _state: i8,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || K_RESULT_OK)
    }
}

unsafe extern "system" fn component_set_active(this: *mut c_void, state: i8) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            let _callback = hifishifter_plugin::ara_callback_scope("setActive");
            let processor = this as *mut Processor;
            // SAFETY: processor 是活动对象。
            unsafe { (*processor).active.store(state as i32, Ordering::SeqCst) };
            // SAFETY: processor 是活动对象。
            let owner = unsafe { (*processor).extension_owner.clone() };
            if state != 0 {
                // 【为什么在 setActive 上重建宿主适配器】组件初始化线程与宿主真正
                // 运行模型/UI 回调的线程可能不同（工程加载线程 vs UI 线程），而
                // `NativeHost` 的所有查询都要求回到它绑定的线程。旧适配器线程不匹配
                // 时，`refresh_ui_inventory` / `refresh_host_geometry` 会静默失败，
                // 表现为"等待宿主音频"。这里用组件持有的 `IHostApplication` 引用
                // 在**当前**线程重建一次；失败只降级为 ARA-only，不会比现状更糟。
                let host = unsafe { (*processor).connection.host_raw() };
                if !host.is_null() && owner.native_adapter_unavailable() {
                    unsafe { owner.rebind_host_adapter(host) };
                }
                // 【为什么记这一行】`setActive` 是 ARA 绑定窗口的关闭点：契约规定
                // `bindToDocumentControllerWithRoles` 只能在它之前调用（ARAVST3.h 的
                // `IPlugInEntryPoint2`）。`ara_bound` 为假就是"宿主把本插件当普通插入
                // 效果器"的直接证据 —— Cubase 实测正是如此，而此前日志里没有任何一行
                // 直接说出这件事，得靠对比两个会话才能推断。
                // 激活序列（恢复挂起预览 / 清上一遍几何 / 主动重同步）由共享生命周期入口给出：
                // CLAP 的 activate 调的是同一个方法。
                owner.component_activated();
                hifishifter_plugin::log_line(&format!(
                    "IComponent::setActive({state}): ara_bound={}",
                    owner.is_ara_bound()
                ));
            } else {
                owner.component_deactivated();
                hifishifter_plugin::log_line(&format!("IComponent::setActive({state})"));
                // 【为什么在这里落盘】`setActive(0)` 是宿主"这次用完了"的时刻，也常常是
                // 挂起前的最后一站（编辑器关掉、工程被卸载）。日志的 2 秒年龄闸兜不住
                // "紧接着就冻住"这一类；卸载点主动落一次，成本是一次 write。
                hifishifter_plugin::diagnostics::flush_pending();
            }
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn component_set_state(this: *mut c_void, state: *mut c_void) -> TResult {
    if this.is_null() || state.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // 【为什么恢复失败也回 OK】`setState` 返回失败时，宿主可能中止该实例的恢复，
    // 或者在重开工程时把插件标成"状态损坏"。一份读不出来的旧存档只该丢掉那份
    // 编辑，不该让整份工程加载失败。
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let bytes = match unsafe { hifishifter_plugin::state_stream::read_state(state) } {
            Ok(bytes) => bytes,
            Err(error) => {
                log::warn!("[state] component setState ignored: unreadable stream: {error}");
                return;
            }
        };
        let owner = unsafe { &(*this.cast::<Processor>()).extension_owner };
        if let Err(error) = owner.restore_state(&bytes) {
            // 【为什么仍回 OK】见上面的说明：一份读不出来的旧存档只该丢掉那份编辑，
            // 不该让整份工程加载失败。但"丢掉"必须是**可见的**：把真因记进恢复状态，
            // 界面报 `restore_unresolved`，诊断包里能读到原因。
            owner.note_restore_failed(&error);
            log::error!(
                "[state] component setState ignored: {error}; the host document load continues"
            );
        }
    }));
    if outcome.is_ok() {
        K_RESULT_OK
    } else {
        K_RESULT_FALSE
    }
}

unsafe extern "system" fn component_get_state(this: *mut c_void, state: *mut c_void) -> TResult {
    if this.is_null() || state.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // 【为什么编码失败也回 OK】`encode_state` 的契约是"永远给出一份可用载荷"；
    // 即使它意外失败，也要写一份合法的空状态，而不是让宿主把这次保存当成失败。
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _callback = hifishifter_plugin::ara_callback_scope("getState");
        let owner = unsafe { &(*this.cast::<Processor>()).extension_owner };
        let bytes = owner.encode_state().unwrap_or_else(|error| {
            log::error!("[state] component getState degraded to an empty payload: {error}");
            Vec::new()
        });
        // 【只在真的写出了一份完整载荷之后才置标记】失败时载荷是空的，控制器仍然
        // 应该拿到一份完整的那一份（它会自己再编码一次）。
        if !bytes.is_empty() {
            owner.mark_component_state_saved();
        }
        unsafe { hifishifter_plugin::state_stream::write_state(state, &bytes) }
    }));
    if matches!(outcome, Ok(Ok(()))) {
        K_RESULT_OK
    } else {
        K_RESULT_FALSE
    }
}

unsafe extern "system" fn audio_query_interface(
    this: *mut c_void,
    iid: *const u8,
    obj: *mut *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_NO_INTERFACE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_NO_INTERFACE, || {
            // SAFETY: this 是 IAudioProcessor 子对象指针。
            let base = unsafe { base_from_audio(this) } as *mut c_void;
            // SAFETY: 转发到基址查询。
            unsafe { component_query_interface(base, iid, obj) }
        })
    }
}

unsafe extern "system" fn audio_add_ref(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || {
            // SAFETY: this 是 IAudioProcessor 子对象指针。
            unsafe { processor_add_ref(base_from_audio(this)) }
        })
    }
}

unsafe extern "system" fn audio_release(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || {
            // SAFETY: this 是 IAudioProcessor 子对象指针。
            unsafe { processor_release(base_from_audio(this)) }
        })
    }
}

unsafe extern "system" fn audio_set_bus_arrangements(
    this: *mut c_void,
    inputs: *mut u64,
    num_inputs: i32,
    outputs: *mut u64,
    num_outputs: i32,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            // 【为什么 0 也算不支持】宿主提出"这条总线不要了"时，正确的回答是
            // `kResultFalse`（"我做不到动态增减总线"），宿主于是沿用我们声明的 1 进 1 出。
            // 假装接受会让 `getBusCount` 与 `getBusInfo` 互相矛盾 —— 对宿主撒谎。
            if num_inputs != 1 || num_outputs != 1 {
                return K_RESULT_FALSE;
            }
            if this.is_null() || inputs.is_null() || outputs.is_null() {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: 宿主按数量提供合法布局数组；本批声明一进一出。
            // 【为什么接受任意布局】此前只认 `kMono`(1) 与 `kStereo`(3)，而多数宿主在
            // `setBusArrangements` 返回 `kResultFalse` 时会把插件**踢出插槽**（用户看到
            // "插件不见了"，且没有提示）。5.1 / 7.1 / 任意环绕轨道因此完全不可用。
            // 现在的取舍：接受宿主给的布局、内部只处理前两个声道、其余保持静音 ——
            // 宁可部分工作，也不要从插槽里消失（渲染面见 `PlaybackSnapshot::copy_block`，
            // 清零点见 `audio_abi::clear_outputs`）。
            let (input, output) = unsafe { (*inputs, *outputs) };
            // 记下协商结果：`getBusArrangement` 必须如实回吐，否则宿主按错误声道数组织缓冲。
            // SAFETY: this 为存活音频接口。
            unsafe { &(*base_from_audio(this)).extension_owner }
                .set_bus_arrangements(input, output);
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn audio_get_bus_arrangement(
    this: *mut c_void,
    direction: i32,
    _index: i32,
    arrangement: *mut u64,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            if this.is_null() || arrangement.is_null() {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: this 为存活音频接口；arrangement 是宿主提供的可写 SpeakerArrangement。
            // 回吐**协商结果**（未协商时默认 kStereo），不再无条件写死 kStereo。
            let negotiated =
                unsafe { &(*base_from_audio(this)).extension_owner }.bus_arrangement(direction);
            unsafe { *arrangement = negotiated };
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn audio_can_process_sample_size(
    _this: *mut c_void,
    symbolic_sample_size: i32,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            if symbolic_sample_size == 0 {
                K_RESULT_OK
            } else {
                K_RESULT_FALSE
            }
        })
    }
}

unsafe extern "system" fn audio_get_latency_samples(_this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || 0)
    }
}

unsafe extern "system" fn audio_setup_processing(
    this: *mut c_void,
    setup: *mut ProcessSetup,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            if this.is_null() || setup.is_null() {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: 宿主提供调用期间可读的 SDK setup 结构。
            let setup = unsafe { &*setup };
            if !setup.sample_rate.is_finite()
                || setup.sample_rate <= 0.0
                || setup.max_samples_per_block <= 0
                || !(0..=2).contains(&setup.process_mode)
            {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: this 是存活的音频接口；setupProcessing 在 process 之前调用。
            let owner = unsafe { &(*base_from_audio(this)).extension_owner };
            // setupProcessing 是宿主 UI 线程上的确定时刻；在这里再解析一次身份，
            // 让包装器/祖先链证据在第一次 process 之前就位（幂等）。
            crate::connection::resolve_and_record_host_identity();
            // 【为什么这里不再写 process mode】它由 owner.setup_processing 一处落定
            // （CLAP 的 activate 调的是同一个方法）。两个写入点必然漂移：VST3 曾经
            // 写 1（kPrefetch），而 CLAP 连写都不写。
            // 诊断：宿主声明的单块上限（不是分配上限；当前实现不依赖它分配）。
            owner.note_max_samples_per_block(setup.max_samples_per_block);
            // 【为什么不再按采样率拒绝】此前只认 44.1/48k，其余 `kResultFalse` —— 而多数宿主
            // 收到 `kResultFalse` 会把插件**整条踢出链路**：96k/192k 工程里用户看到"插件不见了"，
            // 没有任何提示。内部渲染仍按 44.1/48k 出快照，其余率由
            // `PlaybackSnapshot::copy_block` 做线性重采样（降级、可听、有日志）。真正的多率
            // 渲染管线是独立一期工作；**先保证插件在场**。
            if setup.symbolic_sample_size != 0 {
                // 【为什么返回 OK 而不是 `kResultFalse`】`kResultFalse` 会让多数宿主把插件
                // **整条踢出链路**（用户看到"插件不见了"）。我们读不了 f64 平面，但可以在
                // `process` 里按实际宽度静音（`silence_unsupported_sample_size`）—— 静音但在场
                // 是可诊断的降级，优于静默消失。
                //
                // 【为什么不再在这里 `return`】此前的早退把下面两件事一起跳过了：
                // `set_setup_sample_rate`（`process` 选快照用的权威率）与
                // `arm_capture_rendering`（宿主时钟 + 合成队列的装载）。于是"宿主用 64-bit
                // 样本"这一档在日志里表现为**插件什么都不做**：没有时钟、没有捕获、没有一条
                // 能指向原因的记录。现在照常走完 setup，只把"输出会是静音"说清楚。
                //
                // 【为什么日志是 WARN】它此前走 INFO，而默认日志级别看不到 —— 现场日志里
                // `[vst3]` 行数为 **0**，用户报障时我们连"宿主声明了什么"都不知道。
                log::warn!(
                    "[vst3] setupProcessing: sampleSize={} is not 32-bit float; the plugin stays in \
                     the chain and outputs silence (see silence_unsupported_sample_size)",
                    setup.symbolic_sample_size
                );
            }
            // 【接受域与 `render::source` 对齐（8k..=384k）】此前下限是 44.1k，理由是"内部快照
            // 永不降采样"。但宿主率低于 44.1k 时返回 `kResultFalse` 会让多数宿主把插件**整条
            // 踢出链路**（用户看到"插件不见了"，与 `symbolic_sample_size` 同一类失败）。源读取域
            // 本就接受 8k（`render/source.rs`），这里与它对齐：接受后用
            // `PlaybackSnapshot::copy_block` 的线性重采样出音。**低于 44.1k 时是降采样**，线性
            // 插值没有抗混叠滤波 ⇒ 有明显镜像，所以单独记一条警告 —— 可诊断的降级优于静默消失。
            // 真正按宿主率渲染内部快照（消除这次降采样）是独立一期工作。
            if !hifishifter_plugin::render::extension::SUPPORTED_SAMPLE_RATE
                .contains(&setup.sample_rate)
            {
                hifishifter_plugin::log_line(&format!(
                    "[vst3] setupProcessing refused: sampleRate={} is outside 8000..=384000",
                    setup.sample_rate
                ));
                return K_RESULT_FALSE;
            }
            if (setup.sample_rate - 44100.0).abs() > 1e-6
                && (setup.sample_rate - 48000.0).abs() > 1e-6
            {
                let aliasing = if setup.sample_rate < 44100.0 {
                    " The host rate is below the internal snapshot rate, so this is a downsample with \
                 no anti-aliasing filter; expect audible imaging."
                } else {
                    ""
                };
                hifishifter_plugin::log_line(&format!(
                "[vst3] sampleRate={} is not natively rendered; output will be linearly resampled \
                 from the internal 44.1/48k snapshots.{aliasing}",
                setup.sample_rate
            ));
            }
            // 记下权威采样率：`process` 用它（而非 `ProcessContext::sample_rate`）选快照，
            // 保证"setup 接受过的率"在音频线程上不会再被拒（见 `ExtensionOwner::setup_sample_rate`）。
            // SAFETY: this 为存活音频接口。
            let owner = unsafe { &(*base_from_audio(this)).extension_owner };
            hifishifter_plugin::log_line(&format!(
                "IAudioProcessor::setupProcessing mode={} rate={}",
                setup.process_mode, setup.sample_rate
            ));
            // 【为什么采样率与离线准备在这里一起落定】`setupProcessing` 是 SDK 保证在任何
            // `process` 之前、且在宿主 UI 线程上被调用的唯一时刻：宿主时钟、合成队列与
            // `prepare_owner` 都必须在第一块之前就位，离线渲染更必须在出第一块之前把结果
            // 准备好（否则产物里是静音，属于数据正确性失败）。CLAP 没有独立的 setup 回调，
            // 它由 `activate` 调同一个方法（见 `ExtensionOwner::setup_processing`）。
            //
            // 【为什么失败仍返回 `kResultOk`】`kResultFalse` 会让多数宿主把插件**整个踢出
            // 链路**（用户看到"插件不见了"，没有任何提示）。保留插件则离线产物静音，且日志里
            // 有一条明确的原因 —— 可诊断的降级优于静默的消失。
            if let Err(error) = owner.setup_processing(setup.sample_rate, setup.process_mode == 2) {
                hifishifter_plugin::log_line(&format!(
                    "Offline preparation failed after setupProcessing: {error}. Keeping the plugin in the chain; offline output will be silent until preparation succeeds."
                ));
                return K_RESULT_OK;
            }
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn audio_set_processing(this: *mut c_void, state: i8) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            // SDK 允许从音频线程调用此函数；禁止触发同步文件日志。
            if this.is_null() {
                return K_INVALID_ARGUMENT;
            }
            let owner = unsafe { &(*base_from_audio(this)).extension_owner };
            // 处理开始/停止的整条序列由共享生命周期入口给出（CLAP 的
            // start_processing / stop_processing 调的是同一对方法）。
            if state == 0 {
                owner.processing_stopped();
            } else {
                owner.processing_started(owner.setup_process_mode() == 2);
            }
            K_RESULT_OK
        })
    }
}

/// 宿主音频回调：完整渲染调度 + PCM 快照输出都在 `audio_process_inner` 里完成；
/// 本层负责 panic 遏制与慢块计量。
///
/// 【为什么守卫必须在 extern 函数体里】本回调由**宿主音频线程**调用，panic 越过
/// `extern "system"` 边界是 UB，而且会带走整个 DAW 会话（thread-model.md 的统一纪律，
/// `check-ffi-guards.py` 按入口强制）。捕获后输出静音（不留上一次的残留），并只做原子
/// 计数：音频线程不得写文件、不得加锁等待。
///
/// 【为什么计数与慢块在共享层】`crate::audio_stats` 是两种格式共用的一份读数：CLAP 的
/// process 记的是同一组原子量。此前它们长在本文件里，于是 CLAP 会话的诊断包永远报 0。
unsafe extern "system" fn audio_process(this: *mut c_void, data: *mut c_void) -> TResult {
    let started = std::time::Instant::now();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        audio_process_inner(this, data)
    }));
    // 【为什么只记原子量而不打日志】音频线程不能写文件、也不能抢限流表/日志锁
    // （`realtime_callbacks_do_not_enter_the_file_logger`）—— 而慢块恰恰在最坏时刻
    // 出现。计数 + 峰值进原子量，由诊断包（`audioSlowBlockCount` / `audioSlowBlockPeakMs`）
    // 落盘；既有测试保证健康小块零日志零分配。
    hifishifter_plugin::audio_stats::note_block_elapsed(started.elapsed());
    match outcome {
        Ok(result) => result,
        Err(_) => {
            hifishifter_plugin::audio_stats::note_panic();
            // SAFETY: 宿主提供的 ProcessData；清空失败（形状非法）也只能返回 OK，
            // 不能二次 panic。
            let _ = unsafe { hifishifter_plugin::audio_abi::clear_outputs(data.cast()) };
            K_RESULT_OK
        }
    }
}

unsafe fn audio_process_inner(this: *mut c_void, data: *mut c_void) -> TResult {
    // SAFETY: VST3 宿主按 SDK 布局提供回调数据，函数内部处理空指针与非法字段。
    if this.is_null() {
        return K_INVALID_ARGUMENT;
    }
    let shape = unsafe { hifishifter_plugin::audio_abi::validate(data.cast()) };
    // 【为什么 Capture 的观察与捕获在形状判定**之前】** 见 `ExtensionOwner::capture_observe`：
    // 录制只依赖“宿主给的位置”与“宿主给的输入”，与输出总线的形状无关。此前它在下面的
    // `num_outputs == 0` 早退之后 —— 于是“宿主没接我们的输出”这一个无关事实会让插件
    // 既录不到东西，又让 `sawContext` 永不置位（界面上的录制键一直是灰的）。
    //
    // 只跳过 `InvalidArgument`（data 本身非法）：那种情况下连字段读取都不该做。
    let mut evidence = None;
    if !matches!(
        shape,
        Err(hifishifter_plugin::audio_abi::BufferError::InvalidArgument)
    ) {
        // SAFETY: 宿主持有 Processor；data 的字段布局由 `validate` 的调用契约保证。
        let probe = unsafe { &mut *data.cast::<hifishifter_plugin::audio_abi::ProcessData>() };
        // SAFETY: this 是存活的音频接口子对象。
        let owner = unsafe { &(*base_from_audio(this)).extension_owner };
        // 【T23】`process` 是宿主**一定会周期性到达**的少数入口之一，因此它是“宿主不再
        // 回调”这条死路在插件侧最可靠的出口；样本精度也在这一步记账。两者都在
        // `begin_process_block` 里（CLAP 的 process 调的是同一个方法）—— 它们必须
        // 发生在任何形状判定之前：输出总线形状不合法时，录制与“为什么静音”照样要记。
        owner.begin_process_block(probe.symbolic_sample_size);
        // 【为什么必须要求 32-bit 浮点】非 32-bit 时 `channelBuffers32` 那个联合体成员
        // 实际是 `channelBuffers64`，按 `f32` 读会读到垃圾。
        if probe.symbolic_sample_size == 0 && !probe.process_context.is_null() {
            // SAFETY: VST3 processContext 的完整 SDK 结构在当前回调期间存活。
            let context = unsafe { &*probe.process_context };
            // 【为什么在这里转成中立描述】VST3 的 state 位只在这一处解码；之后只看事实。
            let block = hifishifter_plugin::block_context::BlockContext::from_vst3(context);
            // 【观察顺序：离线 pass → 捕获 → 宿主采样】三步的顺序与依赖写在
            // `observe_input_block` 里（CLAP 走的是同一个方法），外壳不再复述。
            evidence = unsafe { owner.capture_observe(probe, block) };
        }
    }
    match shape {
        Ok(()) => {
            // SAFETY: 宿主持有 Processor，validate已验证当前数据和音频总线。
            let data = unsafe { &mut *data.cast::<hifishifter_plugin::audio_abi::ProcessData>() };
            if data.num_samples == 0 || data.num_outputs == 0 {
                return K_RESULT_OK;
            }
            // SAFETY: this 是存活的音频接口子对象。
            let owner = unsafe { &(*base_from_audio(this)).extension_owner };
            // 【为什么先翻译成中立块再仲裁】输出通路的每一道判据（门控、in-place 不清、
            // 分层拷贝前不预清、离线失败、未知形态直通）都只与“这一块多长、宿主给了
            // 什么平面、要不要直通”有关，与宿主是 VST3 还是 CLAP 无关。翻译一次之后
            // 两种格式走的是同一段代码（见 `render::extension::render_block`）。
            let context = if data.process_context.is_null() {
                None
            } else {
                // SAFETY: VST3 processContext 的完整 SDK 结构在当前回调期间存活。
                Some(hifishifter_plugin::block_context::BlockContext::from_vst3(
                    unsafe { &*data.process_context },
                ))
            };
            // SAFETY: validate 已确认输出总线非空、非空平面至少含 num_samples 帧。
            let Some(mut block) = (unsafe { hifishifter_plugin::audio_abi::block_from_vst3(data) })
            else {
                return K_RESULT_OK;
            };
            // SAFETY: 与 `block_from_vst3` 同一份宿主缓冲，且只在本次回调内使用。
            match unsafe { owner.render_block(&mut block, context, evidence) } {
                hifishifter_plugin::render::extension::RenderOutcome::Done => K_RESULT_OK,
                hifishifter_plugin::render::extension::RenderOutcome::NotReady => K_RESULT_FALSE,
                hifishifter_plugin::render::extension::RenderOutcome::Invalid => K_INVALID_ARGUMENT,
                hifishifter_plugin::render::extension::RenderOutcome::Unsupported => {
                    // 样本宽度不支持（kSample64）时按实际宽度静音并留在链路里；其余形状
                    // 问题仍按失败上报 —— 见 `silence_unsupported_sample_size`。
                    if unsafe {
                        hifishifter_plugin::audio_abi::silence_unsupported_sample_size(
                            data as *mut hifishifter_plugin::audio_abi::ProcessData,
                        )
                    } {
                        K_RESULT_OK
                    } else {
                        K_RESULT_FALSE
                    }
                }
            }
        }
        Err(hifishifter_plugin::audio_abi::BufferError::InvalidArgument) => K_INVALID_ARGUMENT,
        Err(hifishifter_plugin::audio_abi::BufferError::UnsupportedFormat) => {
            // 样本宽度不支持（kSample64）时按实际宽度静音并留在链路里；其余形状问题
            // （多总线等）仍按失败上报 —— 见 `silence_unsupported_sample_size`。
            if unsafe {
                hifishifter_plugin::audio_abi::silence_unsupported_sample_size(
                    data.cast::<hifishifter_plugin::audio_abi::ProcessData>(),
                )
            } {
                K_RESULT_OK
            } else {
                K_RESULT_FALSE
            }
        }
    }
}
unsafe extern "system" fn audio_get_tail_samples(_this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || 0)
    }
}

static COMPONENT_VTBL: ComponentVtbl = ComponentVtbl {
    query_interface: component_query_interface,
    add_ref: component_add_ref,
    release: component_release,
    initialize: component_initialize,
    terminate: component_terminate,
    get_controller_class_id: component_get_controller_class_id,
    set_io_mode: component_set_io_mode,
    get_bus_count: component_get_bus_count,
    get_bus_info: component_get_bus_info,
    get_routing_info: component_get_routing_info,
    activate_bus: component_activate_bus,
    set_active: component_set_active,
    set_state: component_set_state,
    get_state: component_get_state,
};

static AUDIO_VTBL: AudioProcessorVtbl = AudioProcessorVtbl {
    query_interface: audio_query_interface,
    add_ref: audio_add_ref,
    release: audio_release,
    set_bus_arrangements: audio_set_bus_arrangements,
    get_bus_arrangement: audio_get_bus_arrangement,
    can_process_sample_size: audio_can_process_sample_size,
    get_latency_samples: audio_get_latency_samples,
    setup_processing: audio_setup_processing,
    set_processing: audio_set_processing,
    process: audio_process,
    get_tail_samples: audio_get_tail_samples,
};

// ---------------------------------------------------------------------------
// 编辑器控制器对象：内嵌原GUI的原生view入口，编辑会话关联另由connection提供。
// ---------------------------------------------------------------------------

/// `IEditController` 的 vtbl（`IPluginBase` 之后是 13 个控制器方法）。
///
/// 目前控制器参数尚未使用；createView返回真实原生视图。REAPER需要getControllerClassId
/// 指向一个真实类，
/// 否则会判定插入失败并卸载模块。
#[repr(C)]
pub struct EditControllerVtbl {
    pub query_interface:
        unsafe extern "system" fn(*mut c_void, *const u8, *mut *mut c_void) -> TResult,
    pub add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub release: unsafe extern "system" fn(*mut c_void) -> u32,
    pub initialize: unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult,
    pub terminate: unsafe extern "system" fn(*mut c_void) -> TResult,
    pub set_component_state: unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult,
    pub set_state: unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult,
    pub get_state: unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult,
    pub get_parameter_count: unsafe extern "system" fn(*mut c_void) -> i32,
    pub get_parameter_info: unsafe extern "system" fn(*mut c_void, i32, *mut c_void) -> TResult,
    pub get_param_string_by_value:
        unsafe extern "system" fn(*mut c_void, u32, f64, *mut u16) -> TResult,
    pub get_param_value_by_string:
        unsafe extern "system" fn(*mut c_void, u32, *mut u16, *mut f64) -> TResult,
    pub normalized_param_to_plain: unsafe extern "system" fn(*mut c_void, u32, f64) -> f64,
    pub plain_param_to_normalized: unsafe extern "system" fn(*mut c_void, u32, f64) -> f64,
    pub get_param_normalized: unsafe extern "system" fn(*mut c_void, u32) -> f64,
    pub set_param_normalized: unsafe extern "system" fn(*mut c_void, u32, f64) -> TResult,
    pub set_component_handler: unsafe extern "system" fn(*mut c_void, *mut c_void) -> TResult,
    pub create_view: unsafe extern "system" fn(*mut c_void, *const c_char) -> *mut c_void,
}

#[repr(C)]
struct EditController {
    vtbl: *const EditControllerVtbl,
    refcount: AtomicI32,
    connection_vtbl: *const crate::connection::ConnectionVtbl,
    connection: crate::connection::ConnectionState,
    editor_link: Arc<hifishifter_plugin::editor::EditorLink>,
    /// 控制器先于路由拿到状态时的暂存。
    ///
    /// 【为什么需要】宿主可以只走 `IEditController` 通道；`setComponentState` /
    /// `setState` 往往发生在 `createView` 与视图连接之前，此时 `editor_link` 还没有
    /// owner。先存下来，等 `setComponentHandler` / `createView` 时补投。
    pending_state: std::sync::Mutex<Option<Vec<u8>>>,
}

impl EditController {
    fn new() -> Self {
        Self {
            vtbl: &EDIT_CONTROLLER_VTBL,
            refcount: AtomicI32::new(1),
            connection_vtbl: &CONTROLLER_CONNECTION_VTBL,
            connection: Default::default(),
            editor_link: {
                let link = Arc::new(Default::default());
                // 控制器在视图之前就可能持有 owner（宿主可以只走 IEditController 通道），
                // 于是它也要进心跳表，否则那段时间里没有任何人推进宿主侧周期工作。
                <hifishifter_plugin::editor::EditorLink>::register_heartbeat(&link);
                link
            },
            pending_state: std::sync::Mutex::new(None),
        }
    }

    /// 把暂存状态交给 owner；owner 还不可用时原样放回。
    fn flush_pending_state(&self) {
        let bytes = self
            .pending_state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take();
        let Some(bytes) = bytes else {
            return;
        };
        match self.editor_link.owner() {
            Ok(owner) => {
                if let Err(error) = owner.restore_state(&bytes) {
                    // 【为什么记进恢复读数】与 `IComponent::setState` 同一条纪律：失败必须
                    // 在界面与诊断包里可见（`restore_unresolved`），否则用户只看到
                    // "参数没了"，日志里连一行错都没有。
                    owner.note_restore_failed(&error);
                    log::error!(
                        "[state] controller pending state ignored: {error}; the host load continues"
                    );
                }
            }
            Err(_) => {
                *self
                    .pending_state
                    .lock()
                    .unwrap_or_else(|error| error.into_inner()) = Some(bytes);
            }
        }
    }

    /// 控制器通道的状态载荷：owner 可用时镜像组件状态，否则用暂存/空状态。
    ///
    /// # 组件已经写过时只回一个标记
    ///
    /// VST3 要求组件与控制器各自 `getState`，而宿主会把两份字节都放进工程文件。
    /// 两份内容逐字节相同时，工程体积里有一半是同一份文档 —— 真机取证：`<VST>`
    /// 块里两份 251 KB 的 JSON，SHA-1 相同。组件已经写完时控制器只需回
    /// [`CONTROLLER_STATE_MARKER`]，读回来被认出就是 no-op。
    ///
    /// 【为什么这样是安全的】标记是"组件那一份已经在了"的断言，而宿主调
    /// `getState` 的顺序永远是组件在前（VST3 的保存顺序）。若宿主只保存控制器
    /// （不调组件 `getState`），标记不会被置上，控制器照旧写完整载荷。
    fn state_bytes(&self) -> Vec<u8> {
        if let Ok(owner) = self.editor_link.owner() {
            if owner.component_state_saved() {
                return CONTROLLER_STATE_MARKER.to_vec();
            }
            return owner.encode_state().unwrap_or_else(|error| {
                log::error!("[state] controller getState degraded to an empty payload: {error}");
                Vec::new()
            });
        }
        self.pending_state
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
            .unwrap_or_else(hifishifter_plugin::state_channel::empty_state_payload)
    }

    /// 控制器通道的恢复：owner 可用就直接应用，否则暂存。
    fn restore_bytes(&self, bytes: Vec<u8>) {
        if bytes.is_empty() {
            return;
        }
        // 组件那一份已经恢复过了（见 `state_bytes`）：这是它的占位标记，不是数据。
        if bytes.as_slice() == CONTROLLER_STATE_MARKER {
            // 标记的含义就是"组件那一份已经在了"。这里不再置位：读到标记说明这次
            // 加载的工程里组件载荷确实存在，而组件自己的 `setState` 会把标记置上。
            return;
        }
        match self.editor_link.owner() {
            Ok(owner) => {
                if let Err(error) = owner.restore_state(&bytes) {
                    // 【为什么与组件通道同一条】两条通道（`IComponent::setState` 与
                    // `IEditController::setState`）读的是同一份载荷、失败的是同一件事；
                    // 只在其中一条记读数，等于让另一半用户看不到"参数没读回来"。
                    owner.note_restore_failed(&error);
                    log::error!(
                        "[state] controller setState ignored: {error}; the host load continues"
                    );
                }
            }
            Err(_) => {
                *self
                    .pending_state
                    .lock()
                    .unwrap_or_else(|error| error.into_inner()) = Some(bytes);
            }
        }
    }
}

unsafe extern "system" fn edit_controller_query_interface(
    this: *mut c_void,
    iid: *const u8,
    obj: *mut *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_NO_INTERFACE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_NO_INTERFACE, || {
            if obj.is_null() {
                return K_INVALID_ARGUMENT;
            }
            // SAFETY: obj 是宿主提供的输出槽。
            unsafe { *obj = std::ptr::null_mut() };
            if unsafe { crate::connection::is_connection(iid) } {
                let controller = this as *mut EditController;
                unsafe {
                    edit_controller_add_ref(this);
                    *obj = std::ptr::addr_of_mut!((*controller).connection_vtbl).cast();
                }
                return K_RESULT_OK;
            }
            if unsafe { iid_matches(iid, IID_FUNKNOWN) }
                || unsafe { iid_matches(iid, IID_IPLUGIN_BASE) }
                || unsafe { iid_matches(iid, IID_IEDIT_CONTROLLER) }
            {
                let controller = this as *const EditController;
                // SAFETY: this 是活动控制器对象。
                unsafe { (*controller).refcount.fetch_add(1, Ordering::AcqRel) };
                // SAFETY: 输出槽非空。
                unsafe { *obj = this };
                return K_RESULT_OK;
            }
            log_query_interface_miss("controller", iid);
            K_NO_INTERFACE
        })
    }
}

unsafe extern "system" fn edit_controller_add_ref(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || {
            let controller = this as *const EditController;
            // SAFETY: this 是活动控制器对象。
            unsafe { (*controller).refcount.fetch_add(1, Ordering::AcqRel) as u32 + 1 }
        })
    }
}

unsafe extern "system" fn edit_controller_release(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || {
            let controller = this as *mut EditController;
            // SAFETY: this 是活动控制器对象。
            let previous = unsafe { (*controller).refcount.fetch_sub(1, Ordering::AcqRel) };
            let remaining = previous - 1;
            if remaining == 0 {
                // SAFETY: 引用计数归零，且没有其它持有者。
                unsafe { drop(Box::from_raw(controller)) };
            }
            remaining as u32
        })
    }
}

unsafe extern "system" fn edit_controller_initialize(
    this: *mut c_void,
    context: *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            unsafe {
                (*(this as *mut EditController))
                    .connection
                    .initialize(context);
            }
            hifishifter_plugin::log_line("IEditController::initialize");
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn edit_controller_terminate(this: *mut c_void) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            unsafe {
                let controller = &*(this as *mut EditController);
                controller.editor_link.clear();
                let _ = controller
                    .editor_link
                    .set_component_handler(std::ptr::null_mut());
                controller.connection.close();
            }
            hifishifter_plugin::log_line("IEditController::terminate");
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn edit_controller_set_component_state(
    this: *mut c_void,
    state: *mut c_void,
) -> TResult {
    if this.is_null() || state.is_null() {
        return K_INVALID_ARGUMENT;
    }
    // 【为什么不再回 `E_NOTIMPL`】少数宿主只走控制器通道；回 not-implemented 会让
    // 它们保存/恢复不到任何编辑。这里与 `IComponent::setState` 共用同一份恢复逻辑。
    hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
        let controller = unsafe { &*(this as *const EditController) };
        match unsafe { hifishifter_plugin::state_stream::read_state(state) } {
            Ok(bytes) => {
                controller.restore_bytes(bytes);
                K_RESULT_OK
            }
            Err(error) => {
                log::warn!("[state] controller setComponentState ignored: {error}");
                K_RESULT_OK
            }
        }
    })
}

unsafe extern "system" fn edit_controller_set_state(
    this: *mut c_void,
    state: *mut c_void,
) -> TResult {
    if this.is_null() || state.is_null() {
        return K_INVALID_ARGUMENT;
    }
    hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
        let controller = unsafe { &*(this as *const EditController) };
        match unsafe { hifishifter_plugin::state_stream::read_state(state) } {
            Ok(bytes) => {
                controller.restore_bytes(bytes);
                K_RESULT_OK
            }
            Err(error) => {
                log::warn!("[state] controller setState ignored: {error}");
                K_RESULT_OK
            }
        }
    })
}

unsafe extern "system" fn edit_controller_get_state(
    this: *mut c_void,
    state: *mut c_void,
) -> TResult {
    if this.is_null() || state.is_null() {
        return K_INVALID_ARGUMENT;
    }
    hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
        let controller = unsafe { &*(this as *const EditController) };
        let bytes = controller.state_bytes();
        match unsafe { hifishifter_plugin::state_stream::write_state(state, &bytes) } {
            Ok(()) => K_RESULT_OK,
            Err(error) => {
                log::warn!("[state] controller getState could not write: {error}");
                K_RESULT_FALSE
            }
        }
    })
}

unsafe extern "system" fn edit_controller_get_parameter_count(_this: *mut c_void) -> i32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || 0)
    }
}

unsafe extern "system" fn edit_controller_get_parameter_info(
    _this: *mut c_void,
    _index: i32,
    _info: *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || K_NOT_IMPLEMENTED)
    }
}

unsafe extern "system" fn edit_controller_get_param_string_by_value(
    _this: *mut c_void,
    _id: u32,
    _value: f64,
    _string: *mut u16,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || K_NOT_IMPLEMENTED)
    }
}

unsafe extern "system" fn edit_controller_get_param_value_by_string(
    _this: *mut c_void,
    _id: u32,
    _string: *mut u16,
    _value: *mut f64,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || K_NOT_IMPLEMENTED)
    }
}

unsafe extern "system" fn edit_controller_normalized_param_to_plain(
    _this: *mut c_void,
    _id: u32,
    value: f64,
) -> f64 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0.0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0.0, || value)
    }
}

unsafe extern "system" fn edit_controller_plain_param_to_normalized(
    _this: *mut c_void,
    _id: u32,
    value: f64,
) -> f64 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0.0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0.0, || value)
    }
}

unsafe extern "system" fn edit_controller_get_param_normalized(
    _this: *mut c_void,
    _id: u32,
) -> f64 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0.0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0.0, || 0.0)
    }
}

unsafe extern "system" fn edit_controller_set_param_normalized(
    _this: *mut c_void,
    _id: u32,
    _value: f64,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || K_NOT_IMPLEMENTED)
    }
}

unsafe extern "system" fn edit_controller_set_component_handler(
    this: *mut c_void,
    handler: *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            if this.is_null() {
                return K_INVALID_ARGUMENT;
            }
            let controller = unsafe { &*(this as *const EditController) };
            // SAFETY: handler 由宿主在 setComponentHandler 契约下传入，本次调用期间可读。
            if unsafe { controller.editor_link.set_component_handler(handler) }.is_err() {
                return K_RESULT_FALSE;
            }
            hifishifter_plugin::log_line(&format!(
                "IEditController::setComponentHandler({})",
                if handler.is_null() {
                    "null"
                } else {
                    "connected"
                }
            ));
            // 宿主连接控制器后，路由通常已经建立；补投早到的控制器状态。
            controller.flush_pending_state();
            K_RESULT_OK
        })
    }
}

unsafe extern "system" fn edit_controller_create_view(
    this: *mut c_void,
    name: *const c_char,
) -> *mut c_void {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `std::ptr::null_mut()` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(std::ptr::null_mut(), || {
            if this.is_null()
                || name.is_null()
                || unsafe { std::ffi::CStr::from_ptr(name) }.to_bytes() != b"editor"
            {
                return std::ptr::null_mut();
            }
            // 【为什么是 WARN】它是"宿主真的要开窗了"的唯一证据。放在 INFO 上时，
            // 用户日志里连这一行都没有，于是"面板空白"到底是没开窗还是开窗失败无从判断。
            hifishifter_plugin::gui_log_line("IEditController::createView -> native editor");
            // 【临时探针】HIFISHIFTER_NO_VIEW=1 时完全不产生 IPlugView，用来判定
            // "宿主冻结"是否出在我们这套视图实现上。
            if std::env::var("HIFISHIFTER_NO_VIEW").is_ok_and(|value| value.trim() == "1") {
                hifishifter_plugin::gui_log_line("createView suppressed by HIFISHIFTER_NO_VIEW");
                return std::ptr::null_mut();
            }
            let controller = unsafe { &*(this as *const EditController) };
            let view = crate::view::create_view_with_link(controller.editor_link.clone());
            // 视图创建后路由可能已可用；把早到的控制器状态补投一次（不可用则放回）。
            controller.flush_pending_state();
            view
        })
    }
}

static EDIT_CONTROLLER_VTBL: EditControllerVtbl = EditControllerVtbl {
    query_interface: edit_controller_query_interface,
    add_ref: edit_controller_add_ref,
    release: edit_controller_release,
    initialize: edit_controller_initialize,
    terminate: edit_controller_terminate,
    set_component_state: edit_controller_set_component_state,
    set_state: edit_controller_set_state,
    get_state: edit_controller_get_state,
    get_parameter_count: edit_controller_get_parameter_count,
    get_parameter_info: edit_controller_get_parameter_info,
    get_param_string_by_value: edit_controller_get_param_string_by_value,
    get_param_value_by_string: edit_controller_get_param_value_by_string,
    normalized_param_to_plain: edit_controller_normalized_param_to_plain,
    plain_param_to_normalized: edit_controller_plain_param_to_normalized,
    get_param_normalized: edit_controller_get_param_normalized,
    set_param_normalized: edit_controller_set_param_normalized,
    set_component_handler: edit_controller_set_component_handler,
    create_view: edit_controller_create_view,
};

/// 从真实connection子对象回到对应拥有者，所有接口共享同一个COM引用计数。
unsafe fn processor_from_connection(this: *mut c_void) -> *mut Processor {
    unsafe {
        this.cast::<u8>()
            .sub(offset_of!(Processor, connection_vtbl))
            .cast()
    }
}
unsafe fn controller_from_connection(this: *mut c_void) -> *mut EditController {
    unsafe {
        this.cast::<u8>()
            .sub(offset_of!(EditController, connection_vtbl))
            .cast()
    }
}

/// 从 `IProcessContextRequirements` 子对象回到 `Processor`（手法同 `connection_vtbl`）。
unsafe fn base_from_context_requirements(this: *mut c_void) -> *mut Processor {
    unsafe {
        this.cast::<u8>()
            .sub(offset_of!(Processor, context_requirements_vtbl))
            .cast()
    }
}

// ── 我们要宿主提供哪些 `ProcessContext` 字段 ────────────────────────────────────
//
// 【为什么必须精确，而不是"全都要"】这个掩码在 Setup Done 时被问一次，
// **之后不可更改**（SDK 原文 "It cannot be changed afterwards."）。两个方向都有代价：
//
// * 要得**太少** ⇒ 那个字段的有效位永远不置位。代价是**可检测的**（我们本来就读有效位，
//   读不到就退回上一有效读数），且只影响需要它的那一个功能。
// * 要得**太多** ⇒ 宿主为**每一个音频块**多做一份用不上的计算（和弦识别、MIDI 时钟
//   分辨率都要按块算）。代价是**不可检测的**：没有任何日志、没有错误，只表现为
//   "这个插件让工程变慢了"。
//
// 因此这里只要**真正消费**的字段，并逐位注明消费点。将来新增需求时改这一处即可 ——
// 代价只是"本次会话里旧实例拿不到"，而不是"永远拿不到"。

/// `kSystemTimeValid`：`TransportClock` 的诊断读数（`render/transport.rs` 的 `observe`）。
const NEED_SYSTEM_TIME: u32 = 1 << 0;
/// `kContTimeValid`：诊断读数；也是"这一块是不是循环回卷"的旁证。
const NEED_CONTINUOUS_TIME_SAMPLES: u32 = 1 << 1;
/// `kProjectTimeMusicValid`：小节/拍显示，以及 Capture 的区间按小节对齐。
const NEED_PROJECT_TIME_MUSIC: u32 = 1 << 2;
// 【已删除 `NEED_BAR_POSITION_MUSIC`】注释写着"网格吸附要用小节线"，而全仓**没有
// 任何读者**：吸附用的是 `projectTimeMusic` 与 `tempo`（见 `snap` 与 `TimeRuler`）。
// 团队自己的纪律是"不消费就不要"——多要一位的代价是宿主为**每一个音频块**多算一份，
// 而且不可检测。
/// `kCycleValid`：Capture 的"只录循环区间"需要循环起止。
const NEED_CYCLE_MUSIC: u32 = 1 << 4;
/// `kTempoValid`：`TransportClock::tempo()` 的**唯一**来源。
const NEED_TEMPO: u32 = 1 << 6;
/// `kTimeSigValid`：`TransportClock::time_signature()` 的唯一来源。
const NEED_TIME_SIGNATURE: u32 = 1 << 7;
/// `kPlaying` / `kCycleActive` / `kRecording`。**没有这一位，`kPlaying` 是未定义的**，
/// 而 `audio_process_inner` 与 Capture 录制都靠它区分"停播"与"播放"。
const NEED_TRANSPORT_STATE: u32 = 1 << 10;

/// `IProcessContextRequirements::getProcessContextRequirements` 的返回值。
///
/// 【为什么是**并集**而不是按当前模式二选一】这个值在 Setup Done 时被问一次，
/// 而那时我们还**不知道**宿主会不会绑定 ARA（ARA 绑定允许发生在这个调用之前，
/// 见 `ARAVST3.h:165`；但宿主也可以完全不绑）。两条路径的需求不同：
/// ARA 路径要 tempo / 拍号，Capture 路径要 transportState / 循环。
/// 二选一必然有一半场景拿不到数据，所以取并集。
pub(crate) fn process_context_requirements() -> u32 {
    NEED_SYSTEM_TIME
        | NEED_CONTINUOUS_TIME_SAMPLES
        | NEED_PROJECT_TIME_MUSIC
        | NEED_CYCLE_MUSIC
        | NEED_TEMPO
        | NEED_TIME_SIGNATURE
        | NEED_TRANSPORT_STATE
}

unsafe extern "system" fn pcr_query(
    this: *mut c_void,
    iid: *const u8,
    out: *mut *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_NO_INTERFACE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_NO_INTERFACE, || unsafe {
            component_query_interface(base_from_context_requirements(this).cast(), iid, out)
        })
    }
}

unsafe extern "system" fn pcr_add_ref(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        hifishifter_plugin_core::guard_ffi(0, || unsafe {
            processor_add_ref(base_from_context_requirements(this))
        })
    }
}

unsafe extern "system" fn pcr_release(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        hifishifter_plugin_core::guard_ffi(0, || unsafe {
            processor_release(base_from_context_requirements(this))
        })
    }
}

/// `IProcessContextRequirements::getProcessContextRequirements`。
///
/// 【为什么忽略 `this`】需求集是**模块级**常量，不随实例变化。`this` 仍参与
/// `addRef`/`release`（引用计数必须落在拥有者上），但这里不需要反解对象。
unsafe extern "system" fn pcr_get_process_context_requirements(_this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        // 返回 0 的语义是"什么都不要"，是安全的降级：宿主少发信息，我们按有效位退回默认。
        hifishifter_plugin_core::guard_ffi(0, process_context_requirements)
    }
}

unsafe extern "system" fn pc_query(
    this: *mut c_void,
    iid: *const u8,
    out: *mut *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || unsafe {
            component_query_interface(processor_from_connection(this).cast(), iid, out)
        })
    }
}
unsafe extern "system" fn pc_add(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || unsafe {
            processor_add_ref(processor_from_connection(this))
        })
    }
}
unsafe extern "system" fn pc_release(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || unsafe {
            processor_release(processor_from_connection(this))
        })
    }
}
unsafe extern "system" fn pc_connect(this: *mut c_void, other: *mut c_void) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            let processor = unsafe { &*processor_from_connection(this) };
            let result = unsafe { processor.connection.connect(other) };
            if result == K_RESULT_OK {
                let sent = processor.connection.send(Some(processor.route.token()));
                hifishifter_plugin::log_line(&format!(
                    "processor connection route sent result={sent}"
                ));
            }
            result
        })
    }
}
unsafe extern "system" fn pc_disconnect(this: *mut c_void, other: *mut c_void) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            unsafe { &*processor_from_connection(this) }
                .connection
                .disconnect(other)
        })
    }
}
unsafe extern "system" fn pc_notify(this: *mut c_void, message: *mut c_void) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            let processor = unsafe { &*processor_from_connection(this) };
            match unsafe { crate::connection::read(message) } {
                Ok(crate::connection::Message::RequestRoute) => {
                    processor.connection.send(Some(processor.route.token()))
                }
                _ => K_RESULT_FALSE,
            }
        })
    }
}
unsafe extern "system" fn cc_query(
    this: *mut c_void,
    iid: *const u8,
    out: *mut *mut c_void,
) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || unsafe {
            edit_controller_query_interface(controller_from_connection(this).cast(), iid, out)
        })
    }
}
unsafe extern "system" fn cc_add(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || unsafe {
            edit_controller_add_ref(controller_from_connection(this).cast())
        })
    }
}
unsafe extern "system" fn cc_release(this: *mut c_void) -> u32 {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `0` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(0, || unsafe {
            edit_controller_release(controller_from_connection(this).cast())
        })
    }
}
unsafe extern "system" fn cc_connect(this: *mut c_void, other: *mut c_void) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            let controller = unsafe { &*controller_from_connection(this) };
            let result = unsafe { controller.connection.connect(other) };
            if result == K_RESULT_OK {
                let sent = controller.connection.send(None);
                hifishifter_plugin::log_line(&format!(
                    "controller connection route requested result={sent}"
                ));
            }
            result
        })
    }
}
unsafe extern "system" fn cc_disconnect(this: *mut c_void, other: *mut c_void) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            let controller = unsafe { &*controller_from_connection(this) };
            let result = controller.connection.disconnect(other);
            if result == K_RESULT_OK {
                controller.editor_link.clear();
            }
            result
        })
    }
}
unsafe extern "system" fn cc_notify(this: *mut c_void, message: *mut c_void) -> TResult {
    {
        // 【FFI 守卫】本入口被宿主调用：panic 越界 = abort（宿主崩溃）。
        // 拦成 `K_RESULT_FALSE` 并记日志 —— 全部入口的统一纪律（thread-model.md）。
        hifishifter_plugin_core::guard_ffi(K_RESULT_FALSE, || {
            let controller = unsafe { &*controller_from_connection(this) };
            match unsafe { crate::connection::read(message) } {
                Ok(crate::connection::Message::Route { pid, token }) => {
                    match controller.editor_link.bind(pid, &token) {
                        Ok(()) => {
                            hifishifter_plugin::log_line(
                                "controller editor route bound to actual processor",
                            );
                            K_RESULT_OK
                        }
                        Err(error) => {
                            hifishifter_plugin::log_line(&format!(
                                "controller editor route rejected: {error}"
                            ));
                            K_RESULT_FALSE
                        }
                    }
                }
                _ => K_RESULT_FALSE,
            }
        })
    }
}
static PROCESSOR_CONNECTION_VTBL: crate::connection::ConnectionVtbl =
    crate::connection::ConnectionVtbl {
        base: UnknownVtbl {
            query: pc_query,
            add: pc_add,
            release: pc_release,
        },
        connect: pc_connect,
        disconnect: pc_disconnect,
        notify: pc_notify,
    };
static PROCESS_CONTEXT_REQUIREMENTS_VTBL: ProcessContextRequirementsVtbl =
    ProcessContextRequirementsVtbl {
        base: UnknownVtbl {
            query: pcr_query,
            add: pcr_add_ref,
            release: pcr_release,
        },
        get_process_context_requirements: pcr_get_process_context_requirements,
    };

static CONTROLLER_CONNECTION_VTBL: crate::connection::ConnectionVtbl =
    crate::connection::ConnectionVtbl {
        base: UnknownVtbl {
            query: cc_query,
            add: cc_add,
            release: cc_release,
        },
        connect: cc_connect,
        disconnect: cc_disconnect,
        notify: cc_notify,
    };

/// 建立 ARA 主工厂适配器（`ARA::IMainFactory`）。
pub fn new_main_factory_adapter() -> Option<Vst3MainFactoryAdapter> {
    let runtime = hifishifter_plugin::runtime::runtime()?;
    Vst3MainFactoryAdapter::new(hifishifter_plugin::CLASS_NAME, runtime.companion.clone()).ok()
}

#[cfg(test)]
mod ara_entry_tests;
#[cfg(test)]
mod audio_boundary_tests;
#[cfg(test)]
mod class_id_tests;
#[cfg(test)]
mod context_requirements_tests;
#[cfg(test)]
mod factory_declaration_tests;
#[cfg(test)]
mod host_handshake_tests;
#[cfg(test)]
mod lifetime_tests;
#[cfg(test)]
mod realtime_tests;
