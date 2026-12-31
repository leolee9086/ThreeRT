//! WESL/WGSL kernel assembly, variant specialization, loop-guard AST pass, and kernel buffer/pipeline caches.

use super::*;

/// The kernel's files, one module in this order (pathtrace.wgsl's head says what each holds and names the `@if` flags).
/// What more than one shader reads or writes, declared once: a file of the kernel, of the particle passes and of
/// the live passes (live/targets.rs `live_source`).
pub(super) const RECORDS: &str = include_str!("../../shaders/records.wgsl");

/// (pathtrace.wgsl first: a module's imports and directives come before its declarations.)
pub(super) const KERNEL_MAIN_SOURCE: &str = concat!(
    include_str!("../../shaders/kernel/bindings.wgsl"),
    include_str!("../../shaders/kernel/geometry_surface.wgsl"),
    include_str!("../../shaders/kernel/bsdf_lighting.wgsl"),
    include_str!("../../shaders/kernel/interior.wgsl"),
    include_str!("../../shaders/kernel/media_live_io.wgsl"),
    include_str!("../../shaders/kernel/radiance_cache.wgsl"),
    include_str!("../../shaders/kernel/reservoirs_passes.wgsl"),
    include_str!("../../shaders/pathtrace.wgsl"),
);

pub(super) const KERNEL_FILES: [&str; 6] = [
    KERNEL_MAIN_SOURCE,
    RECORDS,
    include_str!("../../shaders/sample.wgsl"),
    include_str!("../../shaders/trace_units.wgsl"),
    include_str!("../../shaders/trace_hw.wgsl"),
    include_str!("../../shaders/translucent.wgsl"),
];

/// The kernel's source: its files as one WESL module, every device's and scene's variant in it under `@if`.
pub fn kernel_template() -> String {
    KERNEL_FILES.join("\n")
}

/// What a kernel is compiled for (pathtrace.wgsl's head names the flags): the device's traversal, switches, binding
/// layout and loop guard, and the scene's features that change the kernel's declarations (`F_SOURCE`; the others
/// switch code under `override FEAT`).
#[derive(Clone, Copy, Debug, Default)]
pub struct KernelVariant {
    /// View 设备契约：材质能力逐帧读取，场景不参与编译。
    pub runtime_view: bool,
    pub hwrt: bool,
    pub native_tier: bool,
    pub subgroups: bool,
    pub switches: KernelSwitches,
    /// 仅通用宿主的按需编译使用。光纬 runtime_view 不接受场景源代码开关。
    pub features: u32,
    /// The merged layout (merged.rs).
    pub merged: bool,
    /// The seven typed tables read from the tables' buffer whole, as the merged layout reads them, with the layout as
    /// written otherwise (`GpuOptions::table_views`).
    pub whole_tables: bool,
    /// The loop guard's limit, in a kernel with the guard (`loop_guard_of`, `guard_loops`).
    pub guard: Option<u32>,
}

impl KernelVariant {
    /// A device's traversal and switches, a scene's features; the layout as written, no guard.
    pub fn new(hwrt: bool, switches: KernelSwitches, features: u32) -> KernelVariant {
        KernelVariant { hwrt, switches, features, ..Default::default() }
    }

    /// The flags of the kernel's conditional translation (pathtrace.wgsl's head).
    pub fn flags(&self) -> [(&'static str, bool); 15] {
        let (k, f) = (&self.switches, |bit: u32| self.features & bit != 0);
        [
            ("hwrt", self.hwrt),
            ("runtime_view", self.runtime_view),
            ("native_tier", self.native_tier),
            ("subgroups", self.subgroups),
            ("strict", k.strict),
            ("cutout_lite", k.cutout_lite >= 1),
            ("cutout_lite2", k.cutout_lite >= 2),
            ("last_direct", k.last_direct),
            ("last_sun", k.last_sun),
            ("light_pick", k.light_pick),
            // 光纬在同一套硬件光追管线中始终包含实体内部介质；不能按当前场景裁掉。
            ("units", !self.runtime_view && f(F_UNITS)),
            ("solid_interior", self.runtime_view || f(F_INTERIOR)),
            ("merged", self.merged),
            ("whole_tables", self.whole_tables),
            ("guard", self.guard.is_some()),
        ]
    }

    /// The numbers the variant is compiled for, WESL constants (`import constants::`): the loop guard's count's
    /// words and its limit.
    pub fn constants(&self) -> Vec<(String, u32)> {
        use crate::merged::GUARD_WORDS;
        let mut out = vec![];
        if self.merged || self.guard.is_some() {
            out.push(("GUARD_WORDS".into(), GUARD_WORDS));
        }
        if let Some(n) = self.guard {
            out.push(("LOOP_GUARD_LIMIT".into(), n));
        }
        out
    }
}

/// A kernel's WGSL: `src` (the template, the scene's functions spliced in) for a variant: WESL's conditional
/// translation for its flags, with its constants, then the loop guard if it has one (`guard_loops`).
pub fn kernel_wgsl(src: &str, v: &KernelVariant) -> String {
    try_kernel_wgsl(src, v).unwrap_or_else(|e| panic!("{e}"))
}

/// `kernel_wgsl`, saying what did not compile instead of panicking (a scene's own functions are a game's code).
pub fn try_kernel_wgsl(src: &str, v: &KernelVariant) -> Result<String, String> {
    let mut out = try_wesl_wgsl(src, &v.flags(), &v.constants())?;
    if v.guard.is_some() {
        guard_loops(&mut out);
    }
    Ok(out.to_string())
}

/// A scene's functions as packages built before the kernel was WESL (#70) carry them: the scene library's hash
/// (packages/scene/src/materials.ts `std_hash`, `std_hash3`) was `a * b ^ c * d`, which naga took and WESL, by the
/// specification's grammar (a bitwise operator's operands are unary), does not. Those packages keep the old library
/// in their bundles, so the two expressions are parenthesised here as the library now writes them, in the order naga
/// read them: the same hash, the same picture. Anything else is left as it is.
pub fn legacy_wgsl(code: String) -> String {
    const OLD: [(&str, &str); 2] = [
        (
            "std_pcg(bitcast<u32>(x) * 73856093u ^ bitcast<u32>(y) * 19349663u ^ bitcast<u32>(z) * 83492791u)",
            "std_pcg((bitcast<u32>(x) * 73856093u) ^ (bitcast<u32>(y) * 19349663u) ^ (bitcast<u32>(z) * 83492791u))",
        ),
        (
            "let v = bitcast<u32>(x) * 73856093u ^ bitcast<u32>(y) * 19349663u ^ bitcast<u32>(z) * 83492791u;",
            "let v = (bitcast<u32>(x) * 73856093u) ^ (bitcast<u32>(y) * 19349663u) ^ (bitcast<u32>(z) * 83492791u);",
        ),
    ];
    if !OLD.iter().any(|(old, _)| code.contains(old)) {
        return code;
    }
    OLD.iter().fold(code, |c, (old, new)| c.replace(old, new))
}

/// `src` through wesl-rs (WESL's reference compiler in Rust): conditional translation for `flags`, imports of the
/// `constants` package from `constants`. Every flag the source names must be given (one that is not is an error, not
/// off), and every constant it imports.
pub fn wesl_wgsl(src: &str, flags: &[(&str, bool)], constants: &[(String, u32)]) -> wesl::syntax::TranslationUnit {
    try_wesl_wgsl(src, flags, constants).unwrap_or_else(|e| panic!("{e}"))
}

/// `wesl_wgsl`, with what did not compile as an error.
pub fn try_wesl_wgsl(src: &str, flags: &[(&str, bool)], constants: &[(String, u32)]) -> Result<wesl::syntax::TranslationUnit, String> {
    use wesl::{syntax::ModulePath, CompileOptions, Feature, Features};
    let mut features = Features { default: Feature::Error, ..Default::default() };
    for &(name, on) in flags {
        features.set(name, on);
    }
    let constants = constants.iter().map(|(name, n)| format!("public const {name} = {n}u;\n")).collect();
    let resolver = KernelResolver { src, constants };
    let options = CompileOptions { imports: true, condcomp: true, strip: false, validate: false, sourcemap: false, mangler: wesl::ManglerKind::None, features, ..Default::default() };
    let path: ModulePath = "package::kernel".parse().expect("a module path");
    wesl::compile(&path, &options, &resolver).map(|r| r.syntax).map_err(|e| format!("the kernel's WESL: {e}"))
}

/// The modules a kernel's WESL sees: itself, and WESL's `constants` package (`wesl_wgsl`).
pub(super) struct KernelResolver<'a> {
    pub(super) src: &'a str,
    pub(super) constants: String,
}

impl wesl::resolver::Resolver for KernelResolver<'_> {
    fn resolve_source<'a>(&'a self, path: &wesl::syntax::ModulePath) -> Result<std::borrow::Cow<'a, str>, wesl::error::ResolveError> {
        use wesl::syntax::PathOrigin;
        match &path.origin {
            PathOrigin::Package(p) if p == "constants" => Ok(std::borrow::Cow::Borrowed(&self.constants)),
            PathOrigin::Absolute if path.components == ["kernel"] => Ok(std::borrow::Cow::Borrowed(self.src)),
            _ => Err(wesl::error::ResolveError::ModuleNotFound(path.clone(), "the kernel imports nothing but `constants`".into())),
        }
    }
}

/// The loop guard (docs/RUNTIME.md "The engine in a browser"): every `loop`, `for` and `while` of a variant, the
/// scene's functions' too, begins with `if (loop_guard()) { break; }` (pathtrace.wgsl declares `loop_guard`, under
/// `@if(guard)`). A pass over the variant's syntax tree, as a compiler instruments code: the tree knows what a loop
/// and its body are, so nothing the text says (comments, strings, a loop without braces) can mislead it.
/// A `for` loop that ends by its own count: `for (var i = N; i < M; i++)` (or `<=`), N and M integer literals, whose
/// body does not assign `i`. The guard leaves it out, as Tint's PreventInfiniteLoops leaves loops it can prove finite.
pub(super) fn counted(f: &wesl::syntax::ForStatement) -> bool {
    let (Some(init), Some(cond), Some(update)) = (&f.initializer, &f.condition, &f.update) else { return false };
    let lit = |t: &str| {
        let t = t.trim().trim_end_matches(['u', 'i']);
        !t.is_empty() && t.bytes().all(|c| c.is_ascii_digit())
    };
    let init = init.to_string();
    let Some((name, start)) = init.trim().trim_end_matches(';').strip_prefix("var ").and_then(|r| r.split_once('=')) else { return false };
    let name = name.split(':').next().unwrap_or("").trim();
    let cond = cond.to_string();
    let bound = cond.trim().trim_start_matches('(').trim_end_matches(')').strip_prefix(name).map(str::trim_start).and_then(|r| r.strip_prefix("<=").or_else(|| r.strip_prefix('<')));
    if name.is_empty() || !lit(start) || !bound.is_some_and(lit) || update.to_string().trim().trim_end_matches(';') != format!("{name}++") {
        return false;
    }
    // Not assigned in the body: `name` as an identifier followed by `=` (not `==`), `op=`, `++` or `--`.
    let b = f.body.to_string();
    let bytes = b.as_bytes();
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    !b.match_indices(name).any(|(k, _)| {
        let before = k.checked_sub(1).map(|p| bytes[p]);
        let after = b[k + name.len()..].trim_start();
        before.is_none_or(|c| !ident(c) && c != b'.') && !after.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
            && (after.starts_with("++") || after.starts_with("--") || (after.starts_with('=') && !after.starts_with("==")) || ["+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="].iter().any(|op| after.starts_with(op)))
    })
}

pub fn guard_loops(tu: &mut wesl::syntax::TranslationUnit) {
    use wesl::syntax::{CompoundStatement, GlobalDeclaration, Statement, StatementNode};
    fn body(b: &mut CompoundStatement, guard: &StatementNode) {
        for s in b.statements.iter_mut() {
            statement(s, guard);
        }
    }
    fn opened(b: &mut CompoundStatement, guard: &StatementNode) {
        body(b, guard);
        b.statements.insert(0, guard.clone());
    }
    fn statement(s: &mut StatementNode, guard: &StatementNode) {
        match s.node_mut() {
            Statement::Compound(c) => body(c, guard),
            Statement::If(i) => {
                body(&mut i.if_clause.body, guard);
                for e in i.else_if_clauses.iter_mut() {
                    body(&mut e.body, guard);
                }
                if let Some(e) = i.else_clause.as_mut() {
                    body(&mut e.body, guard);
                }
            }
            Statement::Switch(sw) => sw.clauses.iter_mut().for_each(|c| body(&mut c.body, guard)),
            Statement::Loop(l) => {
                opened(&mut l.body, guard);
                if let Some(c) = l.continuing.as_mut() {
                    body(&mut c.body, guard);
                }
            }
            Statement::For(f) if counted(f) => body(&mut f.body, guard),
            Statement::For(f) => opened(&mut f.body, guard),
            Statement::While(w) => opened(&mut w.body, guard),
            _ => {}
        }
    }
    let guard: Statement = "if (loop_guard()) { break; }".parse().expect("the guard's statement");
    let guard = StatementNode::from(guard);
    for d in tu.global_declarations.iter_mut() {
        if let GlobalDeclaration::Function(f) = d.node_mut() {
            body(&mut f.body, &guard);
        }
    }
}

/// The loop guard's limit for every kernel, if one is set (`guard_loops`: every loop of a kernel bounded, so a
/// dispatch ends whatever the data): THREERT_LOOP_GUARD=<iterations an invocation> natively, where a kernel is
/// otherwise as written; always in a browser, where a dispatch that does not end is the player's whole GPU.
pub fn loop_guard() -> Option<u32> {
    loop_guard_of(false)
}

/// The loop guard's limit for a kernel with units or without (`F_UNITS`). A kernel with units has the guard natively
/// too, at the browser's limit, unless THREERT_LOOP_GUARD=0: its second level is the traversal that has run least,
/// and what it walks is rewritten by edits while it runs. A kernel without units is as `loop_guard` says: natively,
/// with nothing set, the source as written.
pub fn loop_guard_of(units: bool) -> Option<u32> {
    let page = LOOP_GUARD.load(std::sync::atomic::Ordering::Relaxed);
    let var = std::env::var("THREERT_LOOP_GUARD").ok().and_then(|v| v.parse::<u32>().ok());
    guard_limit(page, var, units, cfg!(target_arch = "wasm32"))
}

/// `loop_guard_of`, of what was set: by a page (0: nothing), by the environment (Some(0): off), and where.
pub(super) fn guard_limit(page: u32, var: Option<u32>, units: bool, browser: bool) -> Option<u32> {
    match (page, var) {
        (n, _) if n > 0 => Some(n),
        (_, Some(0)) => None,
        (_, Some(n)) => Some(n),
        (_, None) => (units || browser).then_some(1 << 16),
    }
}

/// The loop guard's limit as a page set it (0: not set), before the GPU is opened: a browser has no environment.
static LOOP_GUARD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Sets the loop guard's limit (a page's first runs of a new kernel take a low one); 0 leaves it as it is. Before
/// `Gpu::new_async`: the limit is in the kernels' source.
pub fn set_loop_guard(limit: u32) {
    if limit > 0 {
        LOOP_GUARD.store(limit, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Whether a device's layout as written has the guard's count (group 1, `merged::GUARD_BINDING`; `KernelBufs::guard`):
/// when a kernel of it may have the guard. Under software traversal that is unless THREERT_LOOP_GUARD=0, a scene's
/// first unit bringing the guard with it; under hardware traversal, when a limit is set.
pub(super) fn guard_room(hwrt: bool) -> bool {
    loop_guard_of(!hwrt).is_some()
}

/// 只指定设备初始化时要准备的管线。场景、相机和输出尺寸均在设备就绪之后提供。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PipelineMode {
    /// ThreeRT 通用宿主，准备基础着色模块，允许场景函数特化。
    #[default]
    SceneSpecialized,
    /// 光纬的唯一光追模式。仅按设备能力一次准备完整入口，编辑只更新运行时参数。
    SceneIndependent,
    /// 纯光栅或其他宿主计算任务，跳过光追着色模块预热。
    OnDemand,
}

/// What a host decides about a device before it is opened (`Gpu::new_with`). `Gpu::new` takes it from the environment
/// (`from_env`), where every platform but Android gets `default()`: the device, its layout and its kernels as they
/// are without any of this. What a phone's GPU needed and why: docs/RUNTIME.md "Android (Adreno)".
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuOptions {
    pub pipelines: PipelineMode,
    /// The seven tables the kernel reads at every hit or light (materials, lights, emitters, texture rects, objects,
    /// instances, media) as views of their sections, each a binding of its own (merged.rs `TABLE_VIEWS`), or read from
    /// the tables' buffer whole by the offsets in the parameters, as the merged layout reads them. None: views, but on
    /// Android: Adreno 740's driver read the views wrong (docs/RUNTIME.md "Android").
    pub table_views: Option<bool>,
    /// A directory to keep compiled pipelines in between runs (pipeline_cache.rs). None: nothing is kept.
    pub pipeline_cache: Option<std::path::PathBuf>,
    pub kernel: KernelSwitches,
    /// The live renderer's approximations (`A_*`). None: `A_DEFAULT`. 0: a live view whose kernel is the
    /// offline one's estimator, slower, for holding its picture to the offline render's.
    pub approx: Option<u32>,
    /// Pipeline tier override (`THREERT_TIER=native|web|auto`). None: selected automatically from adapter capabilities.
    pub tier: Option<PipelineTier>,
    /// Subgroup intrinsics override (`THREERT_SUBGROUPS=1|0`). None: enabled automatically where `SUBGROUP` is supported.
    pub subgroups: Option<bool>,
}

impl GpuOptions {
    /// THREERT_TABLE_VIEWS=1|0, THREERT_PIPELINE_CACHE=<directory>, THREERT_APPROX=<bits of `A_*`>,
    /// THREERT_TIER=native|web|auto, and the kernel's switches (`KernelSwitches::from_env`).
    pub fn from_env() -> GpuOptions {
        Self::from_vars(&|name| std::env::var(name).ok(), cfg!(target_os = "android"))
    }

    /// `from_env`, of these variables on this platform.
    pub(super) fn from_vars(var: &dyn Fn(&str) -> Option<String>, android: bool) -> GpuOptions {
        GpuOptions {
            pipelines: PipelineMode::default(),
            table_views: var("THREERT_TABLE_VIEWS").map(|v| v == "1"),
            pipeline_cache: var("THREERT_PIPELINE_CACHE").filter(|d| !d.is_empty()).map(std::path::PathBuf::from),
            kernel: KernelSwitches::from_vars(var, android),
            approx: var("THREERT_APPROX").and_then(|v| v.trim().parse().ok()),
            tier: var("THREERT_TIER").and_then(|v| PipelineTier::parse(&v)),
            subgroups: var("THREERT_SUBGROUPS").map(|v| v.trim() != "0"),
        }
    }

    /// Whether the kernel reads its tables from views of their sections: as asked, else everywhere but Android; never
    /// in the merged layout.
    pub(super) fn table_views_on(&self, merged: bool, android: bool) -> bool {
        !merged && self.table_views.unwrap_or(!android)
    }
}

/// The kernel's switches: changes to its source for a GPU that the source as written is wrong or too slow on. Each
/// is a flag of the kernel's conditional translation (`KernelVariant::flags`; pathtrace.wgsl, trace_hw.wgsl and
/// translucent.wgsl say where, under `@if`); with none set the kernel is as written, every platform's default but
/// Android's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelSwitches {
    /// THREERT_KERNEL_STRICT=1|0 (Android: 1). The kernel gives the driver nothing undefined to act on:
    ///  - a ray query whose ray is not finite (origin, direction) or whose length is negative or NaN is not made: the
    ///    ray misses. Such a description is undefined behaviour; on Adreno 740 the odd one faulted the GPU's MMU
    ///    thousands of times a second and doubled the trace. (naga's `ray_query_initialization_tracking` would do
    ///    it with bookkeeping around every ray-query call.)
    ///  - `env_pdf` no longer forms the index before the first entry (`select` evaluates both sides: `y - 1` at
    ///    y = 0 is 0xffffffff, read and then not used).
    pub strict: bool,
    /// THREERT_CUTOUT_LITE=0|1|2 (Android: 1). Hardware traversal: 1 = shadow rays and the other any-hit rays take
    /// alpha cutouts as opaque; 2 = camera rays also step through at most 4 cutouts (16 as written). Alpha-tested
    /// traversal is what costs most on Adreno 740 (a map with cutout foliage: the trace 235 ms, 41 ms without).
    pub cutout_lite: u32,
    /// THREERT_LAST_DIRECT=1|0 (Android: 1). The path's last vertex (past the camera hit, at the bounce limit) still
    /// takes its direct light. A device that affords one bounce and no radiance cache otherwise lights that bounce
    /// by sky and emitters alone: sunlit ground lit nothing, interiors were black.
    pub last_direct: bool,
    /// THREERT_LAST_DIRECT=sun (off everywhere unless set; the ThreeRT clients set it for a budget of one bounce on
    /// Linux). The path's last vertex takes the directional lights' direct light alone (one shadow ray a light): what
    /// one bounce indoors lacks most (sunlit floor lighting the ceiling: Daylight Home's ceiling was black on a Steam
    /// Deck), at a fraction of `last_direct`'s cost where a scene has many local lights (OpenStrikeRT's Foundry on the
    /// Deck: +1 ms a frame, `last_direct` +8). `last_direct` includes it.
    pub last_sun: bool,
    /// THREERT_LIGHT_PICK=1|0 (off everywhere unless set). Past the camera hit, `direct_light` takes the directional
    /// lights and one of the other kinds a scene has (local lights, emitters, the sky), weighted by their number,
    /// instead of all of them: two shadow rays a vertex instead of four. Unbiased; the indirect light is noisier.
    pub light_pick: bool,
}

impl KernelSwitches {
    pub fn from_env() -> KernelSwitches {
        Self::from_vars(&|name| std::env::var(name).ok(), cfg!(target_os = "android"))
    }

    fn from_vars(var: &dyn Fn(&str) -> Option<String>, android: bool) -> KernelSwitches {
        let num = |name: &str, default: u32| var(name).and_then(|v| v.parse::<u32>().ok()).unwrap_or(default);
        let on = android as u32;
        let sun = var("THREERT_LAST_DIRECT").is_some_and(|v| v.trim() == "sun");
        KernelSwitches { strict: num("THREERT_KERNEL_STRICT", on) != 0, cutout_lite: num("THREERT_CUTOUT_LITE", on), last_direct: !sun && num("THREERT_LAST_DIRECT", on) != 0, last_sun: sun, light_pick: num("THREERT_LIGHT_PICK", 0) != 0 }
    }
}

pub(super) type ModuleCache = std::sync::Arc<std::sync::Mutex<std::collections::HashMap<(u64, u32), wgpu::ShaderModule>>>;
pub(super) type PipelineMap<K, V = std::sync::Arc<std::sync::OnceLock<wgpu::ComputePipeline>>> = std::sync::Arc<std::sync::Mutex<std::collections::HashMap<K, V>>>;

// 仅在目录锁内取得槽。相同键共享一次驱动编译，不同键和已就绪的帧互不阻塞。
fn shared_pipeline<K: Eq + std::hash::Hash>(map: &PipelineMap<K>, key: K, make: impl FnOnce() -> wgpu::ComputePipeline) -> (wgpu::ComputePipeline, bool) {
    let slot = map.lock().unwrap().entry(key).or_default().clone();
    let mut made = false;
    let pipeline = slot.get_or_init(|| { made = true; make() });
    (pipeline.clone(), made)
}

/// 内置 WESL 先生成设备对应的 WGSL，驱动管线缓存只覆盖后续阶段。
/// 按模块分别记录前端耗时，避免把它误计到创建计算管线或场景加载。
pub(super) fn builtin_module(device: &wgpu::Device, source: &str, variant: &KernelVariant, label: &'static str) -> wgpu::ShaderModule {
    let timing = std::env::var_os("THREERT_GPU_TIMING").map(|_| Instant::now());
    let wgsl = kernel_wgsl(source, variant);
    let assembled = timing.map(|start| start.elapsed());
    // 内置内核只索引渲染器生成的 BVH 和场景表，沿用设备核的索引检查设置。
    let module = unsafe { device.create_shader_module_trusted(wgpu::ShaderModuleDescriptor {
        label: Some(label), source: wgpu::ShaderSource::Wgsl(wgsl.into()) }, kernel_checks()) };
    if let (Some(start), Some(assembly)) = (timing, assembled) {
        eprintln!("kernel_module={label} wesl_us={} shader_us={}", assembly.as_micros(), (start.elapsed() - assembly).as_micros());
    }
    module
}

/// 每台设备一份通用内核。场景无关管线集拥有完整的独立入口集，只有真正使用
/// 通用管线时才需要此模块。保存创建设备时的布局与循环保护设置。
pub(super) struct BaseKernel {
    variant: KernelVariant,
    compiled: std::sync::OnceLock<wgpu::ShaderModule>,
}

impl BaseKernel {
    pub(super) fn new(variant: KernelVariant) -> Self {
        Self { variant, compiled: Default::default() }
    }

    pub(super) fn get(&self, device: &wgpu::Device, source: &str) -> &wgpu::ShaderModule {
        self.compiled.get_or_init(|| builtin_module(device, source, &self.variant, "pathtrace"))
    }

    #[cfg(test)]
    pub(super) fn initialized(&self) -> bool { self.compiled.get().is_some() }
}

/// What a kernel variant's module and pipelines are made from and kept in: a device's, cloned to the thread that
/// makes a variant the frame does not wait for (`Gpu::warm_kernel`). A variant is looked up, made without a lock
/// held (a compile takes long, and the frame looks its own up meanwhile), then kept; made twice at once, the first
/// kept stays.
#[derive(Clone)]
pub(super) struct KernelMaker {
    pub(super) device: wgpu::Device,
    pub(super) source: std::sync::Arc<String>,
    /// Shared with the device and its background warm-up jobs.
    pub(super) base_kernel: std::sync::Arc<BaseKernel>,
    /// The device's part of a variant (its features 0, its guard a kernel's own).
    pub(super) variant: KernelVariant,
    pub(super) layout: wgpu::PipelineLayout,
    pub(super) tl_layout: Option<wgpu::PipelineLayout>,
    pub(super) modules: ModuleCache,
    pub(super) pipelines: PipelineMap<(u32, u64, bool, u32)>,
    pub(super) passes: PipelineMap<(u32, u64, &'static str, u32)>,
    pub(super) tl: PipelineMap<(u32, u64, bool, u32), TranslucentPipelines>,
}

impl KernelMaker {
    /// The kernel module for a scene: the shared one, or with its material functions spliced in.
    pub(super) fn module(&self, k: &Kernel) -> wgpu::ShaderModule {
        let patches = k.features & F_SOURCE;
        if patches == 0 && k.functions.is_empty() && k.volume_functions.is_empty() && k.geometry_functions.is_empty() {
            return self.base_kernel.get(&self.device, &self.source).clone();
        }
        if let Some(m) = self.modules.lock().unwrap().get(&(k.hash, patches)) {
            return m.clone();
        }
        let splice = |src: &str, marker: &str, code: &str| -> String {
            if code.is_empty() {
                return src.to_string();
            }
            let (head, rest) = src.split_once(&format!("// @{marker}-begin")).unwrap();
            let (_, tail) = rest.split_once(&format!("// @{marker}-end")).unwrap();
            format!("{head}{code}{tail}")
        };
        let src = splice(&splice(&splice(&self.source, "material-functions", &k.functions), "volume-functions", &k.volume_functions), "geometry-functions", &k.geometry_functions);
        // The variant: this device's traversal, switches, layout and loop guard, this scene's features.
        let v = KernelVariant { features: patches, guard: loop_guard_of(patches & F_UNITS != 0), ..self.variant };
        // A scene's functions that do not compile (a game's own WGSL) cost the game its functions, not the
        // app its renderer: the kernel is made without them, and the game's log says why. (A panic here took
        // the engine down, and ThreeRT for Android then took the device for one without a renderer.)
        let wgsl = try_kernel_wgsl(&src, &v).unwrap_or_else(|e| {
            let msg = format!("this scene's material, volume or geometry functions do not compile, so it is drawn without them: {e}");
            #[cfg(not(target_arch = "wasm32"))]
            crate::script::engine_log("error", &msg);
            #[cfg(target_arch = "wasm32")]
            eprintln!("{msg}");
            kernel_wgsl(&self.source, &v)
        });
        let m = unsafe { self.device.create_shader_module_trusted(wgpu::ShaderModuleDescriptor { label: Some("pathtrace+functions"), source: wgpu::ShaderSource::Wgsl(wgsl.into()) }, kernel_checks()) };
        self.modules.lock().unwrap().entry((k.hash, patches)).or_insert(m).clone()
    }

    pub(super) fn make(&self, k: &Kernel, live: bool, entry: &str, label: &str, layout: Option<&wgpu::PipelineLayout>, cache: Option<&wgpu::PipelineCache>) -> wgpu::ComputePipeline {
        let (module, constants) = (self.module(k), k.constants(live));
        let timer = std::env::var_os("THREERT_GPU_TIMING").map(|_| std::time::Instant::now());
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout,
            module: &module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
            cache,
        });
        if let Some(start) = timer {
            eprintln!("gpu_timing pipeline={label} features={:#010x} create_us={}", k.features, start.elapsed().as_micros());
        }
        pipeline
    }

    /// The kernel's `main` for `k` (`live`: the viewport's), and whether it was made now.
    pub(super) fn pipeline(&self, k: &Kernel, live: bool, cache: Option<&wgpu::PipelineCache>) -> (wgpu::ComputePipeline, bool) {
        let key = (k.features, k.hash, live, k.approx_of(live));
        shared_pipeline(&self.pipelines, key, || self.make(k, live, "main", if live { "pathtrace-live" } else { "pathtrace" }, Some(&self.layout), cache))
    }

    /// A live pass of `k` beside `main`, and whether it was made now.
    pub(super) fn pass(&self, k: &Kernel, entry: &'static str, cache: Option<&wgpu::PipelineCache>) -> (wgpu::ComputePipeline, bool) {
        let key = (k.features, k.hash, entry, k.approx);
        shared_pipeline(&self.passes, key, || self.make(k, true, entry, entry, Some(&self.layout), cache))
    }

    /// The translucency pass's pipelines for `k`, and whether they were made now.
    pub(super) fn translucent(&self, k: &Kernel, live: bool, cache: Option<&wgpu::PipelineCache>) -> (TranslucentPipelines, bool) {
        let key = (k.features, k.hash, live, k.approx_of(live));
        if let Some(p) = self.tl.lock().unwrap().get(&key) {
            return (p.clone(), false);
        }
        let make = |entry: &str| self.make(k, live, entry, entry, self.tl_layout.as_ref(), cache);
        let made = TranslucentPipelines { draw: make("translucent"), train: make("volume_train"), up: make("translucent_up") };
        (self.tl.lock().unwrap().entry(key).or_insert(made).clone(), true)
    }
}

/// The kernel's runtime checks: loop bounding alone, wgpu's default for it (every loop has a count its compiler can
/// see the end of). The kernel's loops end on sound data, which does not promise a compiler that they end; without
/// the bound, kernels Metal's compiler made lost the state of whole SIMD groups on a scene with cutouts, one build and
/// not the next. No bounds checks: all indices come from our own BVH / scene builder. THREERT_CHECKED, to diagnose a
/// driver: 0 = none, 1 = every check, else a mask (2 bounds, 4 loop bounding, 8 ray-query initialization tracking).
pub(super) fn kernel_checks() -> wgpu::ShaderRuntimeChecks {
    kernel_checks_of(std::env::var("THREERT_CHECKED").ok().and_then(|v| v.parse().ok()))
}

pub(super) fn kernel_checks_of(asked: Option<u32>) -> wgpu::ShaderRuntimeChecks {
    let v = asked.unwrap_or(4);
    if v == 1 {
        return wgpu::ShaderRuntimeChecks::checked();
    }
    let mut c = wgpu::ShaderRuntimeChecks::unchecked();
    c.bounds_checks = v & 2 != 0;
    c.force_loop_bounding = v & 4 != 0;
    c.ray_query_initialization_tracking = v & 8 != 0;
    c
}

pub const CACHE_SIZE: u64 = 1 << 18;
/// The kernel's `finish` pass (pathtrace.wgsl): a record's bytes (DEFERRED_VECS vec4s) after the 16 of their count,
/// and the invocations of a dispatch row (DEFERRED_ROW).
pub const DEFERRED_BYTES: u64 = 96;
pub const DEFERRED_ROW: u32 = 16384;
/// The bytes of a traced pixel's samples (records.wgsl `Pixel`), in a view's buffer of them (`Gpu::accum_buffer`).
pub const SAMPLE_BYTES: u64 = 80;

/// A buffer, or a range of one: in the merged layout (merged.rs) several of the engine's buffers are ranges of the one
/// buffer a binding holds.
#[derive(Clone)]
pub struct Buf {
    pub buffer: wgpu::Buffer,
    pub offset: u64,
    pub size: u64,
}

impl Buf {
    pub fn whole(buffer: wgpu::Buffer) -> Buf {
        let size = buffer.size();
        Buf { buffer, offset: 0, size }
    }

    /// As a binding (a whole buffer: `as_entire_binding`).
    pub fn binding(&self) -> wgpu::BindingResource<'_> {
        if self.offset == 0 && self.size == self.buffer.size() {
            self.buffer.as_entire_binding()
        } else {
            wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.buffer, offset: self.offset, size: std::num::NonZeroU64::new(self.size) })
        }
    }

    pub fn clear(&self, e: &mut wgpu::CommandEncoder) {
        e.clear_buffer(&self.buffer, self.offset, Some(self.size));
    }
}

/// The radiance cache's storage (pathtrace.wgsl): voxel keys, this frame's training sums, resolved values.
#[derive(Clone)]
pub struct CacheBuffers {
    pub keys: Buf,
    pub acc: Buf,
    pub val: Buf,
}

impl CacheBuffers {
    pub fn new(d: &wgpu::Device, entries: u64) -> CacheBuffers {
        let b = |label, size| Buf::whole(d.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }));
        CacheBuffers { keys: b("cache keys", entries * 4), acc: b("cache sums", entries * 32), val: b("cache values", entries * 32) }
    }

    /// Empties the cache (a different world).
    pub fn clear(&self, e: &mut wgpu::CommandEncoder) {
        for b in [&self.keys, &self.acc, &self.val] {
            b.clear(e);
        }
    }
}

/// The kernel's group-1 buffers: the radiance cache, what the live passes read of a trace (live/targets.rs
/// `Targets`: the specular-lobe rays, the motion vectors, the directional lights' direct light) and the light tiles'
/// lists. In the merged layout they are the sections of one buffer (`heap::Live`).
/// A camera hit's surface as the paths leave it for the passes that light it (pathtrace.wgsl `surf_store`, `SURF_VECS`
/// vec4s): its place, its normals, its material's numbers, what reaches the camera of its light.
pub const SURFACE_BYTES: u64 = 64;

pub struct KernelBufs {
    pub cache: CacheBuffers,
    pub refl: Buf,
    pub motion: Buf,
    pub direct: Buf,
    pub lists: Buf,
    /// A live frame's camera hits, 32 bytes a traced pixel (pathtrace.wgsl `first_store`), and in a scene with a
    /// mirror 96 more for a mirror chain (`Chain`): its first pass writes them, its paths start from them. After
    /// them the surface each path found there, `SURFACE_BYTES` a traced pixel (`surf_store`): the paths write it,
    /// the pass that lights it reads it (`direct`). Of the view's size at 32 bytes until a frame makes it for what
    /// it traces (`with_first`).
    pub first: Buf,
    /// The pixels a sample's trace leaves for `finish` (their count, then `DEFERRED_BYTES` each): the layout as
    /// written only. Of one record until a live view makes it for its traced size (`deferred_buffer`).
    pub deferred: Option<Buf>,
    /// The loop guard's count (`guard_loops`: its first word, the invocations a loop of which was stopped): with
    /// the guard, and always in the merged layout.
    pub guard: Option<Buf>,
    /// Native tier's dedicated group-1 reservoir buffer (`merged::RESERVOIRS_BINDING`; pathtrace.wgsl `reservoirs`),
    /// grown on demand (`with_reservoirs`) and unbound on `PipelineTier::WebCompat`.
    pub reservoirs: Option<Buf>,
    /// The merged layout: the one buffer.
    pub merged: Option<Heap<Live>>,
}

impl KernelBufs {
    /// Each in a buffer of its own: a view's five of these bytes (`VIEW_BUFFERS`), made (and `deferred` of one
    /// record: its view makes it for what it traces), with this radiance cache, loop guard's count, and native
    /// reservoir buffer.
    fn separate(d: &wgpu::Device, cache: CacheBuffers, guard: Option<Buf>, reservoirs: Option<Buf>, view: [u64; 5]) -> KernelBufs {
        let sb = |k: usize| Buf::whole(d.create_buffer(&wgpu::BufferDescriptor { label: Some(VIEW_BUFFERS[k]), size: view[k], usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | if k == 3 { wgpu::BufferUsages::COPY_DST } else { wgpu::BufferUsages::empty() }, mapped_at_creation: false }));
        KernelBufs { cache, refl: sb(0), motion: sb(1), direct: sb(2), lists: sb(3), first: sb(4), deferred: Some(deferred_buffer(d, 1)), guard, reservoirs, merged: None }
    }

    /// These for a view of another size: the five that follow the size made again, the radiance cache and the loop
    /// guard's count kept (and a fresh 1-vec4 native reservoir buffer until a pass grows it). The merged layout's are
    /// one buffer: all of it made again, the cache (as long) empty.
    pub fn resized(&self, d: &wgpu::Device, view: [u64; 5]) -> KernelBufs {
        match self.merged {
            Some(_) => KernelBufs::new(d, true, true, false, self.cache.val.size / 32, view),
            None => KernelBufs::separate(d, self.cache.clone(), self.guard.clone(), self.reservoirs.as_ref().map(|_| reservoirs_buffer(d, 1)), view),
        }
    }

    /// These with the camera hits' buffer of `bytes`. As written that buffer alone is another; the merged layout's
    /// are one buffer, all of it made again (the cache, as long, empty).
    pub fn with_first(&self, d: &wgpu::Device, bytes: u64) -> KernelBufs {
        let view = [self.refl.size, self.motion.size, self.direct.size, self.lists.size, bytes];
        match self.merged {
            Some(_) => KernelBufs::new(d, true, true, false, self.cache.val.size / 32, view),
            None => KernelBufs {
                cache: self.cache.clone(),
                refl: self.refl.clone(),
                motion: self.motion.clone(),
                direct: self.direct.clone(),
                lists: self.lists.clone(),
                first: Buf::whole(d.create_buffer(&wgpu::BufferDescriptor { label: Some(VIEW_BUFFERS[4]), size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false })),
                deferred: self.deferred.clone(),
                guard: self.guard.clone(),
                reservoirs: self.reservoirs.clone(),
                merged: None,
            },
        }
    }

    /// These with the direct light's buffer of `bytes` (room after the traced pixels' for the output grid's guides:
    /// pathtrace.wgsl `guide_at`). As `with_first`.
    pub fn with_direct(&self, d: &wgpu::Device, bytes: u64) -> KernelBufs {
        let view = [self.refl.size, self.motion.size, bytes, self.lists.size, self.first.size];
        match self.merged {
            Some(_) => KernelBufs::new(d, true, true, false, self.cache.val.size / 32, view),
            None => KernelBufs {
                cache: self.cache.clone(),
                refl: self.refl.clone(),
                motion: self.motion.clone(),
                direct: Buf::whole(d.create_buffer(&wgpu::BufferDescriptor { label: Some(VIEW_BUFFERS[2]), size: bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false })),
                lists: self.lists.clone(),
                first: self.first.clone(),
                deferred: self.deferred.clone(),
                guard: self.guard.clone(),
                reservoirs: self.reservoirs.clone(),
                merged: None,
            },
        }
    }

    /// These with the native tier's reservoir buffer of `vecs` vec4s (no-op when `reservoirs` is unbound).
    pub fn with_reservoirs(&self, d: &wgpu::Device, vecs: u64) -> KernelBufs {
        if self.merged.is_some() || self.reservoirs.is_none() {
            return KernelBufs::new(d, self.merged.is_some(), self.guard.is_some(), false, self.cache.val.size / 32, [self.refl.size, self.motion.size, self.direct.size, self.lists.size, self.first.size]);
        }
        KernelBufs {
            cache: self.cache.clone(),
            refl: self.refl.clone(),
            motion: self.motion.clone(),
            direct: self.direct.clone(),
            lists: self.lists.clone(),
            first: self.first.clone(),
            deferred: self.deferred.clone(),
            guard: self.guard.clone(),
            reservoirs: Some(reservoirs_buffer(d, vecs)),
            merged: None,
        }
    }

    /// For a cache of `entries` and a view's five of these bytes (`VIEW_BUFFERS`).
    /// `guard`: the layout as written has the guard's count (`Gpu::guard_room`).
    /// `native_tier`: binds `reservoirs` (`merged::RESERVOIRS_BINDING`).
    pub fn new(d: &wgpu::Device, merged: bool, guard: bool, native_tier: bool, entries: u64, view: [u64; 5]) -> KernelBufs {
        if !merged {
            let guard = guard.then(|| Buf::whole(d.create_buffer(&wgpu::BufferDescriptor { label: Some("loop guard"), size: crate::merged::GUARD_WORDS as u64 * 4, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false })));
            let reservoirs = native_tier.then(|| reservoirs_buffer(d, 1));
            return KernelBufs::separate(d, CacheBuffers::new(d, entries), guard, reservoirs, view);
        }
        // (The cache's keys and sums are as long as the kernel's struct says, whatever `entries`: `live_sizes`. A
        // section's range is the bytes asked for: a pass that binds it sees an array of that length.)
        let bytes = live_sizes(entries, view);
        let heap = Heap::<Live>::new(d, &bytes);
        let b = |s: Live| Buf { buffer: heap.buffer.clone(), offset: heap.at(s), size: bytes[s.index()] };
        KernelBufs { cache: CacheBuffers { keys: b(Live::CacheKeys), acc: b(Live::CacheAcc), val: b(Live::CacheVal) }, refl: b(Live::Refl), motion: b(Live::Motion), direct: b(Live::Direct), lists: b(Live::Lists), first: b(Live::First), deferred: None, guard: Some(b(Live::Guard)), reservoirs: None, merged: Some(heap) }
    }

    /// Where the kernel finds the vec4 sections in the merged layout (`Params::live_first`, `live_len`): written with
    /// the parameters of whatever is traced into these buffers.
    pub fn place(&self, p: &mut Params) {
        let Some(heap) = &self.merged else { return };
        let first = |s: Live| ((heap.at(s) - heap.at(Live::CacheVal)) / 16) as u32;
        p.live_first = [[first(Live::CacheVal), first(Live::Refl), first(Live::Motion), first(Live::Direct)], [first(Live::Lists), first(Live::First), (self.first.size / 16) as u32, 0]];
        p.live_len = [&self.refl, &self.motion, &self.direct, &self.lists].map(|b| (b.size / 16) as u32);
    }
}

/// `finish`'s buffer for `records` pixels: their count (16 bytes, cleared before each sample), then the records.
pub fn deferred_buffer(d: &wgpu::Device, records: u64) -> Buf {
    let mut usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
    if cfg!(test) { usage |= wgpu::BufferUsages::COPY_SRC; }
    Buf::whole(d.create_buffer(&wgpu::BufferDescriptor { label: Some("deferred"), size: 16 + records.max(1) * DEFERRED_BYTES, usage, mapped_at_creation: false }))
}

/// Native tier's reservoir buffer (`merged::RESERVOIRS_BINDING`) for `vecs` vec4s.
pub fn reservoirs_buffer(d: &wgpu::Device, vecs: u64) -> Buf {
    Buf::whole(d.create_buffer(&wgpu::BufferDescriptor { label: Some("reservoirs"), size: vecs.max(1) * 16, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false }))
}

/// The kernel's buffers that follow a view's size, in the order their bytes are given: the specular-lobe rays, the
/// motion vectors, the direct light, the light tiles' lists, the camera hits.
pub const VIEW_BUFFERS: [&str; 5] = ["refl", "motion", "direct", "light lists", "first hits"];

/// The bytes of the merged layout's group-1 buffer's sections (`heap::Live`'s order) for a cache whose values are
/// `entries` long and a view's five of these bytes. The cache's keys and sums and the loop guard's count are
/// members of the kernel's struct, of the kernel's lengths (pathtrace.wgsl `MergedLive`).
pub(crate) fn live_sizes(entries: u64, view: [u64; 5]) -> [u64; 9] {
    [CACHE_SIZE * 4, CACHE_SIZE * 32, crate::merged::GUARD_WORDS as u64 * 4, entries * 32, view[0], view[1], view[2], view[3], view[4]]
}

/// Group-1 bind group of the kernel: the radiance cache and the reflection resolve's inputs (`KernelBufs`); in the
/// merged layout, the one buffer.
/// `translucent`: for the translucency pass's layout (`tl_live_layout`), which has what that pass reads alone: the
/// radiance cache, the light tiles' lists and the camera hits.
pub fn live_bind_group(d: &wgpu::Device, layout: &wgpu::BindGroupLayout, b: &KernelBufs, translucent: bool) -> wgpu::BindGroup {
    fn e(binding: u32, b: &Buf) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry { binding, resource: b.binding() }
    }
    match &b.merged {
        Some(heap) => d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("live"), layout, entries: &[wgpu::BindGroupEntry { binding: crate::merged::LIVE_BINDING, resource: heap.buffer.as_entire_binding() }] }),
        None => {
            let mut entries = vec![e(1, &b.cache.keys), e(2, &b.cache.acc), e(3, &b.cache.val), e(crate::merged::LISTS_BINDING, &b.lists), e(crate::merged::FIRST_BINDING, &b.first)];
            if !translucent {
                entries.extend([e(5, &b.refl), e(6, &b.motion), e(7, &b.direct)]);
                entries.extend(b.deferred.as_ref().map(|r| e(crate::merged::DEFERRED_BINDING, r)));
                entries.extend(b.reservoirs.as_ref().map(|r| e(crate::merged::RESERVOIRS_BINDING, r)));
            }
            entries.extend(b.guard.as_ref().map(|g| e(crate::merged::GUARD_BINDING, g)));
            d.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("live"), layout, entries: &entries })
        }
    }
}

/// Whether a material function's WGSL (`fn mf_<name>(...) -> MatOut { var o = base; ... return o; }`) can change its
/// result's `field`: it names `o.<field>`, or uses `o` otherwise than as `o.<another field>` (a whole assignment, a
/// pointer passed on) beyond its declaration and its return.
pub(super) fn writes_field(code: &str, field: &str) -> bool {
    if code.contains(&format!("o.{field}")) {
        return true;
    }
    let body = code.replacen("var o = base;", "", 1).replace("return o;", "");
    let b = body.as_bytes();
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    (0..b.len()).any(|k| b[k] == b'o' && (k == 0 || !ident(b[k - 1])) && b.get(k + 1).is_none_or(|&c| !ident(c) && c != b'.'))
}

/// What the path-tracing kernel is specialised on: the scene's feature mask and its material functions (WGSL).
#[derive(Clone)]
pub struct Kernel {
    pub features: u32,
    pub functions: String,
    /// The scene's volume functions and their dispatch (pathtrace.wgsl `volume_function`), spliced like `functions`.
    pub volume_functions: String,
    /// The scene's geometry functions and their dispatch (pathtrace.wgsl `geometry_function`), spliced like `functions`.
    pub geometry_functions: String,
    pub hash: u64,
    /// The approximations its live pipelines are compiled with (`A_*`; an offline pipeline has none): the device's
    /// (`Gpu::approx`) unless a view sets others.
    pub approx: u32,
}

impl Kernel {
    /// A pipeline's constants: `LIVE`, `FEAT`, `APPROX`.
    fn constants(&self, live: bool) -> [(&'static str, f64); 3] {
        [("LIVE", if live { 1.0 } else { 0.0 }), ("FEAT", self.features as f64), ("APPROX", self.approx_of(live) as f64)]
    }

    pub(super) fn approx_of(&self, live: bool) -> u32 {
        if live { self.approx } else { 0 }
    }

    /// A scene's material functions and their dispatch (pathtrace.wgsl `material_function` and its kin), as they are
    /// spliced into the kernel: `shaders` (name, code, helpers) in the order of their numbers; `translucent`: the
    /// functions of translucent particles' materials.
    fn material_functions(shaders: &[(String, String, String)], translucent: &std::collections::BTreeSet<i32>) -> String {
        let mut functions = String::new();
        if !shaders.is_empty() {
            let mut seen = std::collections::HashSet::new();
            for (_, _, helpers) in shaders {
                if !helpers.is_empty() && seen.insert(helpers.clone()) {
                    functions.push_str(helpers);
                    functions.push('\n');
                }
            }
            for (_, code, _) in shaders {
                functions.push_str(code);
                functions.push('\n');
            }
            functions.push_str("fn material_function(f: i32, i: MatIn, m: Material, base: MatOut) -> MatOut {\n    switch f {\n");
            for (k, (id, _, _)) in shaders.iter().enumerate() {
                functions.push_str(&format!("        case {k} {{ return mf_{id}(i, m, base); }}\n"));
            }
            functions.push_str("        default { return base; }\n    }\n}\n");
            // The translucency pass's (translucent.wgsl): only the functions of its particles' materials. With every
            // function in it, the Metal compiler failed on Tokyo's kernel once the city's ground had one (wetLayer).
            functions.push_str("fn translucent_material_function(f: i32, i: MatIn, m: Material, base: MatOut) -> MatOut {\n    switch f {\n");
            for &k in translucent {
                if let Some((id, _, _)) = shaders.get(k as usize) {
                    functions.push_str(&format!("        case {k} {{ return mf_{id}(i, m, base); }}\n"));
                }
            }
            functions.push_str("        default { return base; }\n    }\n}\n");
            // The sites that read one field of the result (alpha tests: `opacity`; emitter sampling: `emissive`): only
            // the functions that can change it; for the others the result's field is `base`'s. Each site inlines its
            // dispatch, and a function's code costs the kernel there even where it never runs (wetLayer's puddles:
            // ~0.8 ms on Tokyo, dry).
            for (name, field) in [("alpha_material_function", "opacity"), ("emissive_material_function", "emissive")] {
                functions.push_str(&format!("fn {name}(f: i32, i: MatIn, m: Material, base: MatOut) -> MatOut {{\n    switch f {{\n"));
                for (k, (id, code, _)) in shaders.iter().enumerate() {
                    if writes_field(code, field) {
                        functions.push_str(&format!("        case {k} {{ return mf_{id}(i, m, base); }}\n"));
                    }
                }
                functions.push_str("        default { return base; }\n    }\n}\n");
            }
        }
        functions
    }

    /// A scene's volume functions and their dispatch (pathtrace.wgsl `volume_function`), as they are spliced into the
    /// kernel: (name, code, helpers) in the order of their numbers.
    fn volume_functions_of(fns: &[(String, String, String)]) -> String {
        let mut volume_functions = String::new();
        if !fns.is_empty() {
            let mut seen = std::collections::HashSet::new();
            for (_, _, helpers) in fns {
                if !helpers.is_empty() && seen.insert(helpers.clone()) {
                    volume_functions.push_str(helpers);
                    volume_functions.push('\n');
                }
            }
            for (_, code, _) in fns {
                volume_functions.push_str(code);
                volume_functions.push('\n');
            }
            volume_functions.push_str("fn volume_function(f: u32, i: VIn, p: array<vec4<f32>, 8>) -> VOut {\n    switch f {\n");
            for (k, (id, _, _)) in fns.iter().enumerate() {
                volume_functions.push_str(&format!("        case {k}u {{ return vf_{id}(i, p); }}\n"));
            }
            volume_functions.push_str("        default { return VOut(0.0, vec3<f32>(1.0), vec3<f32>(0.0)); }\n    }\n}\n");
        }
        volume_functions
    }

    /// This kernel with other volume functions (one that came or changed while the scene runs): another module.
    pub fn with_volume_functions(&self, fns: &[(String, String, String)]) -> Kernel {
        use std::hash::{Hash, Hasher};
        let volume_functions = legacy_wgsl(Kernel::volume_functions_of(fns));
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.functions.hash(&mut h);
        volume_functions.hash(&mut h);
        self.geometry_functions.hash(&mut h);
        Kernel { volume_functions, hash: h.finish(), ..self.clone() }
    }

    /// This kernel with other material functions (a function added or changed while the scene runs): another module
    /// (`hash`), the volume and geometry functions as they are.
    pub fn with_material_functions(&self, shaders: &[(String, String, String)], translucent: &std::collections::BTreeSet<i32>) -> Kernel {
        use std::hash::{Hash, Hasher};
        let functions = legacy_wgsl(Kernel::material_functions(shaders, translucent));
        let mut h = std::collections::hash_map::DefaultHasher::new();
        functions.hash(&mut h);
        self.volume_functions.hash(&mut h);
        self.geometry_functions.hash(&mut h);
        Kernel { functions, hash: h.finish(), ..self.clone() }
    }

    pub fn new(scene: &Scene) -> Kernel { Self::with_features(scene, features(scene)) }

    pub(super) fn with_features(scene: &Scene, features: u32) -> Kernel {
        // (The translucency pass's functions: those of its particles' materials.)
        let used: std::collections::BTreeSet<i32> = scene.translucent_mats().iter().filter_map(|&m| scene.materials.get(m as usize)).map(|m| m.tex1[3] - 1).filter(|&f| f >= 0).collect();
        let functions = Kernel::material_functions(&scene.shaders, &used);
        let volume_functions = Kernel::volume_functions_of(&scene.volume_fns);
        let mut geometry_functions = String::new();
        if !scene.geometry_fns.is_empty() {
            let mut seen = std::collections::HashSet::new();
            for (_, _, helpers) in &scene.geometry_fns {
                if !helpers.is_empty() && seen.insert(helpers.clone()) {
                    geometry_functions.push_str(helpers);
                    geometry_functions.push('\n');
                }
            }
            for (_, code, _) in &scene.geometry_fns {
                geometry_functions.push_str(code);
                geometry_functions.push('\n');
            }
            geometry_functions.push_str("fn geometry_function(f: u32, i: GIn) -> GOut {\n    switch f {\n");
            for (k, (id, _, _)) in scene.geometry_fns.iter().enumerate() {
                geometry_functions.push_str(&format!("        case {k}u {{ return gf_{id}(i); }}\n"));
            }
            geometry_functions.push_str("        default { return GOut(-1.0, vec3<f32>(0.0, 1.0, 0.0), 0u, vec2<f32>(0.0)); }\n    }\n}\n");
        }
        // (Functions from a package built before the kernel was WESL, as WESL reads them: `legacy_wgsl`.)
        let (functions, volume_functions, geometry_functions) = (legacy_wgsl(functions), legacy_wgsl(volume_functions), legacy_wgsl(geometry_functions));
        Self::from_sources(features, functions, volume_functions, geometry_functions, A_DEFAULT)
    }

    pub(super) fn from_sources(features: u32, functions: String, volume_functions: String, geometry_functions: String, approx: u32) -> Self {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        functions.hash(&mut h);
        volume_functions.hash(&mut h);
        geometry_functions.hash(&mut h);
        Kernel { features, functions, volume_functions, geometry_functions, hash: h.finish(), approx }
    }
}

// The live renderer's approximations (`override APPROX` in pathtrace.wgsl, which says what each is; docs/RUNTIME.md
// "How live differs from offline").

impl Gpu {
    /// The loop guard's count as the GPU has it now (None: `kernel` has no guard): the invocations it stopped since
    /// the buffers were made. Waits for the GPU.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn guard_trips(&self, bufs: &KernelBufs, kernel: &Kernel) -> Result<Option<u32>> {
        let Some(g) = bufs.guard.as_ref().filter(|_| loop_guard_of(kernel.features & F_UNITS != 0).is_some()) else { return Ok(None) };
        let read = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("loop guard read"), size: 4, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut e = self.device.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(&g.buffer, g.offset, &read, 0, 4);
        self.queue.submit([e.finish()]);
        read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        let n = u32::from_le_bytes(read.slice(..).get_mapped_range()?[..4].try_into().expect("four bytes"));
        Ok(Some(n))
    }
}
