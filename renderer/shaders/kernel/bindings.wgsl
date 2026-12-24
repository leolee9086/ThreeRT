// ThreeRT native path tracer. One sample per pixel per dispatch, accumulated in `accum`.
// Shading model mirrors UE5 DefaultLit: Lambert diffuse + GGX / Smith-joint-approx / Schlick(F90 = saturate(50 F0.g)),
// with GGX multiple-scattering energy compensation and diffuse energy preservation.
// Material / atmosphere extensions: texture pages with ray-cone LOD, alpha cutout, world mapping,
// wetness / puddles / ripples / grime, procedural facade windows, emissive animation, RIS many-light sampling, height
// fog with volumetric single scattering. Each is compiled out when the scene does not use it (FEAT).
//
// The kernel is this file and records.wgsl, sample.wgsl, trace_units.wgsl, trace_hw.wgsl and translucent.wgsl after it (gpu.rs `KERNEL_FILES`),
// compiled for a device and a scene by WESL's conditional translation (`@if`, gpu.rs `kernel_wgsl`): a declaration
// or a statement under `@if(x)` is there only where x holds. The flags:
//   hwrt                  hardware traversal (ray queries) in the software BVH walk's place, and the translucency pass
//   strict, cutout_lite, cutout_lite2, last_direct, last_sun, light_pick
//                         a device's switches (gpu.rs `KernelSwitches`: what a GPU the kernel as written is wrong or
//                         too slow on needs)
//   units                 software traversal's second level (gpu.rs `F_UNITS`); a scene's other features are bits
//                         of `FEAT`, a pipeline-overridable constant
//   merged                the merged binding layout (merged.rs: at most eight storage buffers a stage, a browser's)
//   native_tier           hardware traversal with native per-stage storage headroom (gpu.rs `PipelineTier::Native`)
//   subgroups             subgroup intrinsics enabled on this device (`wgpu::Features::SUBGROUP`)
//   whole_tables          the seven typed tables read from the tables' buffer whole, as `merged` reads them, and
//                         no views of their sections (gpu.rs `GpuOptions::table_views`: Android's drivers)
//   guard                 the loop guard (gpu.rs `loop_guard_of`, `guard_loops`)
// The numbers a variant is compiled for are WESL constants (`import constants::`, gpu.rs `KernelVariant::constants`): the
// loop guard's words and its limit.
@if(merged || guard) import constants::GUARD_WORDS;
@if(guard) import constants::LOOP_GUARD_LIMIT;
@if(hwrt) enable wgpu_ray_query;

const PI: f32 = 3.14159265358979;
const INF: f32 = 3.0e38;
const TRI_NO_SHADOW: u32 = 1u;
const TRACE_CLOSEST: u32 = 0u;
const TRACE_SHADOW: u32 = 1u;
const TRACE_ANY: u32 = 2u;
// Any hit on any surface, an alpha-cutout's triangles by their maps, with no read of their texture (live emitter
// shadow rays: `emitter_tr`; one without a map is opaque).
const TRACE_ANY_OPAQUE: u32 = 3u;
const TRI_MASKED: u32 = 2u;
// Highest texture-page mip (texpack::MIPS - 1) and the ray-cone LOD bias (negative = sharper; accumulation antialiases).
const TEX_MAX_LEVEL: f32 = 4.0;
const LOD_BIAS: f32 = 0.5;

// 只在相机投影时使用逻辑画幅，储备池、邻域和工作缓冲仍由块内像素索引。
fn film_ndc(local: vec2<f32>, jitter: vec2<f32>, size: vec2<u32>) -> vec2<f32> {
    let pixel = local + vec2<f32>(P.film_window.xy);
    let extent = vec2<f32>(select(size, P.film_window.zw, P.film_window.w > 0u));
    return ((pixel + jitter) / extent * 2.0 - 1.0) * vec2<f32>(1.0, -1.0);
}
// 直接返回工作区内像素位置。局部归一化再乘回来会在像素和灯光格的边缘跨一格。
fn film_history_pixel(ndc: vec2<f32>) -> vec2<f32> {
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let full = select(P.ltile2.xy, P.film_window.zw, P.film_window.w > 0u);
    return uv * vec2<f32>(full) - vec2<f32>(P.film_window.xy);
}

// Pixel footprint for texture LOD: the output resolution when tracing below it (upsampled like UE TSR's mip bias).
fn lod_height() -> f32 {
    if (P.film_window.w > 0u) { return f32(P.film_window.w); }
    return f32(select(P.size.y, P.counts2.z, P.counts2.z > 0u));
}
// Local lights: up to RIS_EXACT are evaluated exhaustively, more are resampled from RIS_M candidates (one shadow ray).
const RIS_EXACT: u32 = 8u;
const RIS_M: u32 = 8u;
const LIGHT_GROUP: u32 = 16u; // lib.rs LIGHT_GROUP
// Emitter candidates per camera-ray hit (sample_emitter_ris).
const EMIT_RIS_M: u32 = 6u;
// Volumetric fog runs on 1 / (VOL_RATE_MASK + 1) of the pixel tiles per sample (0 = every pixel).
const VOL_RATE_MASK: u32 = 1u;
const MAT_DOUBLE_SIDED: i32 = 1;
const MAT_EMITTER_CARD: i32 = 2;
const MAT_UNLIT: i32 = 4;
const MAT_THIN_WALLED: i32 = 8;
const MAT_INTERIOR: i32 = 64;
const F_INTERIOR: u32 = 0x80000000u;
const MAT_NO_TONEMAP: i32 = 16;
// Live (real-time) mode: write this frame's 1-spp sample + first-hit distance instead of accumulating.
override LIVE: bool = false;
// The live renderer's approximations (gpu::A_*; docs/RUNTIME.md "How live differs from offline"): what a live path
// leaves out or takes a cheaper way to stay in its frame, each a bit, each with the bias and the cost it was measured
// at. Offline has none; live defaults to A_DEFAULT unless explicitly overridden (THREERT_APPROX).
override APPROX: u32 = 0u;
const A_GLASS_SHADOWS: u32 = 1u;   // shadow rays to the analytic lights and the sky pass glass in full, untinted (`shadow_tr`)
const A_MEDIA_SHADOWS: u32 = 2u;   // of the media only the homogeneous ones dim shadow rays (`media_shadows`)
const A_CUTOUT_PATHS: u32 = 4u;    // cutouts are opaque to rays past a camera hit's own, off mirror paths (`cutouts_opaque`)
const A_CUTOUT_EMITTERS: u32 = 8u; // emitters' shadow rays ask a cutout's map and read no texture; one without maps is opaque to them (`emitter_tr`)
const A_FAR_EMITTERS: u32 = 16u;   // the light tree proposes no emitter beyond LT_FAR (`lt_imp`; without a tree: the emitter cull)
const A_CUTOUT_DEEP: u32 = 32u;    // of the cutouts a ray that sees (a camera ray, a mirror path's) meets, the CUTOUT_DEEP-th stands whole: the alpha is asked of those before it alone (`trace`, `trace_units`)
const A_PATH_REG: u32 = 64u;       // normal-map mip variance roughness compensation, secondary-bounce roughness floor, clear-glass primary chain + outer Fresnel split, and reservoir / joint-guide specular reuse
// 连续覆盖率不能用“深层全挡”或静态遮罩代替；阴影、BSDF 和 MIS 必须一致。
fn approx(a: u32) -> bool {
    let invalid = has(F_COVERAGE) && (a & (A_CUTOUT_PATHS | A_CUTOUT_EMITTERS | A_CUTOUT_DEEP)) != 0u;
    @if(runtime_view) { return !invalid && (P.execution.y & a) != 0u; }
    @if(!runtime_view) { return !invalid && (APPROX & a) != 0u; }
}
fn fast_bounce_on() -> bool { return LIVE && (P.procs.x & 4u) != 0u; }
fn adaptive_indirect_on() -> bool { return LIVE && (P.procs.x & 8u) != 0u; }
const CUTOUT_DEEP: u32 = 8u;
// Features the scene uses (gpu::F_*): the rest is compiled out, so plain scenes pay nothing for them.
override FEAT: u32 = 0xffffffffu;
const F_MASKED: u32 = 1u;
const F_COVERAGE: u32 = 8388608u;
const F_PART: u32 = 1024u; // a particle system's mesh among the instances: a hit's object is its particle's (`tri_data`)
const F_FOG: u32 = 64u;
const F_VOLUME: u32 = 128u;
const F_TEX: u32 = 256u;
const F_FUNC: u32 = 512u;
const F_GLASS: u32 = 2048u;
const F_COAT: u32 = 4096u;
const F_MIRROR: u32 = 8192u; // a material that can be a mirror alone (`mirror_possible`): the first pass follows it
const F_INST: u32 = 16384u;
const F_MEDIA: u32 = 32768u;
const F_PEMIT: u32 = 65536u; // opaque particles' emitters (one not shown has no area)
const F_HMEDIA: u32 = 131072u; // homogeneous media (water): live attenuation of paths and shadow rays (media_homogeneous)
const F_AERIAL: u32 = 16777216u; // the sky's aerial perspective (aerial_tr) on segments ending on a surface
const F_PROC: u32 = 262144u; // procedural geometry (ProceduralMesh): AABB candidates in every query, `surface_proc`
const F_TINT: u32 = 524288u; // instance colours: OBJECT_STRIDE 4, `obj_tint`
const F_UNLIT: u32 = 1048576u; // MeshBasicMaterial (MAT_UNLIT)
const F_BACKGROUND: u32 = 2097152u; // scene.background (`sky_mis`)
const F_VCOLOR: u32 = 4194304u; // vertex colours (`vcolor`)
const F_GRID: u32 = 33554432u; // density grids (`vgrid`)
const F_IFUNC: u32 = 268435456u; // a material function on an instanced mesh: `mat_in_at` places the triangle by its instance
const F_DEFORM: u32 = 1073741824u; // a mesh that deforms among the instances: its previous vertices by its record (the first hit's motion)
const F_IGLASS: u32 = 536870912u; // glass among an instance's other sections: a shadow ray steps through it by its row (trace_hw.wgsl), a unit's walk skips it
const F_LISTS: u32 = 134217728u; // light tiles (`lt_list_start`): a scene whose shadow-casting local lights are resampled
@if(runtime_view) fn has(f: u32) -> bool { return (P.execution.x & f) != 0u; }
@if(!runtime_view) fn has(f: u32) -> bool { return (FEAT & f) != 0u; }

struct Params {
    cam_pos: vec4<f32>,   // w = tan(fov/2)
    cam_fwd: vec4<f32>,   // w = aspect
    cam_right: vec4<f32>, // w = lens radius
    cam_up: vec4<f32>,    // w = focus distance
    size: vec4<u32>,      // width, height, sample index, seed
    counts: vec4<u32>,    // lights, emitters, max bounces, rr depth
    env: vec4<f32>,       // has env map, env width, env height, sun light index (-1 none)
    misc: vec4<f32>,      // clamp (absolute radiance), frame linear exposure scale (MAT_NO_TONEMAP), energy compensation, sample-in-frame index
    sky_color: vec4<f32>, // constant sky radiance when no env map
    counts2: vec4<u32>,   // directional lights (first in `lights`), environment NEE on, output height for texture LOD (0 = traced height), first shadowed local light
    time: vec4<f32>,      // scene time (s), wetness, rain, -
    fog: vec4<f32>,       // density at fog height (1/m), height falloff (1/m), fog height, start distance (m)
    fog_color: vec4<f32>, // ambient inscattering radiance, max opacity
    vol: vec4<f32>,       // volumetric scattering albedo (0 = off), HG anisotropy, extinction scale in range, -
    vol2: vec4<f32>,      // volumetric albedo tint rgb, range (m, 0 = unlimited)
    jitter: vec4<f32>,    // live: this frame's sub-pixel jitter x, y (every camera ray's); ray tracing off (1); -
    cache: vec4<f32>,     // live radiance cache (1 = on), history cap in samples, history cap in frames; the output is composed from its own guides (1: `seen_medium_at`)
    motion: vec4<f32>,    // live motion vectors: 1 = on; `render --signals`; software traversal's units: the top tree's root, their count (bits)
    light_lod: vec4<f32>, // live light LOD (lib.rs emitter_lod): reference position, d0 (0 = off)
    emit_power: vec4<f32>, // the emitter CDF's power and cull as the CPU built it (lib.rs `EmitterCull`); not read here
    lod_view: vec4<f32>,   // emitter cull's view cone (lib.rs EmitterCull): forward direction, cos of the half-angle
    ltree: vec4<f32>,      // light tree (ltree.rs): -, its entry count (bits: the moving emitters' first), - (the tail's share is the table's: `emitter_totals`), candidates at camera hits (0 = off)
    procs: vec4<u32>,      // procedural geometry (F_PROC): -, object count, first record in `instances`, -
    aerial: vec4<f32>,     // the sky's aerial perspective (F_AERIAL): density multiple, Rayleigh scale, Mie scale, -
    background: vec4<f32>, // three.js scene.background (radiance), 1 (F_BACKGROUND)
    ltile: vec4<u32>,      // live light tiles (`lt_list_start`): 1 with last frame's lists (0: none), tiles a row, the grid's offset when they were built (x | y << 16), candidates a vertex the camera sees takes from its list
    ltile2: vec4<u32>,     // the traced size they were built at; the output's pixels (`guide_at`), -
    lt_cam: array<vec4<f32>, 4>, // the camera they were built under: position (w = tan(fov/2)), forward (w = aspect), right/up (w = previous subpixel x/y)
    table_first: array<vec4<u32>, 3>, // each table's first vec4 in `tables` (heap.rs `Table`): light tree (0), materials, lights, light groups; emitters, tex_info, objects, instances; media, energy LUT, glass energy, emitter triangles
    word_first: array<vec4<u32>, 2>, // each stream's first word in `words` (heap.rs `Stream`): environment CDF (0), procedural data, vertex colours, the instances' rows; the triangles' indices, the cutouts' maps
    live_first: array<vec4<u32>, 2>, // the merged layout: each of group 1's vec4 sections' first vec4 in `ML.vecs` (heap.rs `Live`): cache values (0), refl, motion, direct; lists, first hits, (the first hits' vec4s), -
    live_len: vec4<u32>,   // and the vec4s of refl, motion, direct, lists
    aperture: array<vec4<f32>, 3>,
    film_window: vec4<u32>, // pixel origin and full film dimensions, zero outside tiled capture
    camera_clip: vec4<f32>, // x：前向近面；y：独立框（0 无、1 全场、2 逐对象）；段首在 word_first[1].w
    execution: vec4<u32>, // x: features, y: approximations, z: fixed sensor reconstruction, w: reserved
    interior_contact: vec4<u32>, // 启用模式、位图相对词偏移、实例数、预检建议
};

// (`TriAttr`, a triangle's attributes, and `Pixel`, a sample in `accum`: records.wgsl.)
struct Node { bmin: vec3<f32>, left_or_first: u32, bmax: vec3<f32>, count: u32 };
// See scene::GpuMaterial for the field layout.
struct Material {
    base_color: vec4<f32>, emissive: vec4<f32>, params: vec4<f32>, tex0: vec4<i32>, tex1: vec4<i32>, uv: vec4<f32>,
    uv2: vec4<f32>, layer: vec4<f32>, mp: array<vec4<f32>, 8>, mt: array<i32, 8>,
};
// See scene::GpuLight (x = volumetric scattering scale, specular scale, rect barn-door cosine, -).
struct Light { pos: vec4<f32>, dir: vec4<f32>, color: vec4<f32>, ext: vec4<f32>, x: vec4<f32> };

@group(0) @binding(0) var<uniform> P: Params;
// The scene's vertices (indexed.rs `Vertex`), each kept once, a record of three rows: (position, u), (normal, v),
// (tangent, hand; a hand of 0: it has none). A triangle is three of them, by its indices in `words` (`tri_data`).
@group(0) @binding(1) var<storage, read> vertices: array<vec4<f32>>;
const VERTEX_VEC4: u32 = 3u;
// Software traversal's trees (hardware traversal has no binding for them): their nodes, and their leaves'
// triangles (indexed.rs `Leaf`), the trees' own copy, three vec4s a triangle in the triangles' order: (v0, id),
// (e1, id), (e2, -). A candidate's test reads nothing else. The ids: its section of its mesh, and its index in the
// section.
@if(!hwrt) @group(0) @binding(2) var<storage, read> leaves: array<vec4<f32>>;
@if(!hwrt) @group(0) @binding(3) var<storage, read> nodes: array<Node>;
@if(!hwrt) fn leaf_id(ti: u32, k: u32) -> u32 { return bitcast<u32>(leaves[ti * 3u + k].w); }
@group(0) @binding(7) var textures: texture_2d_array<f32>;
@group(0) @binding(8) var samp: sampler;
@group(0) @binding(9) var env_tex: texture_2d<f32>;
// The scene's flat arrays, sections of one buffer of 32-bit words (heap.rs `Stream`), each from the word
// `P.word_first` names: the environment's CDF (floats: [0, H) the rows' marginal CDF, then H rows of W conditional
// entries; `env_cdf_at`), the procedural data (`pword`, `gdata`), the vertex colours (`vcolor_word`), the instances'
// rows (`row_word`).
@group(0) @binding(5) var<storage, read> words: array<u32>;
// (The CDF is the buffer's first section: from word 0, no offset to read.)
fn env_cdf_at(i: u32) -> f32 { return bitcast<f32>(words[i]); }
@group(0) @binding(11) var<storage, read_write> accum: array<Pixel>;
// The vertices that move as they were the previous frame (their records: the positions are read), from the first of
// them on.
@group(0) @binding(6) var<storage, read> prev_verts: array<vec4<f32>>;
// Instances (scene::GpuInstance): world matrix rows, normal matrix rows, (first triangle, object, a spare word, its rows' first).
struct Instance { m0: vec4<f32>, m1: vec4<f32>, m2: vec4<f32>, n0: vec4<f32>, n1: vec4<f32>, n2: vec4<f32>, info: vec4<u32>, p0: vec4<f32>, p1: vec4<f32>, p2: vec4<f32> };
// Bounded participating media (`VolumeMesh`, gpu.rs MediumGpu; F_MEDIA), P.time.w of them: world -> local affine rows,
// (volume function, shape: 0 box / 1 sphere / 2 none while its node is hidden, homogeneous, 1 = it changes with time: `VolumeFunction` `animated`, a
// simulated grid), (majorant 1/m, HG anisotropy, -, -), customData, parameters.
struct Medium { w0: vec4<f32>, w1: vec4<f32>, w2: vec4<f32>, a: vec4<u32>, b: vec4<f32>, c: vec4<f32>, p: array<vec4<f32>, 8> };

// The scene's tables: sections of one buffer of vec4s (heap.rs `Table`), each from the vec4 `P.table_first` names:
//  - materials (scene::GpuMaterial), lights (scene::GpuLight), and per LIGHT_GROUP local lights a sphere (centre,
//    radius) holding all their light (lib.rs `light_groups`);
//  - emitters: (its emitter's index: bits, cumulative weight (normalized), weight, area) for i < counts.y, then the
//    guide table: EMITTER_GUIDE + 1 entry indices (bits), four per vec4 (lib.rs emitter_cdf); the emitters'
//    triangles (`EmitterTri`); the light tree's nodes;
//  - tex_info, per texture: (u0, v0, du, dv) of its rect in the page, (layer, wrap, width, height). See texpack.rs;
//  - objects, per object (scene node): pivot (world position), world bounds size (UE ObjectPositionWS /
//    ObjectBounds), then what `OBJECT_STRIDE` says;
//  - instances (Instance), media (Medium);
//  - the GGX energy table (`energy_lookup`): the specular lobe's two albedo terms at 32 roughnesses x 32 sqrt(NoV), two
//    nodes per vec4;
//  - the glass energy table (`glass_energy`): four values per vec4.
// The buffer whole is `tables` in every layout (unsigned words: integers are read as they are, floats by a bit
// cast): the light groups, the light tree and the energy LUT are read from it, and what a scene has more of is
// another section of it, not another binding.
@group(0) @binding(4) var<storage, read> tables: array<vec4<u32>>;
fn table_f(i: u32) -> vec4<f32> { return bitcast<vec4<f32>>(tables[i]); }
fn table_i(i: u32) -> vec4<i32> { return bitcast<vec4<i32>>(tables[i]); }
// (The light tree is the buffer's first section: from vec4 0, no offset to read.)
fn lt_node(i: u32) -> vec4<f32> { return table_f(i); }
fn light_group_at(i: u32) -> vec4<f32> { return table_f(P.table_first[0].w + i); }
fn energy_at(i: u32) -> vec4<f32> { return table_f(P.table_first[2].y + i); }
fn glass_energy_at(i: u32) -> vec4<f32> { return table_f(P.table_first[2].z + i); }
// An emitter's triangle (lib.rs `GpuEmitterTri`): in world space, the light list's own copy, so a light sample reads
// no placement (what moves it is copied again: emitter_fill.wgsl); `tri`: its triangle in the triangles' table
// (attributes: `emitter_attrs`), `inst`: the instance that places it, `code`: the light tree's path code (0: not one
// of the tree's), EMITTER_MOVES if it moves; `part`: as a hit's (`Hit.part`): its section of its instance's mesh;
// `flags`: EMITTER_CARD. Four vec4s, a cache line.
struct EmitterTri { v0: vec3<f32>, tri: u32, e1: vec3<f32>, inst: u32, e2: vec3<f32>, code: u32, part: u32, flags: u32 };
const EMITTER_TRI_VEC4: u32 = 4u;
const EMITTER_MOVES: u32 = 0x80000000u;
const EMITTER_GONE: u32 = 2u;
fn emitter_tri_at(i: u32) -> EmitterTri {
    let b = P.table_first[2].w + i * EMITTER_TRI_VEC4;
    let r0 = tables[b];
    let r1 = tables[b + 1u];
    let r2 = tables[b + 2u];
    let r3 = tables[b + 3u];
    return EmitterTri(bitcast<vec3<f32>>(r0.xyz), r0.w, bitcast<vec3<f32>>(r1.xyz), r1.w, bitcast<vec3<f32>>(r2.xyz), r2.w, r3.x, r3.y);
}
// The seven tables read at every hit or light, through `material_at`, `light_at`, `emitter_at`, `tex_info_at`,
// `object_at`, `instance_at` and `medium_at` in every layout.
@if(merged || whole_tables) {
    // The merged layout (merged.rs: a browser's eight storage buffers), and a device whose driver reads the views below
    // wrong (gpu.rs `GpuOptions::table_views`: Android): from the buffer whole, a record made of its vec4s (their
    // counts: the tests hold them to the renderer's records). Slower than the views below where it was measured
    // (docs/RUNTIME.md "The scene's tables"): an offset from the parameters at every read, the records' assembly.
    const MATERIAL_VEC4: u32 = 18u;
    const LIGHT_VEC4: u32 = 5u;
    const INSTANCE_VEC4: u32 = 10u;
    const MEDIUM_VEC4: u32 = 14u;
    fn material_at(i: u32) -> Material {
        let b = P.table_first[0].y + i * MATERIAL_VEC4;
        let t0 = table_i(b + 16u);
        let t1 = table_i(b + 17u);
        return Material(table_f(b), table_f(b + 1u), table_f(b + 2u), table_i(b + 3u), table_i(b + 4u), table_f(b + 5u), table_f(b + 6u), table_f(b + 7u),
            array<vec4<f32>, 8>(table_f(b + 8u), table_f(b + 9u), table_f(b + 10u), table_f(b + 11u), table_f(b + 12u), table_f(b + 13u), table_f(b + 14u), table_f(b + 15u)),
            array<i32, 8>(t0.x, t0.y, t0.z, t0.w, t1.x, t1.y, t1.z, t1.w));
    }
    fn light_at(i: u32) -> Light {
        let b = P.table_first[0].z + i * LIGHT_VEC4;
        return Light(table_f(b), table_f(b + 1u), table_f(b + 2u), table_f(b + 3u), table_f(b + 4u));
    }
    fn emitter_at(i: u32) -> vec4<f32> { return table_f(P.table_first[1].x + i); }
    fn tex_info_at(i: u32) -> vec4<f32> { return table_f(P.table_first[1].y + i); }
    fn object_at(i: u32) -> vec4<f32> { return table_f(P.table_first[1].z + i); }
    fn instance_at(i: u32) -> Instance {
        let b = P.table_first[1].w + i * INSTANCE_VEC4;
        return Instance(table_f(b), table_f(b + 1u), table_f(b + 2u), table_f(b + 3u), table_f(b + 4u), table_f(b + 5u), tables[b + 6u], table_f(b + 7u), table_f(b + 8u), table_f(b + 9u));
    }
    fn medium_at(i: u32) -> Medium {
        let b = P.table_first[2].x + i * MEDIUM_VEC4;
        return Medium(table_f(b), table_f(b + 1u), table_f(b + 2u), tables[b + 3u], table_f(b + 4u), table_f(b + 5u),
            array<vec4<f32>, 8>(table_f(b + 6u), table_f(b + 7u), table_f(b + 8u), table_f(b + 9u), table_f(b + 10u), table_f(b + 11u), table_f(b + 12u), table_f(b + 13u)));
    }
} @else {
    // Where a stage has bindings to spare, each of the seven's section is bound again as an array of its own type
    // (gpu.rs `Gpu::scene_bind_group`: the same buffer, from the section's first byte): a read is one typed load.
    @group(0) @binding(12) var<storage, read> materials: array<Material>;
    @group(0) @binding(13) var<storage, read> lights: array<Light>;
    @group(0) @binding(14) var<storage, read> emitters: array<vec4<f32>>;
    fn material_at(i: u32) -> Material { return materials[i]; }
    fn light_at(i: u32) -> Light { return lights[i]; }
    fn emitter_at(i: u32) -> vec4<f32> { return emitters[i]; }
    @group(0) @binding(15) var<storage, read> tex_info: array<vec4<f32>>;
    @group(0) @binding(16) var<storage, read> objects: array<vec4<f32>>;
    @group(0) @binding(17) var<storage, read> instances: array<Instance>;
    @group(0) @binding(18) var<storage, read> media: array<Medium>;
    fn tex_info_at(i: u32) -> vec4<f32> { return tex_info[i]; }
    fn object_at(i: u32) -> vec4<f32> { return objects[i]; }
    fn instance_at(i: u32) -> Instance { return instances[i]; }
    fn medium_at(i: u32) -> Medium { return media[i]; }
}
// Density grids (gpu.rs F_GRID, `GridsGpu`): field A of every grid, stacked along z; one cell in scenes without.
@group(0) @binding(10) var grid_tex: texture_3d<f32>;
// Vertex colours (three.js `vertexColors`; gpu.rs F_VCOLOR): three sRGB 8-bit colours per triangle.
fn vcolor_word(k: u32) -> u32 { return words[P.word_first[0].z + k]; }
fn vcolor(t: u32, u: f32, v: f32) -> vec3<f32> {
    let c0 = srgb_to_linear(unpack4x8unorm(vcolor_word(t * 3u)).rgb);
    let c1 = srgb_to_linear(unpack4x8unorm(vcolor_word(t * 3u + 1u)).rgb);
    let c2 = srgb_to_linear(unpack4x8unorm(vcolor_word(t * 3u + 2u)).rgb);
    return c0 * (1.0 - u - v) + c1 * u + c2 * v;
}


fn inst_vec(r: Instance, v: vec3<f32>) -> vec3<f32> { return vec3<f32>(dot(r.m0.xyz, v), dot(r.m1.xyz, v), dot(r.m2.xyz, v)); }
// An instance that mirrors its mesh (scene.rs `INST_MIRRORED`, a bit of the record's n1.w): -1, else 1. The placed
// edges' cross product then points to the mesh's inner side, and the tangent frame changes hand.
const INST_MIRRORED: u32 = 4u;
fn inst_sign(r: Instance) -> f32 { return select(1.0, -1.0, (bitcast<u32>(r.n1.w) & INST_MIRRORED) != 0u); }
fn inst_normal(r: Instance, n: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(normalize(vec3<f32>(dot(r.n0.xyz, n.xyz), dot(r.n1.xyz, n.xyz), dot(r.n2.xyz, n.xyz))), n.w);
}
// A model-space triangle's `x` as its instance has it: the instance's object (the record's `info`), and for a
// particle system's mesh the particle's past it (`tri_data` has which; 0 for every other mesh).
fn inst_x(info: vec4<u32>, x: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(x.x, bitcast<f32>(info.y + bitcast<u32>(x.y)), x.z, x.w);
}
// An instance's rows (scene.rs `Row`): four words a section of its mesh, from the record's info.w on. The material
// with its class bits, the section's first triangle, its first emitter (NO_EMITTER: it does not emit). Which section
// a triangle of a mesh is in, its hit says (`Hit.part`); a record's n1.w says whether a row of it is a cutout's or
// glass, and whether its mesh deforms.
const INST_CUTOUT: u32 = 16u;
const INST_GLASS: u32 = 32u;
const INST_DEFORMS: u32 = 64u;
// The instance's mesh is a particle system's: two triangles and an object a particle, from the record's object on.
const INST_PARTICLES: u32 = 128u;
const INST_CAMERA_ONLY: u32 = 256u;
// 与 GPU 实例掩码对齐。只有相机首段额外看见只裁画面的网格。
const RAY_TRANSPORT: u32 = 3u;
const RAY_CAMERA: u32 = 7u;
const ROW_MATERIAL: u32 = 0xffffffu;
const ROW_CUTOUT: u32 = 0x1000000u;
const ROW_GLASS: u32 = 0x2000000u;
const NO_EMITTER: u32 = 0xffffffffu;
fn row_word(first: u32, section: u32, k: u32) -> u32 { return words[P.word_first[0].w + (first + section) * 4u + k]; }

// A cutout's map (cutout.rs): whether a point of one of its triangles is solid or a hole, for a ray that only asks
// whether something stands in its way, without the triangle's corners, its material or its texture. A stream of the
// words (`P.word_first[1].y`): a word a triangle of the section, from where its instance's row says (its last word,
// above its lowest bit, plus one), then the triangles' lattices of cells, two bits a cell.
const CUTOUT_NO_MAP: u32 = 0u;
const CUTOUT_NOTHING: u32 = 14u;
const CUTOUT_WHOLE: u32 = 15u;
// The cell of a lattice of n cells an edge that the point (u, v) lies in (cutout.rs `cell_of`, the same).
fn cutout_cell(u: f32, v: f32, n: u32) -> u32 {
    let x = clamp(u, 0.0, 1.0) * f32(n);
    let y = clamp(v, 0.0, 1.0) * f32(n);
    let j = min(u32(y), n - 1u);
    let i = min(u32(x), n - 1u - j);
    let across = (x - f32(i)) + (y - f32(j)) > 1.0 && i + j + 1u < n;
    return j * (2u * n - j) + 2u * i + u32(across);
}
// What the map says of the point (u, v) of triangle `rank` of section `part` of an instance whose rows begin at
// `rows`: 1 solid, 0 a hole, -1 the section has no map (a material whose function may change its opacity, a
// section an edit made). A cell that is a part of both counts as the larger part (its state's low bit).
fn cutout_mapped(rows: u32, part: u32, rank: u32, u: f32, v: f32) -> i32 {
    let run = row_word(rows, part, 3u) >> 1u;
    if (run == 0u) { return -1; }
    let first = P.word_first[1].y;
    let w = words[first + run - 1u + rank];
    let tag = w & 15u;
    if (tag == CUTOUT_WHOLE) { return 1; }
    if (tag == CUTOUT_NOTHING) { return 0; }
    if (tag == CUTOUT_NO_MAP) { return -1; }
    let k = cutout_cell(u, v, 1u << tag);
    return i32((words[first + (w >> 4u) + (k >> 4u)] >> ((k & 15u) * 2u)) & 1u);
}

// The material of a triangle, given its attributes and the instance that places it. Every read of a hit's material
// goes through here: where the material is kept is this function's alone. In the row of the triangle's section,
// which its instance has.
fn material_of(a: TriAttr, inst: u32) -> u32 {
    if (!has(F_INST) || inst == NO_INST) { return 0u; }
    return row_word(instance_at(inst).info.w, bitcast<u32>(a.uv.w), 0u) & ROW_MATERIAL;
}

// A triangle's three vertices (indexed.rs), counted from its mesh's first: what a hit and a candidate's test read,
// and what the acceleration structures are built from.
fn tri_indices(ti: u32) -> vec3<u32> {
    let k = P.word_first[1].x + ti * 3u;
    return vec3<u32>(words[k], words[k + 1u], words[k + 2u]);
}
// Whether an emitter is a rect light's card, which lights one side: its entry says (lib.rs `EMITTER_CARD`).
const EMITTER_CARD: u32 = 1u;
fn emitter_is_card(em: EmitterTri) -> bool { return (em.flags & EMITTER_CARD) != 0u; }
// A triangle read whole: its first corner and its edges, and its attributes as a hit has them: normals and UVs a
// corner; `uv.w`: its section (`part`); `x.y`: its object (where its attributes are placed, `inst_x`: of a particle
// system's mesh, which particle it is). `vi`: where its three vertices are in `vertices` (their tangents are read
// where a frame is asked: `hit_tangent`). `inst`, `part`: as a hit has them (`Hit`): its vertices count from its
// mesh's first.
struct TriData { a: TriAttr, v0: vec3<f32>, e1: vec3<f32>, e2: vec3<f32>, vi: vec3<u32> }
fn tri_data(ti: u32, inst: u32, part: u32) -> TriData {
    var base = 0u;
    var particle = 0u;
    if (has(F_INST) && inst != NO_INST) {
        let r = instance_at(inst);
        base = r.info.z;
        // A particle system's mesh: which particle the triangle is (two each, from the mesh's first).
        if (has(F_PART) && (bitcast<u32>(r.n1.w) & INST_PARTICLES) != 0u) { particle = (ti - r.info.x) >> 1u; }
    }
    let i = (tri_indices(ti) + vec3<u32>(base)) * VERTEX_VEC4;
    let p0 = vertices[i.x];
    let p1 = vertices[i.y];
    let p2 = vertices[i.z];
    var n0 = vertices[i.x + 1u];
    var n1 = vertices[i.y + 1u];
    var n2 = vertices[i.z + 1u];
    let e1 = p1.xyz - p0.xyz;
    let e2 = p2.xyz - p0.xyz;
    // A skinned mesh whose model has no normals has zeros: the triangle's own, as it is posed.
    if (has(F_DEFORM) && all(n0.xyz == vec3<f32>(0.0))) {
        let f = cross(e1, e2);
        let l = length(f);
        var flat = vec3<f32>(0.0);
        if (l > 0.0 && (bitcast<u32>(l) & 0x7f800000u) != 0x7f800000u) { flat = f / l; }
        n0 = vec4<f32>(flat, n0.w);
        n1 = vec4<f32>(flat, n1.w);
        n2 = vec4<f32>(flat, n2.w);
    }
    return TriData(TriAttr(vec4<f32>(n0.xyz, p0.w), vec4<f32>(n1.xyz, n0.w), vec4<f32>(n2.xyz, p1.w), vec4<f32>(n1.w, p2.w, n2.w, bitcast<f32>(part)),
                            vec4<f32>(0.0, bitcast<f32>(particle), 0.0, 0.0)), p0.xyz, e1, e2, i);
}
// The tangent frame at a point of a triangle (barycentrics u, v), in the world: (tangent, hand). Its three vertices'
// tangents there (a file's, a particle's), the hand its first vertex's; a triangle without tangents (a hand of 0)
// has its own, from its edges, its UVs and its first normal as `td` has them (its model's space). Then placed by its
// instance (`inst`; NO_INST: left as it is). Not of unit length where it is its vertices': who asks makes it so
// against the normal. Asked where a frame is read: a normal map, a function.
fn hit_tangent(td: TriData, inst: u32, u: f32, v: f32) -> vec4<f32> {
    let t0 = vertices[td.vi.x + 2u];
    var t = vec4<f32>(t0.xyz * (1.0 - u - v) + vertices[td.vi.y + 2u].xyz * u + vertices[td.vi.z + 2u].xyz * v, t0.w);
    if (t0.w == 0.0) {
        let a = td.a;
        let uv0 = vec2<f32>(a.n0.w, a.n1.w);
        let d1 = vec2<f32>(a.n2.w, a.uv.x) - uv0;
        let d2 = a.uv.yz - uv0;
        let det = d1.x * d2.y - d2.x * d1.y;
        if (abs(det) < 1e-12) {
            var any = vec3<f32>(0.0, 1.0, 0.0);
            if (abs(a.n0.x) < 0.9) { any = vec3<f32>(1.0, 0.0, 0.0); }
            t = vec4<f32>(normalize(cross(a.n0.xyz, any)), 1.0);
        } else {
            let r = 1.0 / det;
            let tu = (td.e1 * d2.y - td.e2 * d1.y) * r;
            let l = length(tu);
            var tn = vec3<f32>(0.0);
            if (l > 0.0 && (bitcast<u32>(l) & 0x7f800000u) != 0x7f800000u) { tn = tu / l; }
            let bt = (td.e2 * d1.x - td.e1 * d2.x) * r;
            var hand = -1.0;
            if (dot(cross(a.n0.xyz, tn), bt) < 0.0) { hand = 1.0; }
            t = vec4<f32>(tn, hand);
        }
    }
    if (has(F_INST) && inst != NO_INST) {
        let r = instance_at(inst);
        t = vec4<f32>(unit_or_zero(inst_vec(r, t.xyz)), t.w * inst_sign(r));
    }
    return t;
}
// A vector of unit length, or zeros where it has no direction (or is not finite).
fn unit_or_zero(v: vec3<f32>) -> vec3<f32> {
    let d = dot(v, v);
    if (d > 0.0 && (bitcast<u32>(d) & 0x7f800000u) != 0x7f800000u) { return normalize(v); }
    return vec3<f32>(0.0);
}

// A model-space triangle's shading attributes placed by instance r. (Not its tangents, which
// are placed where they are read: `hit_tangent`.)
fn inst_attr(r: Instance, a: TriAttr) -> TriAttr {
    var b = a;
    b.n0 = inst_normal(r, a.n0);
    b.n1 = inst_normal(r, a.n1);
    b.n2 = inst_normal(r, a.n2);
    b.x = inst_x(r.info, a.x);
    return b;
}

// ------------------------------------------------------------------------------------------------
// RNG

// Path vertex index of the current shading point (cheaper procedural detail / fewer candidates past the first hit).
var<private> cur_depth: u32;
// Live "ray tracing off" (P.jitter.z, LiveCore::rays): set once the camera's own ray has found its surface. From then
// on `trace` reports a miss, so nothing is shadowed, a bounce sees the sky and a mirror reflects the sky: what a
// rasterizer without shadow maps draws, on any GPU, from the same scene and the same shading. The switch is a uniform:
// no kernel is rebuilt to flip it.
var<private> rays_off: bool;
// The path so far is camera ray + mirror-like bounces (puddles, glass): surface detail is still visible.
var<private> mirror_path: bool;

// Shading points the camera sees, directly or in a mirror-like reflection (wet streets, glass): they get the exact
// light loop and resampled emitters, so reflections are as clean as what they reflect.
fn seen_directly() -> bool {
    return cur_depth == 0u || (cur_depth == 1u && mirror_path);
}
// Specular share of the last BSDF evaluation (per channel), the specular part of the direct light being summed, and
// whether the last BSDF sample took the specular lobe: the live denoiser filters diffuse and specular apart.
var<private> split_frac: vec3<f32>;
// Where the last vertex sampled emitters (its point and normal, 0 = none: fog): a BSDF ray's emitter hit weighs its MIS
// by the light tree's pmf there (emit_mis).
var<private> mis_x: vec3<f32>;
var<private> mis_n: vec3<f32>;
var<private> dl_spec: vec3<f32>;
// At camera hits, the direct light from directional lights (the sun: a tiny disk, so nearly deterministic) and its
// specular part: the live viewport keeps it in a signal of its own (no denoiser; short history while things change).
// Local lights stay in the denoised signals: their soft shadows are noisy, and on Kabukicho moving them here cost
// motion and static error (excess 1.71 / 1.86 / 2.20 -> 1.92 / 1.95 / 2.33, k = 1 SSIM 0.640 -> 0.620).
var<private> dl_det: vec3<f32>;
var<private> dl_det_spec: vec3<f32>;
var<private> dl_sun_tag: f32;
var<private> sampled_spec: bool;
// The last BSDF sample went through the surface (glass: refraction, a delta lobe).
var<private> sampled_trans: bool;

fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}


// Buckets of the emitter CDF's guide table (lib.rs EMITTER_GUIDE).
const EMITTER_GUIDE: u32 = 65536u;

fn emitter_guide(k: u32) -> u32 {
    return bitcast<u32>(emitter_at(P.counts.y + k / 4u)[k % 4u]);
}

// The table's header, after the guide (lib.rs `emitter_header`): x the total weight, y the share of it outside the
// light tree. Requires counts.y > 0.
fn emitter_totals() -> vec4<f32> { return emitter_at(P.counts.y + EMITTER_GUIDE / 4u + 1u); }

// Whether the light list has an emitter that weighs something now: counts.y is its size, the total the table's.
fn emitters_on() -> bool {
    if (P.counts.y == 0u) { return false; }
    return emitter_totals().x > 0.0;
}

// One emitter CDF entry: the first whose cumulative weight is not below u. The guide table bounds the binary search to
// u's bucket (u * EMITTER_GUIDE is exact for the 24-bit u), which holds the same entry a search over the whole CDF
// finds. Requires counts.y > 0.
fn emitter_pick_u(u: f32) -> vec4<f32> {
    let k = min(u32(u * f32(EMITTER_GUIDE)), EMITTER_GUIDE - 1u);
    var lo = emitter_guide(k);
    var hi = emitter_guide(k + 1u);
    while (lo < hi) {
        let mid = (lo + hi) / 2u;
        if (emitter_at(mid).y < u) { lo = mid + 1u; } else { hi = mid; }
    }
    return emitter_at(min(lo, P.counts.y - 1u));
}

// Light tree (ltree.rs): nodes after the CDF in `emitters`, one vec4 each: pack2x16float(centre x, y),
// pack2x16float(centre z, radius), power, child word (the left child, the right one follows it; or LT_LEAF |
// (count - 1) << 29 | its first entry). The tree's emitters come first in the CDF in leaf order, the moving ones after
// them (from entry P.ltree.y).
const LT_LEAF: u32 = 0x80000000u;
const LT_PATH_BITS: u32 = 26u;
// A_FAR_EMITTERS: tree nodes wholly farther than this (m) from the shading point are not proposed. A city's emitters
// are mostly that far from any one point: Tokyo's aerial view traces in 4.7 ms with the cut, 9.2 without.
const LT_FAR: f32 = 120.0;

fn lt_on() -> bool { return P.ltree.w > 0.5; }


// Importance of a tree node seen from x on a surface with normal n (n = 0: no hemisphere, a fog point): power x the
// best cosine any point of its sphere can have at x / max(distance², radius²).
fn lt_imp(nd: vec4<f32>, x: vec3<f32>, n: vec3<f32>) -> f32 {
    let cxy = unpack2x16float(bitcast<u32>(nd.x));
    let czr = unpack2x16float(bitcast<u32>(nd.y));
    let dv = vec3<f32>(cxy, czr.x) - x;
    let d2 = dot(dv, dv);
    let r2 = czr.y * czr.y;
    var cb = 1.0;
    if (d2 > r2 && dot(n, n) > 0.0) {
        let inv = inverseSqrt(d2);
        let cos_t = dot(n, dv) * inv;
        let sin_b = czr.y * inv;
        let cos_b = sqrt(max(1.0 - sin_b * sin_b, 0.0));
        if (cos_t < cos_b) {
            cb = max(cos_t * cos_b + sqrt(max(1.0 - cos_t * cos_t, 0.0)) * sin_b, 0.0);
        }
    }
    // A_FAR_EMITTERS: nodes wholly farther than LT_FAR from x are not proposed (their light comes by BSDF rays,
    // emit_mis weighs them 1): shadow rays across a city cost more than the light they find.
    if (approx(A_FAR_EMITTERS) && d2 > (LT_FAR + czr.y) * (LT_FAR + czr.y)) { return 0.0; }
    return nd.z * cb / max(d2, r2);
}

// A CDF entry by power within entries [lo, hi) (cumulative p0 .. p1): one guide-table lookup.
fn emitter_pick_range(lo: u32, hi: u32, r: f32) -> vec4<f32> {
    let p0 = select(0.0, emitter_at(max(lo, 1u) - 1u).y, lo > 0u);
    let p1 = emitter_at(hi - 1u).y;
    let u = min(p0 + r * (p1 - p0), p1);
    let k = min(u32(u * f32(EMITTER_GUIDE)), EMITTER_GUIDE - 1u);
    var l = emitter_guide(k);
    var h = emitter_guide(k + 1u);
    while (l < h) {
        let mid = (l + h) / 2u;
        if (emitter_at(mid).y < u) { l = mid + 1u; } else { h = mid; }
    }
    return emitter_at(clamp(l, lo, hi - 1u));
}

// An emitter entry for a point x (normal n), its selection probability `p` and its weight `w` (area x luminance x
// power, as the CDF weighs). With the tree: the moving emitters by power with probability `emitter_totals().y`, else the tree
// descended by importance to a leaf, and one of its few entries by weight. Without it: the CDF entry (p = weight /
// total).
struct EPick { e: vec4<f32>, p: f32, w: f32 };

fn emitter_draw(x: vec3<f32>, n: vec3<f32>, rd: u32) -> EPick {
    let r3 = rng3(rd);
    let tot = emitter_totals();
    if (!(tot.x > 0.0)) { return EPick(vec4<f32>(0.0), 0.0, 0.0); }
    if (!lt_on()) {
        let e = emitter_pick_u(r3.x);
        return EPick(e, e.z / tot.x, e.z);
    }
    if (r3.x < tot.y) {
        let e = emitter_pick_range(bitcast<u32>(P.ltree.y), P.counts.y, r3.y);
        return EPick(e, e.z / tot.x, e.z);
    }
    var p = 1.0 - tot.y;
    var u = r3.y;
    var w = bitcast<u32>(lt_node(0u).w);
    for (var k = 0u; k <= LT_PATH_BITS && (w & LT_LEAF) == 0u; k++) {
        let l = lt_node(w);
        let r = lt_node(w + 1u);
        let il = lt_imp(l, x, n);
        let ir = lt_imp(r, x, n);
        if (!(il + ir > 0.0)) { return EPick(vec4<f32>(0.0), 0.0, 0.0); }
        let pl = il / (il + ir);
        if (u < pl) { w = bitcast<u32>(l.w); p *= pl; u = u / pl; } else { w = bitcast<u32>(r.w); p *= 1.0 - pl; u = (u - pl) / (1.0 - pl); }
        u = clamp(u, 0.0, 0.99999994);
    }
    if ((w & LT_LEAF) == 0u) { return EPick(vec4<f32>(0.0), 0.0, 0.0); }
    let lo = w & 0x1fffffffu;
    let hi = lo + ((w >> 29u) & 3u) + 1u;
    var wsum = 0.0;
    for (var j = lo; j < hi; j++) { wsum += emitter_at(j).z; }
    var t = r3.z * wsum;
    var e = emitter_at(hi - 1u);
    for (var j = lo; j < hi; j++) {
        let c = emitter_at(j);
        if (t < c.z) { e = c; break; }
        t -= c.z;
    }
    return EPick(e, p * e.z / wsum, e.z);
}

// The probability that emitter_draw(x, n) picks emitter `ei` (`em`), from what the draw reads: one of the tree's
// (its code names its path) by the same choices down the path and its weight in its leaf; any other (its code is its
// entry in the CDF) by its entry's weight.
fn emitter_pmf(ei: u32, em: EmitterTri, x: vec3<f32>, n: vec3<f32>) -> f32 {
    let tot = emitter_totals();
    if (!(tot.x > 0.0)) { return 0.0; }
    let code = em.code & ~EMITTER_MOVES;
    if ((code >> LT_PATH_BITS) == 0u) { return emitter_at(code).z / tot.x; }
    let depth = (code >> LT_PATH_BITS) - 1u;
    var p = 1.0 - tot.y;
    var w = bitcast<u32>(lt_node(0u).w);
    for (var k = 0u; k < depth; k++) {
        let l = lt_node(w);
        let r = lt_node(w + 1u);
        let il = lt_imp(l, x, n);
        let ir = lt_imp(r, x, n);
        if (!(il + ir > 0.0)) { return 0.0; }
        let right = (code >> k) & 1u;
        p *= select(il, ir, right == 1u) / (il + ir);
        w = bitcast<u32>(select(l.w, r.w, right == 1u));
    }
    let lo = w & 0x1fffffffu;
    let hi = lo + ((w >> 29u) & 3u) + 1u;
    var wsum = 0.0;
    var we = 0.0;
    for (var j = lo; j < hi; j++) {
        let c = emitter_at(j);
        wsum += c.z;
        if (bitcast<u32>(c.x) == ei) { we = c.z; }
    }
    return p * we / wsum;
}
