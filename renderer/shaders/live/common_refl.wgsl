// Real-time viewport passes, run after the 1-spp LIVE path-trace dispatch. The frame is traced, denoised and composed
// at the render resolution (the traced grid: `isz`), and one temporal upscaler takes it to the output grid (`size`), as
// UE's TSR does after Lumen and the vendor upscalers after a denoiser:
//   refl               - the specular reflection resolved from neighbours' rays
//   dtemporal, atrous* - diffuse irradiance: accumulated over its reprojected history, edge-avoiding wavelet filter
//   stemporal, sfilt*  - specular: accumulated over its surface / reflection-hit history, filtered by roughness
//   compose            - albedo x irradiance + specular + what the camera ray saw + deterministic direct light
//   judge, reject      - what of the output-grid colour history this frame's samples contradict
//   upscale            - the composed frame, by its sub-pixel jitter, into the output grid's one colour history
//   dof*, mblur        - depth of field and motion blur on the output grid
//   lum_down, exposure - quarter-resolution luminance: auto exposure's histogram, local exposure's layers, bloom's source
//   bloom_*            - bloom: a sum of Gaussians on a 1/4 .. 1/128 pyramid, the widest summed directly on its top
//   post               - exposure, local exposure, bloom, vignette, grading and tone curve (a 3D table), grain, BGRA8 output
// (The post chain is post.rs's, pass for pass: what each step is and where it comes from is said there.)

struct Cam { pos: vec4<f32>, fwd: vec4<f32>, right: vec4<f32>, up: vec4<f32> }; // pos.w = tan(fov/2), fwd.w = aspect
struct LiveParams {
    cur: Cam,
    prev: Cam,
    size: vec4<u32>,   // width, height, frame, reset history (1)
    misc: vec4<f32>,   // exposure scale, max history, vignette, the bloom pyramid is needed (1) / not (0)
    misc2: vec4<f32>,  // denoise strength, sample clamp (display units at the current exposure), motion blur's length over this frame's motion (0 = none), samples this frame
    mode: vec4<u32>,   // view mode (0 lit, 1 base color, 2 world normal, 3 lit no denoise, 4 raw sample, 5 history), display whites a unit of a reconstruction provider's input is (reconstruction.wgsl `rc_radiance_unit`), lighting flags (bit 0: live, bit 1: emitter geometry moved this frame), raw signal
    post: vec4<f32>,   // chromatic aberration, film grain, bloom threshold (exposed luminance; < 0: everything blooms), longest motion blur (output pixels)
    ae: vec4<f32>,     // auto exposure: low / high fraction of the histogram, its log2 luminance min / max
    ae2: vec4<f32>,    // compensation (2^bias; manual: the exposure), min / max average luminance, mode (1 = auto)
    ae3: vec4<f32>,    // speed toward brighter / darker scenes (EV/s), frame time (s), snap to target
    lx: vec4<f32>,     // local exposure: highlight contrast, shadow contrast, blurred-luminance blend, detail strength
    isz: vec4<u32>,    // traced (internal) width, height (= size.xy at 100% render scale); the previous frame's (0 = none)
    bl: vec4<f32>,     // bloom (post.rs `BloomPlan`): weight of pyramid level 0..3
    bl2: vec4<f32>,    // of level 4, 5; the wide pass's reach (texels of the coarsest level; 0 = nothing to sum); weight of the output's own five-pixel kernel
    bw: array<vec4<f32>, 3>, // the wide Gaussians 0..5: a (weight, 1 / (2 sigma^2)) pair each (sigma in texels of the coarsest level)
    lb: vec4<f32>,     // local exposure's wide blur of log luminance: weight of level 0..3
    lb2: vec4<f32>,    // of level 4, 5; its wide Gaussian's weight, 1 / (2 sigma^2)
    dof: vec4<f32>,    // depth of field: CoC radius of infinity (output px; 0 = off), focus distance (m), max radius (px), -
    jit: vec4<f32>,    // this frame's sub-pixel jitter (every traced sample's: x, y in 0 .. 1 of a traced pixel); the output grid's guides' (z, w in 0 .. 1 of an output pixel: `gcompose`)
    state: vec4<u32>,  // which half of the lasting buffers is this frame's (0 / 1; `this_half`), the output grid is composed from its own guides (1; `gcompose`, `gupscale`), the scene has media the camera's rays are marched through (1), the previous frame's output was composed so too (1: `Thin`'s records of it are there)
    lt: vec4<u32>,     // the light tiles (`light_tiles`): this frame's grid offset x, y (traced pixels), fixed sensor, tiles a row
    lens: vec4<f32>,   // lens flare (post.rs `lens_flare_at`): intensity (0 = off), threshold, ghost dispersal, halo radius
    lens2: vec4<f32>,  // lens flare chroma shift, lens dirt intensity (0 = off), lens dirt UV scale, -
    lens3: vec4<f32>,  // lens dirt linear RGB tint, -
    film: vec4<u32>, // output origin xy, full output extent zw
    strip: vec4<u32>, // fa 起始行、输出起始行、结束行（不含）、保留
};
// (`Pixel`, a sample of the trace: records.wgsl, a part of this module. normal.w: `medium_tr`, `medium_share`.)

@group(0) @binding(0) var<uniform> L: LiveParams;
@group(0) @binding(1) var<storage, read> sample_px: array<Pixel>;          // color.w = distance to the surface shown (0 = sky): the camera hit's, or the whole way to what a mirror chain shows

// ---- The live passes' buffers, by what they hold and how long.
//
// The declarations below are the passes' layout: build.rs reads them (with naga) when the renderer is built, and each
// pass binds what its entry point uses, natively and in a browser alike (at most eight storage buffers a pass, a
// browser's: live/layout.rs's test); live/layout.rs says what each binding is bound to, how large a buffer of the
// passes' own is, and the passes' order and grids. A buffer more: its declaration here, a line there.
//
// What lasts from one frame to the next has a buffer of its own, in two halves: this frame's, which the passes write
// (`this_half`), and the previous frame's, which they read (`last_half`); live/frame.rs alternates them (`L.state.x`). A half
// is L.size.x * L.size.y elements, indexed by traced sample (by output pixel: `color_hist`).
//   diffuse_hist  the diffuse irradiance's history: rgb, frames (`dtemporal`; the à-trous passes read its length)
//   diffuse_mom   xy: diffuse luminance moments. w: positive where valid; fixed-grid specular variance,
//                 floored at 1e-30 (0 marks a cleared pixel). z: within the frame
//                 the diffuse history's drift factor (`dtemporal`), then the specular history's change chart
//                 (`stemporal` reads the one and writes the other into the half `dtemporal` has written: `spec_chart`)
//   diffuse_fast  the diffuse history's change chart and drift ("The response of the histories"), eight bits each:
//                 x the level of the samples' share against the history (rgb) and the drift, y the pooled residual
//                 average (rgb) and the root of its mean square (`dtemporal`)
//   spec_hist     the specular history: rgb, frames (`stemporal`)
//   gbuffer       octahedral normal, view depth (0 = sky), roughness (`stemporal`; `GB`); once the temporal passes
//                 have read the previous half, `lock_carry` puts its locks' depths into it (`judge` reads it)
//   color_hist    the output grid's colour history: rgb, temporal weight (`upscale`)
//   up_state      the upscaler's state per traced sample (`track`): x, y `Flicker`; z, w `Lock` (its life and the
//                 view depth of what it is for; where in the traced pixel that is, f16 each)
// What lives within a frame shares buffers whose uses do not overlap (the passes run in live/layout.rs `PASSES` order):
//   sample_vel    per traced sample: screen velocity (output pixels this frame), view depth, animated shading
//                 (`compose`; `judge`, `upscale`, depth of field and motion blur read it)
//   judged        `judge`'s findings per traced sample (`Judged`), in up_state's previous half: `track` has read it
//                 by then, and the next frame writes the other (`judged_slot`)
//   fa, fb        the irradiance filter's ping-pong on the traced grid; then fb the composed colour of the traced grid
//                 (`compose`; w: first-hit distance) and fa the image on the output grid (what the post chain reads);
//                 fb depth of field's output when motion blur follows
//   sb            the traced surfaces for the diffuse filter (`refl` writes, the à-trous passes read), then the
//                 upscaled image when depth of field / motion blur follow (w: the circle of confusion)
//   spec_pp       the specular filter's ping-pong (`stemporal` -> `sfilt0..2`: two f16 slots, the result in slot 1),
//                 then in slot 0 `reject`'s verdict
//   lumq          depth of field's tiles (`dof_tiles`, `dof`), then the quarter-resolution log2 luminance
//                 (`lum_down`, `lum_blur`)
//   bloom_a       the bloom pyramid: its levels one after another (`bloom_at`), each the picture's until its `bloom_up`
//                 makes it the sum from there down; then the coarsest eight times more: `bloom_wide`'s sum and
//                 `bloom_wide_rows`' row blurs
//   lock_fwd      per traced sample: the previous frame's lock that lands on it (`lock_carry` writes, `track` reads
//                 and clears it for the next frame)
@group(0) @binding(2) var<storage, read_write> diffuse_hist: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> color_hist: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> gbuffer: array<vec2<u32>>;
@group(0) @binding(5) var<storage, read_write> spec_hist: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read_write> diffuse_mom: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> diffuse_fast: array<vec2<u32>>;
@group(0) @binding(8) var<storage, read_write> up_state: array<vec4<u32>>;
@group(0) @binding(9) var<storage, read_write> sample_vel: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read_write> out_px: array<u32>;
@group(0) @binding(11) var lut: texture_3d<f32>;
@group(0) @binding(12) var lut_samp: sampler;
@group(0) @binding(13) var<storage, read_write> ae_bins: array<atomic<u32>, 128>;  // the luminance histogram: 64 counts, then 64 sums (`lum_down`)
@group(0) @binding(14) var<storage, read_write> ae_state: array<vec4<f32>, 2>;    // exposure, target, mean log2 lum, valid
@group(0) @binding(15) var<storage, read_write> lumq: array<f32>;                 // quarter res log2 luminance (unexposed)
@group(0) @binding(16) var<storage, read_write> lumb: array<f32>;                 // edge-aware blur of lumq
@group(0) @binding(17) var<storage, read_write> fa: array<vec4<f32>>;
@group(0) @binding(18) var<storage, read_write> fb: array<vec4<f32>>;
@group(0) @binding(19) var<storage, read_write> bloom_a: array<vec4<f32>>;    // rgb bloom, w log2 luminance
@group(0) @binding(21) var<storage, read_write> spec_pp: array<vec2<u32>>;
@group(0) @binding(22) var<storage, read_write> sb: array<vec4<f32>>;
// What the trace leaves (the kernel's group 1, live/targets.rs `Targets::kernel`). Reflection resolve: the specular-lobe rays,
// 2 per traced pixel ((radiance back, lobe pdf; 0 = none), (specular albedo E, octahedral direction)), and the
// resolved specular reflection per traced pixel (`refl`).
@group(0) @binding(23) var<storage, read> refl_in: array<vec4<f32>>;
@group(0) @binding(24) var<storage, read_write> refl_res: array<vec4<f32>>;
// Per traced pixel: where its surface point was the previous frame, as a world-space offset (w = 1: a moving object).
@group(0) @binding(25) var<storage, read> motion_in: array<vec4<f32>>;
// Directional lights' direct light (the sun: nearly deterministic) at camera hits per traced pixel: no denoiser
// (`compose` adds it as it is, UE lights directly).
@group(0) @binding(26) var<storage, read> direct_in: array<vec4<f32>>;
@group(0) @binding(27) var<storage, read_write> lock_fwd: array<atomic<u32>>;
// For `light_tiles` alone: the kernel's direct buffer again (w: the local light a traced pixel's camera hit's
// resampled shadow ray found; pathtrace.wgsl "Light tiles"; read only, bound as the lists are: in the merged layout
// both are ranges of one buffer, which a pass uses one way), and the tiles' lists it writes.
@group(0) @binding(28) var<storage, read_write> light_rw: array<vec4<f32>>;
@group(0) @binding(29) var<storage, read_write> light_lists: array<vec4<f32>>;
// The output grid's own composition of this frame (`gcompose`): rgb, w the distance of the surface its guide saw
// (negative: a surface that moves by itself; 0: the sky).
@group(0) @binding(30) var<storage, read_write> gout: array<vec4<f32>>;
// The output grid's thin things (`Thin`): per output pixel this frame's record and the previous frame's (two halves,
// as a lasting buffer's), then the best of the previous frame's records that land on the nine pixels around it now
// (`gcompose` clears it, `gcarry` writes, `gupscale` reads).
@group(0) @binding(31) var<storage, read_write> thin: array<atomic<u32>>;
// Procedural lens-dirt mask (post.rs `lens_dirt_mask`, 256x256 RGBA8) and its repeating linear sampler (`post`).
@group(0) @binding(32) var dirt_tex: texture_2d<f32>;
@group(0) @binding(33) var dirt_samp: sampler;

// Element i of this frame's half of a lasting buffer, and of the previous frame's.
fn this_half(i: u32) -> u32 { return L.state.x * L.size.x * L.size.y + i; }
fn last_half(i: u32) -> u32 { return (1u - L.state.x) * L.size.x * L.size.y + i; }
// Where `judge`'s findings for traced sample q are (see `judged` above).
fn judged_slot(q: u32) -> u32 { return last_half(q); }

fn spec_load(slot: u32, i: u32) -> vec4<f32> {
    let v = spec_pp[slot * L.size.x * L.size.y + i];
    return vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y));
}

fn spec_store(slot: u32, i: u32, c: vec4<f32>) {
    let v = min(c, vec4<f32>(6.0e4));
    spec_pp[slot * L.size.x * L.size.y + i] = vec2<u32>(pack2x16float(v.rg), pack2x16float(v.ba));
}

// 整帧、不同跨度的窗口必须在同一个随机域，储存地址仍是本地索引。
fn film_index(q: u32) -> u32 {
    if (all(L.film.xy == vec2<u32>(0u)) && L.film.z == L.size.x) { return q; }
    let xy = vec2<u32>(q % L.isz.x, q / L.isz.x) + L.film.xy;
    return xy.y * L.film.z + xy.x;
}

// Independent pixel phase and temporal increment. 40503 / 2^32 turns per frame
// left the integer Vogel taps almost frozen. Wrap before converting to float;
// use the full film index so tiled and full-frame histories agree.
fn reconstruction_phase(q: u32) -> u32 {
    return hash32(film_index(q)) + L.size.z * 0x9e3779b9u;
}

// 块内坐标只用于寻址。射线和反投影共享整幅相机；换块时宿主已重置历史。
fn film_plane(c: Cam, local: vec2<f32>) -> vec3<f32> {
    let ndc = ((local + vec2<f32>(L.film.xy)) / vec2<f32>(L.film.zw) * 2.0 - 1.0) * vec2<f32>(1.0, -1.0);
    return c.fwd.xyz + c.right.xyz * (ndc.x * c.pos.w * c.fwd.w) + c.up.xyz * (ndc.y * c.pos.w);
}

fn ray_dir(c: Cam, x: f32, y: f32) -> vec3<f32> {
    return normalize(film_plane(c, vec2<f32>(x, y)));
}

fn non_finite(v: vec3<f32>) -> bool {
    let b = bitcast<vec3<u32>>(v) & vec3<u32>(0x7fffffffu);
    return any(b >= vec3<u32>(0x7f800000u));
}

// Exposure and bloom read the whole frame: one bad pixel must not poison them (bloom would spread it everywhere).
fn finite_or_zero(v: vec3<f32>) -> vec3<f32> {
    return select(v, vec3<f32>(0.0), non_finite(v));
}

// YCoCg (Malvar & Sullivan 2003, "YCoCg-R: A Color Space with RGB Reversibility and Low Dynamic Range", the lossy form):
// neighbourhood statistics in a luma / chroma space.
fn ycocg(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}
fn ycocg_rgb(y: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z);
}

fn lum(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// ------------------------------------------------------------------------------------------------ temporal

// One traced sample's parts (averaged over this frame's samples): diffuse lighting, specular lighting (with the
// resolved reflection, `refl`), and what the camera ray saw directly (emission, sky). Lighting is clamped at
// `sample_clamp()` (an exposure-relative ceiling: fireflies far above white). Each part on its own: a pass binds only
// what the part it takes reads.
fn sample_diffuse(q: u32) -> vec3<f32> {
    var d = sample_px[q].color.rgb / max(L.misc2.w, 1.0);
    if (non_finite(d)) { d = vec3<f32>(0.0); }
    let cl = sample_clamp();
    if (lum(d) > cl) { d *= cl / lum(d); }
    return d;
}

fn sample_specular(q: u32) -> vec3<f32> {
    var s = sample_px[q].spec.rgb / max(L.misc2.w, 1.0) + refl_res[q].rgb;
    if (non_finite(s)) { s = vec3<f32>(0.0); }
    let cl = sample_clamp();
    if (lum(s) > cl) { s *= cl / lum(s); }
    return s;
}

fn sample_emission(q: u32) -> vec3<f32> {
    var e = sample_px[q].emit.rgb / max(L.misc2.w, 1.0);
    if (non_finite(e)) { e = vec3<f32>(0.0); }
    return e;
}

// Roughness below which a surface counts as a near mirror: its reflection hit distance is the resolved one (pass `refl`).
const NEAR_MIRROR: f32 = 0.2;

// ------------------------------------------------------------------------------------------------ reflection resolve

// The specular lobe's distribution and visibility terms, as pathtrace.wgsl has them (`d_ggx`,
// `vis_smith_joint_approx`: GGX of Walter et al. 2007; the height-correlated Smith visibility of Heitz 2014 in Hammon's
// square-root-free form, GDC 2017), for the reflection resolve's weights.
fn d_ggx(a2: f32, noh: f32) -> f32 {
    let d = (noh * a2 - noh) * noh + 1.0;
    return a2 / (3.14159265 * d * d);
}

fn vis_smith(a2: f32, nov: f32, nol: f32) -> f32 {
    return 0.5 / max(mix(2.0 * nol * nov, nol + nov, sqrt(a2)), 1e-7);
}

fn oct_dec(u: u32) -> vec3<f32> {
    return oct_dec_f(unpack2x16snorm(u));
}

fn oct_dec_f(p: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(p, 1.0 - abs(p.x) - abs(p.y));
    let t = max(-n.z, 0.0);
    n.x += select(t, -t, n.x >= 0.0);
    n.y += select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn oct_enc(n: vec3<f32>) -> vec2<f32> {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.z >= 0.0) { return p; }
    return (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
}

// The g-buffer (`gbuffer`), 8 bytes: octahedral normal (snorm16 x 2), view depth
// (0 = sky) and roughness (f16). The surface tests compare depths relatively (2-4 %), far coarser than f16. One fetch
// per tap for the specular filter and the history tests (it was 16 bytes, and roughness a second 16-byte fetch from the
// albedo / emission history): those passes are bandwidth-bound. `moves`: the surface is a moving object's and crossed
// a traced sample this frame (`stemporal`), kept in the roughness's sign (-1 - roughness), so the next frame knows what
// was in front of what it uncovers was moving (`judge`) and that a lock on it moved with it (`lock_carry`).
struct GB { n: vec3<f32>, depth: f32, rough: f32, moves: bool };

// The second word: view depth, roughness and `moves`.
fn gb_dr(depth: f32, rough: f32, moves: bool) -> u32 {
    return pack2x16float(vec2<f32>(min(depth, 6.0e4), select(rough, -1.0 - rough, moves)));
}

fn gb_pack(n: vec3<f32>, depth: f32, rough: f32, moves: bool) -> vec2<u32> {
    return vec2<u32>(pack2x16snorm(oct_enc(n)), gb_dr(depth, rough, moves));
}

fn gb_unpack(g: vec2<u32>) -> GB {
    let dr = unpack2x16float(g.y);
    let moves = dr.y < -0.5;
    return GB(oct_dec(g.x), dr.x, select(dr.y, -1.0 - dr.y, moves), moves);
}

const RESOLVE_N: u32 = 8u;

// Each traced pixel's specular reflection from its own and its neighbours' specular-lobe rays (Stachowiak 2015,
// Lumen's spatial reconstruction): a ray from neighbour j, re-aimed from this surface point at j's hit, counts with
// this pixel's BRDF over j's pdf, and the weighted mean times this pixel's specular albedo E is the estimate. The
// ratio cancels most of the pdf noise that a blur of the same samples keeps. Neighbours on another surface (depth,
// normal) don't count; the radius grows with roughness (mirror-like surfaces keep their own ray).
// w: the reflection's hit distance, weighted the same way (0: none), for the temporal pass's mirror-image
// reprojection. A pixel's own ray is one random direction of the lobe (or none, when it took the diffuse lobe), so
// its distance alone put the mirror image anywhere along the ray.
// ---- The light tiles: each 8 x 8 tile's pixels' reports made its list (pathtrace.wgsl "Light tiles": the lights
// reported, each once: index, reports; ascending; the 64th vec4 holds their number, 63 at most). A workgroup is a
// tile: the grid is the traced one shifted by L.lt.xy, another offset each frame, so tile borders do not stay put.
// (LT_LIST, LT_NONE: records.wgsl. A list is as long as a tile has pixels.)
var<workgroup> lt_keys: array<u32, 64>;
var<workgroup> lt_first: array<u32, 64>;
var<workgroup> lt_sg: array<u32, 16>;
var<workgroup> lt_any: u32;

@compute @workgroup_size(64)
fn light_tiles(
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
    /* @sg-begin
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) sg_num: u32,
    @sg-end */
) {
    let gid = vec3<u32>(wg.x * 8u + (li & 7u), wg.y * 8u + (li >> 3u), 0u);
    let px = vec2<i32>(gid.xy) - vec2<i32>(L.lt.xy);
    var key = LT_NONE;
    if (px.x >= 0 && px.y >= 0 && px.x < i32(L.isz.x) && px.y < i32(L.isz.y)) {
        key = min(u32(light_rw[u32(px.y) * L.isz.x + u32(px.x)].w), LT_NONE);
    }
    let list = (wg.y * L.lt.w + wg.x) * LT_LIST;
    lt_keys[li] = key;
    /* @sg-begin
    let sg_has = subgroupAny(key != LT_NONE);
    if (sg_lane == 0u) { lt_sg[sg_id] = u32(sg_has); }
    workgroupBarrier();
    if (li == 0u) {
        var a = 0u;
        for (var s = 0u; s < sg_num; s++) { a |= lt_sg[s]; }
        lt_any = a;
    }
    @sg-end */
    // @nosg-begin
    workgroupBarrier();
    if (li < 8u) {
        var s8 = 0u;
        for (var k = 0u; k < 8u; k++) { s8 |= u32(lt_keys[li * 8u + k] != LT_NONE); }
        lt_sg[li] = s8;
    }
    workgroupBarrier();
    if (li == 0u) {
        lt_any = lt_sg[0] | lt_sg[1] | lt_sg[2] | lt_sg[3] | lt_sg[4] | lt_sg[5] | lt_sg[6] | lt_sg[7];
    }
    // @nosg-end
    if (workgroupUniformLoad(&lt_any) == 0u) {
        if (li == 0u) { light_lists[list + LT_LIST - 1u] = vec4<f32>(0.0); }
        return;
    }
    // Whether it is the first of the tile's reports of its light, and how many there are (four reports a step).
    var same = vec4<u32>(0u);
    var before = vec4<u32>(0u);
    let k0 = vec4<u32>(key);
    for (var j = 0u; j < 64u; j += 4u) {
        let eq = vec4<u32>(lt_keys[j], lt_keys[j + 1u], lt_keys[j + 2u], lt_keys[j + 3u]) == k0;
        same += vec4<u32>(eq);
        before += vec4<u32>(eq & (vec4<u32>(j, j + 1u, j + 2u, j + 3u) < vec4<u32>(li)));
    }
    let first = key != LT_NONE && before.x + before.y + before.z + before.w == 0u;
    lt_first[li] = u32(first);
    workgroupBarrier();
    // The first reports are the list: each after those of smaller keys.
    var less = vec4<u32>(0u);
    var all = vec4<u32>(0u);
    for (var j = 0u; j < 64u; j += 4u) {
        let f = vec4<u32>(lt_first[j], lt_first[j + 1u], lt_first[j + 2u], lt_first[j + 3u]);
        less += f * vec4<u32>(vec4<u32>(lt_keys[j], lt_keys[j + 1u], lt_keys[j + 2u], lt_keys[j + 3u]) < k0);
        all += f;
    }
    let at = less.x + less.y + less.z + less.w;
    if (first && at < LT_LIST - 1u) { light_lists[list + at] = vec4<f32>(f32(key), f32(same.x + same.y + same.z + same.w), 0.0, 0.0); }
    if (li == 0u) { light_lists[list + LT_LIST - 1u] = vec4<f32>(f32(min(all.x + all.y + all.z + all.w, LT_LIST - 1u)), 0.0, 0.0, 0.0); }
}

@compute @workgroup_size(8, 8, 1)
fn refl(@builtin(global_invocation_id) gid: vec3<u32>) {
    let iw = L.isz.x;
    let ih = L.isz.y;
    if (gid.x >= iw || gid.y >= ih) { return; }
    let i = gid.y * iw + gid.x;
    var outv = vec3<f32>(0.0);
    var rt = 0.0;
    let c0 = sample_px[i].color;
    let t = c0.w;
    let n0_raw = sample_px[i].normal.xyz;
    let anim0 = sample_px[i].albedo.w > 1.5 && t > 0.0;
    let n = normalize(n0_raw + vec3<f32>(1e-6));
    // (And a compact copy of the sample's surface for the diffuse filter's edge stops, `sb`, free until the upscaler:
    // normal, first-hit distance, negative on animated emitters. Here because this pass reads the sample whole: the
    // 80-byte samples cost the filter twice the bandwidth, and a pass of its own read them again, 0.18 ms.)
    sb[i] = vec4<f32>(n, select(t, -t, anim0));
    if (t > 0.0 && arrayLength(&refl_in) >= 2u * iw * ih) {
        let e = refl_in[i * 2u + 1u].rgb;
        if (any(e > vec3<f32>(0.0))) {
            let rough = max(sample_px[i].emit.w, 0.02);
            let a2 = rough * rough * rough * rough;
            let sp = sample_pos(i32(gid.x), i32(gid.y));
            let d = ray_dir(L.cur, sp.x, sp.y);
            let x = L.cur.pos.xyz + d * t;
            let v = -d;
            let nov = max(dot(n, v), 1e-4);
            let radius = clamp(rough * 24.0, 1.0, 10.0);
            let rot = f32(reconstruction_phase(i) >> 8u) / 16777216.0 * 6.2831853;
            var sum = vec3<f32>(0.0);
            var wsum = 0.0;
            var tsum = 0.0;
            var twsum = 0.0;
            var own = vec3<f32>(0.0); // this pixel's specular share when its sample took the diffuse lobe
            for (var k = 0u; k <= RESOLVE_N; k++) {
                var q = vec2<i32>(gid.xy);
                if (k > 0u) {
                    // Vogel disk, rotated per pixel and frame.
                    let r = radius * sqrt((f32(k) - 0.5) / f32(RESOLVE_N));
                    let a = f32(k) * 2.3999632 + rot;
                    q += vec2<i32>(round(vec2<f32>(cos(a), sin(a)) * r));
                }
                if (q.x < 0 || q.y < 0 || q.x >= i32(iw) || q.y >= i32(ih)) { continue; }
                let j = u32(q.y) * iw + u32(q.x);
                let rj = refl_in[j * 2u];
                if (k == 0u && rj.w < 0.0) { own = rj.rgb; }
                if (rj.w <= 0.0) { continue; }
                var tj = t;
                if (k > 0u) { tj = sample_px[j].color.w; }
                if (k > 0u && (tj <= 0.0 || abs(tj - t) > 0.05 * t + 0.02)) { continue; }
                if (k > 0u && dot(normalize(sample_px[j].normal.xyz + vec3<f32>(1e-6)), n) < 0.9) { continue; }
                var l = oct_dec(bitcast<u32>(refl_in[j * 2u + 1u].w));
                let st = sample_px[j].spec.w;
                if (k > 0u && st > 0.0 && st < 1.0e3) {
                    // Re-aim at j's hit from this surface point (contact reflections).
                    let pjp = sample_pos(q.x, q.y);
                    let xj = L.cur.pos.xyz + ray_dir(L.cur, pjp.x, pjp.y) * tj;
                    l = normalize(xj + l * st - x);
                }
                let nol = dot(n, l);
                if (nol <= 0.0) { continue; }
                let h = normalize(v + l);
                let w = d_ggx(a2, max(dot(n, h), 0.0)) * vis_smith(a2, nov, nol) * nol / rj.w;
                if (!(w > 0.0) || non_finite(rj.rgb)) { continue; }
                sum += rj.rgb * w;
                wsum += w;
                if (st > 0.0 && st < 1.0e3) {
                    tsum += st * w;
                    twsum += w;
                }
            }
            if (wsum > 0.0) { outv = e * sum / wsum; } else { outv = own; }
            if (twsum > 0.0) { rt = tsum / twsum; }
        }
    }
    if (non_finite(outv)) { outv = vec3<f32>(0.0); }
    refl_res[i] = vec4<f32>(outv, select(0.0, rt, rt > 0.0 && rt < 1.0e3));
}

// Ceiling for one lighting sample: misc2.y display units at the current (auto) exposure.
fn sample_clamp() -> f32 {
    return L.misc2.y / max(exposure_scale(), 1e-8);
}

// The media between the camera and traced sample q's first hit (pathtrace.wgsl `media_composite`): their
// transmittance, which the sample's diffuse and specular lighting do not carry (it is applied where they are composed,
// after their histories and filters), and how much of the pixel is a medium that changes with time.
fn medium_tr(q: u32) -> f32 {
    return clamp(fract(sample_px[q].normal.w) * 2.0, 0.0, 1.0);
}
fn medium_share(q: u32) -> f32 {
    return floor(sample_px[q].normal.w) / 255.0;
}

fn sample_color(q: u32) -> vec3<f32> {
    return (sample_diffuse(q) + sample_specular(q)) * medium_tr(q) + sample_emission(q);
}

// The traced sample under an output pixel (nearest by the pixels' centres).
fn sample_under(x: u32, y: u32) -> u32 {
    let sx = min(u32((f32(x) + 0.5) * f32(L.isz.x) / f32(L.size.x)), L.isz.x - 1u);
    let sy = min(u32((f32(y) + 0.5) * f32(L.isz.y) / f32(L.size.y)), L.isz.y - 1u);
    return sy * L.isz.x + sx;
}

// Position of traced sample (qx, qy), in output pixels: every sample of a frame has the frame's jitter.
fn sample_pos(qx: i32, qy: i32) -> vec2<f32> {
    let p = vec2<f32>(f32(qx), f32(qy));
    if (all(L.size.xy == L.isz.xy)) {
        let origin = vec2<f32>(L.film.xy);
        return ((p + origin) + L.jit.xy) - origin;
    }
    return (p + L.jit.xy) * (vec2<f32>(L.size.xy) / vec2<f32>(L.isz.xy));
}


// Previous-frame pixel position of world point p (x < 0: behind the previous camera).
fn prev_pixel(p: vec3<f32>) -> vec3<f32> {
    let d = p - L.prev.pos.xyz;
    let z = dot(d, L.prev.fwd.xyz);
    if (z <= 1e-4) { return vec3<f32>(-1.0, -1.0, 0.0); }
    let px = dot(d, L.prev.right.xyz) / (z * L.prev.pos.w * L.prev.fwd.w);
    let py = dot(d, L.prev.up.xyz) / (z * L.prev.pos.w);
    let uv = vec2<f32>(px * 0.5 + 0.5, 0.5 - py * 0.5);
    return vec3<f32>(uv * vec2<f32>(L.film.zw) - vec2<f32>(L.film.xy) - 0.5, z);
}

// The same in this frame.
fn cur_pixel(p: vec3<f32>) -> vec3<f32> {
    let d = p - L.cur.pos.xyz;
    let z = dot(d, L.cur.fwd.xyz);
    if (z <= 1e-4) { return vec3<f32>(-1.0, -1.0, 0.0); }
    let px = dot(d, L.cur.right.xyz) / (z * L.cur.pos.w * L.cur.fwd.w);
    let py = dot(d, L.cur.up.xyz) / (z * L.cur.pos.w);
    let uv = vec2<f32>(px * 0.5 + 0.5, 0.5 - py * 0.5);
    return vec3<f32>(uv * vec2<f32>(L.film.zw) - vec2<f32>(L.film.xy) - 0.5, z);
}

fn camera_moves() -> bool {
    return any(L.cur.pos != L.prev.pos) || any(L.cur.fwd != L.prev.fwd) || any(L.cur.right != L.prev.right) || any(L.cur.up != L.prev.up);
}

// The world point camera c sees at output position e (pixel edges: sample_pos's) at view depth z (0: the sky, as far
// as compose puts it).
fn view_point(c: Cam, e: vec2<f32>, z: f32) -> vec3<f32> {
    let dir = ray_dir(c, e.x, e.y);
    return c.pos.xyz + dir * select(1.0e6, z / max(dot(dir, c.fwd.xyz), 1e-6), z > 0.0);
}
