// ------------------------------------------------------------------------------------------------ exposure

// Exposure applied to scene radiance: manual (ae2.x) or this frame's auto exposure.
fn exposure_scale() -> f32 {
    if (L.ae2.w > 0.5) { return ae_state[0].x; }
    return L.misc.x;
}

fn qw() -> u32 { return (L.size.x + 3u) / 4u; }
fn qh() -> u32 { return (L.size.y + 3u) / 4u; }

// The exposure the frame's metering and thresholds go by: the manual one, or auto exposure's as the last frame left
// it (its first frame: the exposure the view starts with).
fn metering_exposure() -> f32 {
    if (L.ae2.w > 0.5 && ae_state[0].w > 0.5) { return ae_state[0].x; }
    return L.misc.x;
}

const AE_BINS: u32 = 64u;
// What a sample's position in the histogram's range (0 .. 1) is multiplied by in a bin's sum: as fine as 32 bits hold
// for every quarter-resolution texel in one bin.
fn ae_fix() -> f32 { return min(65536.0, floor(4.0e9 / f32(qw() * qh()))); }

// How much of a pixel blooms (post.rs `bloom_share`): all of it under a negative threshold, else from the threshold
// (exposed luminance) to one unit above it.
fn bloom_share(exposed: f32) -> f32 {
    if (L.post.z < 0.0) { return 1.0; }
    return clamp(exposed - L.post.z, 0.0, 1.0);
}

// The quarter-resolution view of the image (`fa`, unexposed), one read of it for three users. Per 4 x 4 block: the
// log2 of its mean luminance into `lumq` (`lum_blur` and local exposure read it; not under 12 stops below middle grey
// at the frame's exposure, post.rs `log_floor`); the same into auto exposure's histogram (`ae_bins`: a count and the
// sum of the positions in the range per bin; luminances outside the range are not counted, post.rs `exposure_scale`);
// and the mean of what blooms with that log2 luminance as the bloom pyramid's level 0 (post.rs `Pyramid`).
var<workgroup> ae_loc: array<atomic<u32>, 128>;

@compute @workgroup_size(8, 8, 1)
fn lum_down(@builtin(global_invocation_id) local_id: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let gid = local_id + vec3<u32>(0u, L.strip.y / 4u, 0u);
    let auto_ae = L.ae2.w > 0.5;
    if (auto_ae) {
        atomicStore(&ae_loc[li], 0u);
        atomicStore(&ae_loc[AE_BINS + li], 0u);
        workgroupBarrier();
    }
    let in_bounds = gid.x < qw() && gid.y < (L.strip.z + 3u) / 4u;
    if (!in_bounds && !auto_ae) { return; }
    if (in_bounds) {
        let e = metering_exposure();
        var glow = vec3<f32>(0.0);
        var sum = 0.0;
        var n = 0.0;
        for (var y = gid.y * 4u; y < min(gid.y * 4u + 4u, L.size.y); y++) {
            for (var x = gid.x * 4u; x < min(gid.x * 4u + 4u, L.size.x); x++) {
                let c = finite_or_zero(max(fa[(y - L.strip.x) * L.size.x + x].rgb, vec3<f32>(0.0)));
                let l = lum(c);
                glow += c * bloom_share(l * e);
                sum += l;
                n += 1.0;
            }
        }
        let mean = sum / max(n, 1.0);
        let floor_l = log2(0.18 / 4096.0 / max(e, 1e-20));
        var l2 = floor_l;
        if (mean > 0.0) {
            l2 = log2(mean);
            if (auto_ae) {
                let t = (l2 - L.ae.z) / (L.ae.w - L.ae.z);
                if (t >= 0.0 && t <= 1.0) {
                    let b = min(u32(t * f32(AE_BINS)), AE_BINS - 1u);
                    atomicAdd(&ae_loc[b], 1u);
                    atomicAdd(&ae_loc[AE_BINS + b], u32(t * ae_fix() + 0.5));
                }
            }
        }
        let q = gid.y * qw() + gid.x;
        lumq[q] = max(l2, floor_l);
        if (L.misc.w > 0.5) { bloom_a[q] = vec4<f32>(glow / max(n, 1.0), max(l2, floor_l)); }
    }
    if (auto_ae) {
        workgroupBarrier();
        let bc = atomicLoad(&ae_loc[li]);
        if (bc > 0u) {
            atomicAdd(&ae_bins[li], bc);
            atomicAdd(&ae_bins[AE_BINS + li], atomicLoad(&ae_loc[AE_BINS + li]));
        }
    }
}

// Beyond this distance from its target (stops) auto exposure moves at its speed; within it, it closes in
// exponentially (no stop at the speed's last step). Unreal's documentation describes the same two regimes and this
// default distance.
const AE_EASE: f32 = 1.5;

// Auto exposure (L.ae2.w > 0.5) from the histogram, into `ae_state[0]` = (exposure scale, its target, log2 of the
// metered average luminance, 1 = valid): post.rs `metered_average` (the average luminance between the low and the
// high fraction of the histogram) and `auto_target` (middle grey x compensation over it, the average within its
// limits), then the exposure moved toward the target at the speed for a scene that got brighter / darker (L.ae3;
// snapped on a reset). One invocation does it and clears the histogram for the next frame.
@compute @workgroup_size(64, 1, 1)
fn exposure(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (lid.x != 0u || L.ae2.w < 0.5) { return; }
    let prev = ae_state[0];
    var total = 0.0;
    for (var b = 0u; b < AE_BINS; b++) { total += f32(atomicLoad(&ae_bins[b])); }
    var goal = select(L.misc.x, prev.y, prev.w > 0.5);
    var avg_log = prev.z;
    if (total > 0.0) {
        let lo = clamp(L.ae.x, 0.0, 1.0) * total;
        let hi = max(clamp(L.ae.y, 0.0, 1.0), clamp(L.ae.x, 0.0, 1.0)) * total;
        let fix = ae_fix();
        var seen = 0.0;
        var sum = 0.0;
        var n = 0.0;
        var at_low = -1.0;
        for (var b = 0u; b < AE_BINS; b++) {
            let c = f32(atomicLoad(&ae_bins[b]));
            if (c > 0.0) {
                let l = exp2(L.ae.z + f32(atomicLoad(&ae_bins[AE_BINS + b])) / (c * fix) * (L.ae.w - L.ae.z));
                let part = min(seen + c, hi) - max(seen, lo);
                if (part > 0.0) {
                    sum += part * l;
                    n += part;
                }
                // (A window narrower than one sample: the sample at the low bound.)
                if (at_low < 0.0 && seen + c >= lo) { at_low = l; }
            }
            seen += c;
        }
        var avg = at_low;
        if (n > 0.0) { avg = sum / n; }
        if (avg > 0.0) {
            goal = 0.18 * L.ae2.x / clamp(avg, L.ae2.y, L.ae2.z);
            avg_log = log2(avg);
        }
    }
    var e = goal;
    if (prev.w > 0.5 && prev.x > 0.0 && L.ae3.w < 0.5) {
        // Stops still to go: positive when the scene got brighter (the exposure has to come down).
        let d = log2(prev.x / goal);
        let speed = select(L.ae3.y, L.ae3.x, d > 0.0) * L.ae3.z;
        let far = max(abs(d) - AE_EASE, 0.0);
        let linear = min(far, speed);
        // (What of the frame's time the linear part did not use closes in exponentially.)
        var rest = abs(d) - linear;
        if (far <= speed) { rest *= exp(-(speed - linear) / AE_EASE); }
        e = goal * exp2(sign(d) * rest);
    }
    // 冻结本帧用于辉光阈值的前曝光。显示使用更新后的值，两者可能不同。
    ae_state[1] = vec4<f32>(metering_exposure(), 0.0, 0.0, 1.0);
    ae_state[0] = vec4<f32>(e, goal, avg_log, 1.0);
    for (var b = 0u; b < 2u * AE_BINS; b++) { atomicStore(&ae_bins[b], 0u); }
}

// Edge-aware blur of the quarter-res log luminance (local exposure's base layer): range weight on log2 lum.
@compute @workgroup_size(8, 8, 1)
fn lum_blur(@builtin(global_invocation_id) gid: vec3<u32>) {
    let W = qw();
    let H = qh();
    if (gid.x >= W || gid.y >= H) { return; }
    let c = lumq[gid.y * W + gid.x];
    var acc = 0.0;
    var ws = 0.0;
    for (var j = -4; j <= 4; j++) {
        for (var i = -4; i <= 4; i++) {
            let x = clamp(i32(gid.x) + i * 2, 0, i32(W) - 1);
            let y = clamp(i32(gid.y) + j * 2, 0, i32(H) - 1);
            let v = lumq[u32(y) * W + u32(x)];
            let d = v - c;
            let wgt = exp(-f32(i * i + j * j) / 18.0 - d * d * 0.5);
            acc += v * wgt;
            ws += wgt;
        }
    }
    lumb[gid.y * W + gid.x] = acc / ws;
}

// Local exposure's factor (post.rs `local_exposure_factor`: a base / detail decomposition of log luminance) for exposed
// log2 luminance `l` at output pixel (x, y), exposure scale `e`: the base is `lumb` (the edge-aware blur of `lumq`)
// blended with `wide` (the wide plain blur, the bloom pyramid's fourth channel) by L.lx.z; its distance from the pivot
// (middle grey, times auto exposure's compensation) is scaled by L.lx.x above and L.lx.y below, the detail by L.lx.w.
fn local_exposure(l: f32, x: f32, y: f32, e: f32, wide: f32) -> f32 {
    if (L.lx.x == 1.0 && L.lx.y == 1.0 && L.lx.w == 1.0) { return 1.0; }
    let p = (vec2<f32>(x, y) + 0.5) / 4.0 - 0.5;
    let p0 = vec2<i32>(floor(p));
    let f = p - floor(p);
    let hi = vec2<i32>(i32(qw()) - 1, i32(qh()) - 1);
    let a = clamp(p0, vec2<i32>(0), hi);
    let b = clamp(p0 + 1, vec2<i32>(0), hi);
    let W = i32(qw());
    let edge = mix(mix(lumb[a.y * W + a.x], lumb[a.y * W + b.x], f.x), mix(lumb[b.y * W + a.x], lumb[b.y * W + b.x], f.x), f.y);
    let le = log2(max(e, 1e-20));
    let base = mix(edge, wide, L.lx.z) + le;
    let pivot = log2(0.18 * select(1.0, L.ae2.x, L.ae2.w > 0.5));
    let o = pivot + (base - pivot) * select(L.lx.y, L.lx.x, base > pivot) + (l - base) * L.lx.w;
    return exp2(clamp(o - l, -8.0, 8.0));
}

// ------------------------------------------------------------------------------------------------ bloom

// Bloom (post.rs `BloomPlan`, `Pyramid`: the same arithmetic on the CPU): a sum of Gaussians of the picture, one a
// stage, as a weighted sum of the levels of an image pyramid (Burt & Adelson 1983, "The Laplacian Pyramid as a
// Compact Image Code": each level the one above under a small binomial kernel, at half the resolution) with the
// Gaussians wider than its coarsest level summed directly on that level's few texels. Level 0 is `lum_down`'s
// (a quarter of the output each way), `bloom_down1..5` make the rest, `bloom_wide_rows` and `bloom_wide` the coarsest
// level's part of the sum, `bloom_up4..0` add each level by its weight to the sum from below, bilinearly; `bloom_at`
// reads level 0. The fourth channel carries log2 luminance through the same passes with weights of its own: the wide
// blur local exposure blends its base with. 12 passes after `lum_down`, of 1/64 of the output's pixels and less. A stage
// narrower than level 0 can be (under about 2 output pixels: the first stages of a small output) is blended with a
// five-pixel kernel of the output's own pixels in `post`.
// (The offline chain takes each stage's Gaussian to its own shape, post.rs `gaussian`: next to a light hundreds of
// times brighter than its surroundings the pyramid's compact kernels end sooner than a Gaussian's tail.)
const BLOOM_TOP: u32 = 5u;

fn bloom_size(j: u32) -> vec2<u32> {
    var d = vec2<u32>(qw(), qh());
    for (var k = 0u; k < j; k++) { d = (d + 1u) / 2u; }
    return max(d, vec2<u32>(1u));
}

// Where level j starts in `bloom_a` (BLOOM_TOP + 1: `bloom_wide`'s sum; after it, `bloom_wide_rows`' copies).
fn bloom_base(j: u32) -> u32 {
    var d = max(vec2<u32>(qw(), qh()), vec2<u32>(1u));
    var o = 0u;
    for (var k = 0u; k < j; k++) {
        o += d.x * d.y;
        if (k < BLOOM_TOP) { d = max((d + 1u) / 2u, vec2<u32>(1u)); }
    }
    return o;
}

fn bloom_texel(base: u32, d: vec2<u32>, x: i32, y: i32) -> vec4<f32> {
    return bloom_a[base + u32(clamp(y, 0, i32(d.y) - 1)) * d.x + u32(clamp(x, 0, i32(d.x) - 1))];
}

fn bloom_bilinear(base: u32, d: vec2<u32>, p: vec2<f32>) -> vec4<f32> {
    let p0 = vec2<i32>(floor(p));
    let f = p - floor(p);
    return mix(mix(bloom_texel(base, d, p0.x, p0.y), bloom_texel(base, d, p0.x + 1, p0.y), f.x), mix(bloom_texel(base, d, p0.x, p0.y + 1), bloom_texel(base, d, p0.x + 1, p0.y + 1), f.x), f.y);
}

// Level j from level j - 1: the binomial [1 3 3 1] / 8 each way, centred between its texels.
fn bloom_down(gid: vec3<u32>, j: u32) {
    let d = bloom_size(j);
    if (L.misc.w < 0.5 || gid.x >= d.x || gid.y >= d.y) { return; }
    let sd = bloom_size(j - 1u);
    let so = bloom_base(j - 1u);
    var s = vec4<f32>(0.0);
    for (var dy = 0; dy < 4; dy++) {
        for (var dx = 0; dx < 4; dx++) {
            let k = select(0.375, 0.125, dx == 0 || dx == 3) * select(0.375, 0.125, dy == 0 || dy == 3);
            s += bloom_texel(so, sd, i32(gid.x) * 2 + dx - 1, i32(gid.y) * 2 + dy - 1) * k;
        }
    }
    bloom_a[bloom_base(j) + gid.y * d.x + gid.x] = s;
}

@compute @workgroup_size(8, 8, 1)
fn bloom_down1(@builtin(global_invocation_id) gid: vec3<u32>) { bloom_down(gid, 1u); }
@compute @workgroup_size(8, 8, 1)
fn bloom_down2(@builtin(global_invocation_id) gid: vec3<u32>) { bloom_down(gid, 2u); }
@compute @workgroup_size(8, 8, 1)
fn bloom_down3(@builtin(global_invocation_id) gid: vec3<u32>) { bloom_down(gid, 3u); }
@compute @workgroup_size(8, 8, 1)
fn bloom_down4(@builtin(global_invocation_id) gid: vec3<u32>) { bloom_down(gid, 4u); }
@compute @workgroup_size(8, 8, 1)
fn bloom_down5(@builtin(global_invocation_id) gid: vec3<u32>) { bloom_down(gid, 5u); }

// The Gaussians wider than the pyramid, summed on the coarsest level's texels within L.bl2.z of each (the edge texels
// repeat outward), each way in turn: a Gaussian is the product of its two axes, so one pass blurs the rows once per
// Gaussian (its own copy of the level behind the pyramid in `bloom_a`: BLOOM_TOP + 2 + k; the last for the fourth
// channel's) and the next the columns, adding them by their weights (L.bw; L.lb2.zw for the fourth channel) to the
// level's own share: the coarsest level's part of the sum (BLOOM_TOP + 1). Each kernel is divided by its own sum.
const BLOOM_WIDE: u32 = 6u;

fn bloom_wide_pair(k: u32) -> vec2<f32> {
    if (k == BLOOM_WIDE) { return L.lb2.zw; }
    let pair = L.bw[k / 2u];
    if ((k & 1u) == 0u) { return pair.xy; }
    return pair.zw;
}

@compute @workgroup_size(8, 8, 1)
fn bloom_wide_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = bloom_size(BLOOM_TOP);
    let r = i32(L.bl2.z);
    if (L.misc.w < 0.5 || r <= 0 || gid.x >= d.x || gid.y >= d.y) { return; }
    let o = bloom_base(BLOOM_TOP);
    let n = d.x * d.y;
    for (var k = 0u; k <= BLOOM_WIDE; k++) {
        let pair = bloom_wide_pair(k);
        if (pair.x <= 0.0) { continue; }
        var s = vec4<f32>(0.0);
        var ws = 0.0;
        for (var dx = -r; dx <= r; dx++) {
            let g = exp(-f32(dx * dx) * pair.y);
            s += bloom_texel(o, d, i32(gid.x) + dx, i32(gid.y)) * g;
            ws += g;
        }
        bloom_a[o + (2u + k) * n + gid.y * d.x + gid.x] = s / ws;
    }
}

@compute @workgroup_size(8, 8, 1)
fn bloom_wide(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = bloom_size(BLOOM_TOP);
    if (L.misc.w < 0.5 || gid.x >= d.x || gid.y >= d.y) { return; }
    let o = bloom_base(BLOOM_TOP);
    let n = d.x * d.y;
    let own = bloom_a[o + gid.y * d.x + gid.x];
    var sum = vec4<f32>(own.rgb * L.bl2.y, own.w * L.lb2.y);
    let r = i32(L.bl2.z);
    for (var k = 0u; k <= BLOOM_WIDE; k++) {
        let pair = bloom_wide_pair(k);
        if (r <= 0 || pair.x <= 0.0) { continue; }
        var s = vec4<f32>(0.0);
        var ws = 0.0;
        for (var dy = -r; dy <= r; dy++) {
            let g = exp(-f32(dy * dy) * pair.y);
            s += bloom_texel(o + (2u + k) * n, d, i32(gid.x), i32(gid.y) + dy) * g;
            ws += g;
        }
        s *= pair.x / ws;
        if (k == BLOOM_WIDE) { sum.w += s.w; } else { sum += vec4<f32>(s.rgb, 0.0); }
    }
    bloom_a[o + n + gid.y * d.x + gid.x] = sum;
}

// Level j becomes the sum from it down: itself by its weights, plus the level below's sum, bilinear.
fn bloom_up(gid: vec3<u32>, j: u32) {
    let d = bloom_size(j);
    if (L.misc.w < 0.5 || gid.x >= d.x || gid.y >= d.y) { return; }
    let o = bloom_base(j) + gid.y * d.x + gid.x;
    var src = j + 1u;
    if (src == BLOOM_TOP) { src = BLOOM_TOP + 1u; }
    let below = bloom_bilinear(bloom_base(src), bloom_size(j + 1u), (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / 2.0 - 0.5);
    let own = bloom_a[o];
    var wc = L.bl2[j & 3u];
    var wb = L.lb2[j & 3u];
    if (j < 4u) {
        wc = L.bl[j];
        wb = L.lb[j];
    }
    bloom_a[o] = vec4<f32>(own.rgb * wc + below.rgb, own.w * wb + below.w);
}

@compute @workgroup_size(8, 8, 1)
fn bloom_up4(@builtin(global_invocation_id) gid: vec3<u32>) { bloom_up(gid, 4u); }
@compute @workgroup_size(8, 8, 1)
fn bloom_up3(@builtin(global_invocation_id) gid: vec3<u32>) { bloom_up(gid, 3u); }
@compute @workgroup_size(8, 8, 1)
fn bloom_up2(@builtin(global_invocation_id) gid: vec3<u32>) { bloom_up(gid, 2u); }
@compute @workgroup_size(8, 8, 1)
fn bloom_up1(@builtin(global_invocation_id) gid: vec3<u32>) { bloom_up(gid, 1u); }
@compute @workgroup_size(8, 8, 1)
fn bloom_up0(@builtin(global_invocation_id) gid: vec3<u32>) { bloom_up(gid, 0u); }

// The pyramid's sum at output pixel (x, y): rgb the bloom to add (unexposed), w the wide blur of log2 luminance.
fn bloom_at(x: f32, y: f32) -> vec4<f32> {
    return bloom_bilinear(0u, vec2<u32>(qw(), qh()), (vec2<f32>(x, y) + 0.5) / 4.0 - 0.5);
}

// ------------------------------------------------------------------------------------------------ depth of field

// The signed circle-of-confusion radius (output px) at view depth z (0 = sky: as far as can be), negative in front
// of the focus plane: a thin lens' (live/mod.rs `dof_params`: L.dof.x the radius of a point at infinity, L.dof.y the
// focus distance), r_inf (1 - s / z), held to the largest radius L.dof.z.
fn dof_coc(z: f32) -> f32 {
    if (L.dof.x <= 0.0) { return 0.0; }
    if (z <= 0.0) { return min(L.dof.x, L.dof.z); }
    return clamp(L.dof.x * (1.0 - L.dof.y / z), -L.dof.z, L.dof.z);
}

const DOF_TILE: u32 = 16u;
const DOF_SAMPLES: i32 = 48;

// Largest CoC per 16 x 16 tile (into lumq, free until `lum_down`): bounds each pixel's gather.
@compute @workgroup_size(8, 8, 1)
fn dof_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = (L.size.x + DOF_TILE - 1u) / DOF_TILE;
    let th = (L.size.y + DOF_TILE - 1u) / DOF_TILE;
    if (gid.x >= tw || gid.y >= th || L.dof.x <= 0.0) { return; }
    var m = 0.0;
    for (var y = gid.y * DOF_TILE; y < min((gid.y + 1u) * DOF_TILE, L.size.y); y++) {
        for (var x = gid.x * DOF_TILE; x < min((gid.x + 1u) * DOF_TILE, L.size.x); x++) {
            m = max(m, abs(sb[y * L.size.x + x].w));
        }
    }
    lumq[gid.y * tw + gid.x] = m;
}

// Depth of field on the upscaled HDR image (sb -> fa, or fb when motion blur follows), before motion blur as in UE.
// Scatter as gather over the largest CoC around: each pixel spreads its colour over its own CoC disk. Samples in front
// of this pixel form a foreground layer over the rest, its coverage from their spread; samples behind count only as
// far as this pixel's own CoC reaches, so blurred background doesn't cover a sharp pixel.
@compute @workgroup_size(8, 8, 1)
fn dof(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = L.size.x;
    let h = L.size.y;
    if (gid.x >= w || gid.y >= h || L.dof.x <= 0.0) { return; }
    let i = gid.y * w + gid.x;
    let center = sb[i];
    let ci = abs(center.w);
    let tw = (w + DOF_TILE - 1u) / DOF_TILE;
    let th = (h + DOF_TILE - 1u) / DOF_TILE;
    let tx = i32(gid.x / DOF_TILE);
    let ty = i32(gid.y / DOF_TILE);
    var r = ci;
    for (var k = 0; k < 9; k++) {
        let x = tx + k % 3 - 1;
        let y = ty + k / 3 - 1;
        if (x < 0 || y < 0 || x >= i32(tw) || y >= i32(th)) { continue; }
        r = max(r, lumq[u32(y) * tw + u32(x)]);
    }
    var outv = center.rgb;
    if (r >= 0.5) {
        let pi = 3.14159265;
        let zi = view_depth(i);
        let area = pi * r * r / f32(DOF_SAMPLES); // pixels each sample stands for
        let rot = 6.2831853 * fract(52.9829189 * fract(0.06711056 * f32(gid.x) + 0.00583715 * f32(gid.y)));
        var bw = 1.0 / (pi * max(ci * ci, 0.25));
        var bg = center.rgb * bw;
        var fg = vec3<f32>(0.0);
        var fw = 0.0;
        let pc = vec2<f32>(f32(gid.x), f32(gid.y));
        for (var k = 0; k < DOF_SAMPLES; k++) {
            let a = f32(k) * 2.39996323 + rot; // Vogel disk
            let q = vec2<i32>(round(pc + r * sqrt((f32(k) + 0.5) / f32(DOF_SAMPLES)) * vec2<f32>(cos(a), sin(a))));
            if (q.x < 0 || q.y < 0 || q.x >= i32(w) || q.y >= i32(h)) { continue; }
            let j = u32(q.y) * w + u32(q.x);
            let sj = sb[j];
            let cj = abs(sj.w);
            let d = length(vec2<f32>(q) - pc);
            let front = clamp((zi - view_depth(j)) / (0.02 * zi + 0.05), 0.0, 1.0);
            let wf = front * clamp(cj - d + 0.5, 0.0, 1.0) * area / (pi * max(cj * cj, 0.25));
            let rb = min(cj, ci);
            let wb = (1.0 - front) * clamp(rb - d + 0.5, 0.0, 1.0) * area / (pi * max(rb * rb, 0.25));
            fg += sj.rgb * wf;
            fw += wf;
            bg += sj.rgb * wb;
            bw += wb;
        }
        outv = bg / bw;
        if (fw > 1e-6) { outv = mix(outv, fg / fw, clamp(fw, 0.0, 1.0)); }
        if (non_finite(outv)) { outv = center.rgb; }
    }
    if (L.misc2.z > 0.0) { fb[i] = vec4<f32>(outv, 0.0); } else { fa[i] = vec4<f32>(outv, 0.0); }
}

// ------------------------------------------------------------------------------------------------ motion blur

// The image motion blur reads: depth of field's output, or the composed image.
fn mb_src(q: u32) -> vec3<f32> {
    if (L.dof.x > 0.0) { return fb[q].rgb; }
    return sb[q].rgb;
}

// Output pixel q's motion and depth: those of the traced sample under it (`compose`).
fn motion_under(q: u32) -> vec4<f32> {
    return sample_vel[sample_under(q % L.size.x, q / L.size.x)];
}

fn velocity(q: u32) -> vec2<f32> {
    return motion_under(q).xy * L.misc2.z;
}

fn view_depth(q: u32) -> f32 {
    let z = motion_under(q).z;
    return select(z, 1.0e6, z <= 0.0);
}

const MB_SAMPLES: i32 = 12;

// UE-style motion blur on the HDR image before bloom (MotionBlurAmount / Max / TargetFPS: misc2.z scales this frame's
// velocity to the blur length, post.w caps it). A reconstruction filter after McGuire et al. 2012 without tiles:
// samples along the pixel's own blur; a sample counts where it is in front and its own blur reaches this pixel, or
// behind and this pixel's blur reaches it, so moving objects smear over a static background but a static foreground
// stays sharp. sb (`upscale` writes there while it runs: misc2.z > 0, set only when the view or an object moved), or
// fb after depth of field -> fa.
@compute @workgroup_size(8, 8, 1)
fn mblur(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = L.size.x;
    let h = L.size.y;
    if (gid.x >= w || gid.y >= h || L.misc2.z <= 0.0) { return; }
    let i = gid.y * w + gid.x;
    var vc = velocity(i);
    let len_c = length(vc);
    let c = mb_src(i);
    if (len_c < 0.5) {
        fa[i] = vec4<f32>(c, 0.0);
        return;
    }
    if (len_c > L.post.w) { vc *= L.post.w / len_c; }
    let lc = min(len_c, L.post.w);
    let zc = view_depth(i);
    let sensor = gid.xy + L.film.xy;
    let jit = f32(((sensor.x * 73856093u) ^ (sensor.y * 19349663u) ^ (L.size.z * 83492791u)) & 1023u) / 1024.0 - 0.5;
    var sum = c / lc;
    var wsum = 1.0 / lc;
    for (var k = 0; k < MB_SAMPLES; k++) {
        let t = (f32(k) + 0.5 + jit) / f32(MB_SAMPLES) - 0.5;
        let q = vec2<i32>(round(vec2<f32>(f32(gid.x), f32(gid.y)) + vc * t));
        if (q.x < 0 || q.y < 0 || q.x >= i32(w) || q.y >= i32(h)) { continue; }
        let j = u32(q.y) * w + u32(q.x);
        let lj = min(length(velocity(j)), L.post.w);
        let zj = view_depth(j);
        let d = abs(t) * lc;
        let front = clamp(1.0 - (zj - zc) / (0.02 * zc + 0.05), 0.0, 1.0); // j at or in front of this pixel
        let back = clamp(1.0 - (zc - zj) / (0.02 * zc + 0.05), 0.0, 1.0);  // j at or behind it
        let cone_j = clamp(1.0 - d / max(lj, 1e-3), 0.0, 1.0) / max(lj, 1.0);
        let cone_c = clamp(1.0 - d / lc, 0.0, 1.0) / lc;
        let both = (1.0 - smoothstep(0.95 * lj, 1.05 * lj, d)) * (1.0 - smoothstep(0.95 * lc, 1.05 * lc, d)) / max(max(lj, lc), 1.0);
        let wt = front * cone_j + back * cone_c + 2.0 * both;
        sum += mb_src(j) * wt;
        wsum += wt;
    }
    var outv = sum / wsum;
    if (non_finite(outv)) { outv = c; }
    fa[i] = vec4<f32>(outv, 0.0);
}

// ------------------------------------------------------------------------------------------------ view modes

// Unreal-style view modes (`L.mode.x`), passes of their own before `post` that run only in them (live/layout.rs
// `PASSES`), so that `post` binds only what the picture needs. `view_raw`: base colour (1), world normal (2) and the
// diffuse history's length (5) of the traced sample under each output pixel, as they are, into the output (`post`
// leaves it).
@compute @workgroup_size(8, 8, 1)
fn view_raw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let mode = L.mode.x;
    if (gid.x >= L.size.x || gid.y >= L.size.y || (mode != 1u && mode != 2u && mode != 5u)) { return; }
    let tq = sample_under(gid.x, gid.y);
    var d = vec3<f32>(0.0);
    if (mode == 1u) {
        let a = clamp(sample_px[tq].albedo.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
        d = select(pow((a + 0.055) / 1.055, vec3<f32>(1.0 / 2.4)) * 1.055 - 0.055, a * 12.92, a <= vec3<f32>(0.0031308));
    } else if (mode == 2u) {
        let g = gb_unpack(gbuffer[this_half(tq)]);
        d = select(g.n * 0.5 + 0.5, vec3<f32>(0.0), g.depth == 0.0);
    } else if (mode == 5u) {
        let t = clamp(log2(max(diffuse_hist[this_half(tq)].w, 1.0)) / 12.0, 0.0, 1.0); // 1 .. 4096 frames (diffuse)
        d = clamp(vec3<f32>(1.5 - abs(4.0 * t - 3.0), 1.5 - abs(4.0 * t - 2.0), 1.5 - abs(4.0 * t - 1.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    } else {
        return;
    }
    let q = vec3<u32>(clamp(d, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5);
    out_px[gid.y * L.size.x + gid.x] = q.z | (q.y << 8u) | (q.x << 16u) | (255u << 24u);
}

// `view_hdr`: in place of the image `post` exposes and tonemaps (`fa`), the traced sample under the pixel: its
// accumulations without the spatial filters (3), and the denoised signals apart: diffuse (6: the composed colour less
// the rest), specular (7), deterministic direct light (8). (6 does not hold with depth of field and motion blur both
// on: the composed colour's buffer is theirs then.)
@compute @workgroup_size(8, 8, 1)
fn view_hdr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let mode = L.mode.x;
    if (gid.x >= L.size.x || gid.y >= L.size.y || (mode != 3u && mode != 6u && mode != 7u && mode != 8u)) { return; }
    let i = gid.y * L.size.x + gid.x;
    let tq = sample_under(gid.x, gid.y);
    var src = fa[i].rgb;
    if (mode == 3u) { src = (diffuse_hist[this_half(tq)].rgb * max(sample_px[tq].albedo.rgb, vec3<f32>(0.02)) + spec_hist[this_half(tq)].rgb) * medium_tr(tq) + sample_emission(tq) + direct_in[tq].rgb; }
    if (mode == 6u) { src = max(fb[tq].rgb - spec_load(1u, tq).rgb * medium_tr(tq) - sample_emission(tq) - direct_in[tq].rgb, vec3<f32>(0.0)); }
    if (mode == 8u) { src = direct_in[tq].rgb; }
    if (mode == 7u) { src = spec_load(1u, tq).rgb * medium_tr(tq); }
    fa[i] = vec4<f32>(src, fa[i].w);
}

// `view_sample`: the same with the raw sample under the pixel (4).
@compute @workgroup_size(8, 8, 1)
fn view_sample(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= L.size.x || gid.y >= L.size.y || L.mode.x != 4u) { return; }
    let i = gid.y * L.size.x + gid.x;
    fa[i] = vec4<f32>(sample_color(sample_under(gid.x, gid.y)), fa[i].w);
}

// ------------------------------------------------------------------------------------------------ post

// The colour table's axis (post.rs `lut_coord`): log2 of the exposed linear value over LUT_LOG_MIN .. LUT_LOG_MAX.
const LUT_LOG_MIN: f32 = -10.5;
const LUT_LOG_MAX: f32 = 6.5;
// post.rs `VIGNETTE_FIELD`, `FRINGE`, `GRAIN`, `FLARE_GAIN`, `GHOST_TINTS`.
const VIGNETTE_FIELD: f32 = 1.425;
const FRINGE: f32 = 0.002;
const GRAIN: f32 = 0.085;
const FLARE_GAIN: f32 = 1.0;
const FRAC_1_SQRT_2: f32 = 0.70710678;

fn ghost_tint(k: u32) -> vec3<f32> {
    switch k {
        case 0u { return vec3<f32>(1.05, 0.96, 0.86); }
        case 1u { return vec3<f32>(0.86, 0.98, 1.06); }
        case 2u { return vec3<f32>(0.98, 0.88, 1.06); }
        default { return vec3<f32>(0.90, 1.02, 0.94); }
    }
}

// Soft bloom sum (pyramid level 2, 1/16 res) at normalized UV (0..1): wide optical blur without sharp pinpoints,
// used by `lens_flare_at` so ghosts are smooth overlapping halos.
fn bloom_soft_at(uv: vec2<f32>) -> vec3<f32> {
    let d = bloom_size(2u);
    let p = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * vec2<f32>(f32(d.x), f32(d.y)) - 0.5;
    return bloom_bilinear(bloom_base(2u), d, p).rgb;
}

// Camera lens flare (post.rs `lens_flare_at`): four symmetric chromatic ghosts projected through the screen centre
// plus an aspect-corrected circular halo, sampled from the soft bloom pyramid (`bloom_a` level 2, unexposed) and
// soft-thresholded in exposed radiance.
fn lens_flare_at(uv: vec2<f32>, size: vec2<f32>, e: f32) -> vec3<f32> {
    let f = vec2<f32>(1.0) - uv;
    let gv = (vec2<f32>(0.5) - f) * L.lens.z;
    let glen = length(gv);
    let dir = select(vec2<f32>(0.0), gv / glen, glen > 1e-6);
    let shift = max(L.lens2.x, 0.0);
    let thresh = max(L.lens.y, 0.0);
    let aspect = size.x / max(size.y, 1.0);
    var acc = vec3<f32>(0.0);
    for (var k = 0u; k < 4u; k++) {
        let su = f + gv * f32(k + 1u);
        if (su.x >= 0.0 && su.x <= 1.0 && su.y >= 0.0 && su.y <= 1.0) {
            let d = length(vec2<f32>(0.5) - su) / FRAC_1_SQRT_2;
            let w0 = max(1.0 - d, 0.0);
            let w = w0 * w0 * w0 * w0;
            if (w > 0.0) {
                var col: vec3<f32>;
                if (shift > 0.0) {
                    col = vec3<f32>(bloom_soft_at(su + dir * shift).r, bloom_soft_at(su).g, bloom_soft_at(su - dir * shift).b);
                } else {
                    col = bloom_soft_at(su);
                }
                acc += max(col * e - vec3<f32>(thresh), vec3<f32>(0.0)) * ghost_tint(k) * w;
            }
        }
    }
    if (L.lens.w > 0.0) {
        let a = vec2<f32>((0.5 - f.x) * aspect, 0.5 - f.y);
        let al = length(a);
        if (al > 1e-5) {
            let hu = f + vec2<f32>(a.x / al / aspect, a.y / al) * L.lens.w;
            if (hu.x >= 0.0 && hu.x <= 1.0 && hu.y >= 0.0 && hu.y <= 1.0) {
                let d = length(vec2<f32>(0.5) - hu) / FRAC_1_SQRT_2;
                let w0 = max(1.0 - d, 0.0);
                let w = w0 * w0 * w0 * w0 * w0;
                if (w > 0.0) {
                    var col: vec3<f32>;
                    if (shift > 0.0) {
                        col = vec3<f32>(bloom_soft_at(hu + dir * shift).r, bloom_soft_at(hu).g, bloom_soft_at(hu - dir * shift).b);
                    } else {
                        col = bloom_soft_at(hu);
                    }
                    acc += max(col * e - vec3<f32>(thresh), vec3<f32>(0.0)) * (w * 0.65);
                }
            }
        }
    }
    return acc * (L.lens.x * FLARE_GAIN);
}

// A 32-bit integer hash (Chris Wellons' "lowbias32", public domain: https://nullprogram.com/blog/2018/07/31/).
fn hash32(v: u32) -> u32 {
    var x = v;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// The image (`fa`) at p (pixels, centres at integers), bilinear.
fn image_bilinear(p: vec2<f32>) -> vec3<f32> {
    let hi = vec2<i32>(i32(L.size.x) - 1, i32(L.size.y) - 1);
    let p0 = vec2<i32>(floor(p));
    let f = p - floor(p);
    let origin = vec2<i32>(0, i32(L.strip.x));
    let a = clamp(p0, vec2<i32>(0), hi) - origin;
    let b = clamp(p0 + 1, vec2<i32>(0), hi) - origin;
    let W = i32(L.size.x);
    return mix(mix(fa[a.y * W + a.x].rgb, fa[a.y * W + b.x].rgb, f.x), mix(fa[b.y * W + a.x].rgb, fa[b.y * W + b.x].rgb, f.x), f.y);
}

// The final pass: post.rs `finish`, step for step. Chromatic aberration (red and blue read from where the lens puts
// them: magnified / reduced about the centre), exposure, local exposure, bloom added, the cos^4 vignette, colour
// grading and the tone curve (the `lut` texture, live/targets.rs `tonemap_lut`: sRGB-encoded display values by the
// log2 of the exposed linear colour, trilinear), film grain, 8-bit output (BGRA in memory) into `out_px`.
@compute @workgroup_size(8, 8, 1)
fn post(@builtin(global_invocation_id) local_id: vec3<u32>) {
    // 仅缓冲地址是局部的。所有光学采样、暗角和颗粒仍使用全图坐标。
    let gid = local_id + vec3<u32>(0u, L.strip.y, 0u);
    let w = L.size.x;
    let h = L.size.y;
    if (gid.x >= w || gid.y >= L.strip.z) { return; }
    let i = local_id.y * w + gid.x;
    let mode = L.mode.x;
    // (The view modes that show a buffer as it is are `view_raw`'s picture.)
    if (mode == 1u || mode == 2u || mode == 5u) { return; }
    let e = exposure_scale();
    let centre = vec2<f32>(f32(w), f32(h)) * 0.5;
    let at = vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5 - centre;
    var c = fa[(gid.y - L.strip.x) * w + gid.x].rgb;
    if (L.post.x > 0.0) {
        let k = L.post.x * FRINGE;
        c = vec3<f32>(image_bilinear(centre + at * (1.0 - k) - 0.5).r, c.g, image_bilinear(centre + at * (1.0 + k) - 0.5).b);
    }
    c = finite_or_zero(max(c, vec3<f32>(0.0))) * e;
    if (L.misc.w > 0.5) {
        let glow = bloom_at(f32(gid.x), f32(gid.y));
        let floor_l = log2(0.18 / 4096.0);
        c *= local_exposure(max(log2(max(lum(c), 1e-30)), floor_l), f32(gid.x), f32(gid.y), e, glow.w);
        let g = glow.rgb * e;
        c += g;
        if (L.lens2.y > 0.0) {
            let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / vec2<f32>(f32(w), f32(h));
            let duv = (uv - 0.5) * max(L.lens2.z, 0.05) + 0.5;
            let dirt = textureSampleLevel(dirt_tex, dirt_samp, duv, 0.0).r;
            c += g * (dirt * L.lens2.y) * L.lens3.rgb;
        }
        if (L.lens.x > 0.0) {
            let sz = vec2<f32>(f32(w), f32(h));
            let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) / sz;
            c += lens_flare_at(uv, sz, e);
        }
    }
    if (L.bl2.w > 0.0) {
        // The bloom stages narrower than the pyramid's first level (post.rs `BloomPlan::fine`; at output sizes where
        // there are any): the pixel and its four neighbours, a fifth each (a kernel of variance 0.4 each way).
        var s = vec3<f32>(0.0);
        for (var k = 0; k < 5; k++) {
            let x = u32(clamp(i32(gid.x) + select(0, k * 2 - 1, k < 2), 0, i32(w) - 1));
            let y = u32(clamp(i32(gid.y) + select(0, k * 2 - 5, k > 1 && k < 4), 0, i32(h) - 1));
            let t = finite_or_zero(max(fa[(y - L.strip.x) * w + x].rgb, vec3<f32>(0.0)));
            s += t * bloom_share(lum(t) * e);
        }
        c += s * (0.2 * L.bl2.w * e);
    }
    let t = VIGNETTE_FIELD * L.misc.z * length(at) / length(centre);
    c /= (1.0 + t * t) * (1.0 + t * t);
    let n = f32(textureDimensions(lut).x);
    let u = clamp((log2(max(c, vec3<f32>(1e-9))) - LUT_LOG_MIN) / (LUT_LOG_MAX - LUT_LOG_MIN), vec3<f32>(0.0), vec3<f32>(1.0));
    var d = textureSampleLevel(lut, lut_samp, (u * (n - 1.0) + 0.5) / n, 0.0).rgb;
    if (L.post.y > 0.0) {
        // Film grain (post.rs `grain`): zero-mean, triangular, the same on the three channels, most in the mid-tones.
        let r = hash32(gid.x ^ hash32(gid.y ^ hash32(L.size.z)));
        let v = lum(d);
        d += min(L.post.y, 1.0) * GRAIN * (f32(r & 0xffffu) / 65536.0 + f32(r >> 16u) / 65536.0 - 1.0) * 4.0 * v * (1.0 - v);
    }
    let q = vec3<u32>(clamp(d, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5);
    out_px[i] = q.z | (q.y << 8u) | (q.x << 16u) | (255u << 24u); // BGRA in memory
}
