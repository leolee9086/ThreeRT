// ------------------------------------------------------------------------------------------------ diffuse, traced grid
// The diffuse irradiance (diffuse lighting / albedo) is accumulated (`dtemporal`) and filtered (`atrous*`) on the traced
// grid; `compose` remodulates it by each sample's own albedo.

// The previous frame's surface at its traced pixel (tx, ty) is this one (previous-view depth z, normal n; t = 0: sky).
fn same_surface(tx: i32, ty: i32, z: f32, n: vec3<f32>, t: f32) -> bool {
    return same_surface_n(tx, ty, z, n, t, 0.8);
}

// same_surface with the normals' least cosine `ncos`.
fn same_surface_n(tx: i32, ty: i32, z: f32, n: vec3<f32>, t: f32, ncos: f32) -> bool {
    let raw = gbuffer[last_half(u32(ty) * L.isz.z + u32(tx))];
    let depth = unpack2x16float(raw.y).x;
    if (t > 0.0) {
        if (depth <= 0.0 || abs(depth - z) >= 0.04 * z + 0.002) { return false; }
        return dot(oct_dec(raw.x), n) > ncos;
    }
    return depth == 0.0;
}

fn vec4_lane(v: vec4<f32>, idx: i32) -> f32 {
    if (idx == 0) { return v.x; }
    if (idx == 1) { return v.y; }
    if (idx == 2) { return v.z; }
    return v.w;
}

fn pow8_pos(x: f32) -> f32 {
    var p = x * x;
    p *= p;
    return p * p;
}

fn pow32_pos(x: f32) -> f32 {
    var p = x * x;
    p *= p;
    p *= p;
    p *= p;
    return p * p;
}

fn pow64_pos(x: f32) -> f32 {
    let p32 = pow32_pos(x);
    return p32 * p32;
}

// History length (frames) from which `dtemporal` reprojects the pixel's centre instead of its jittered sample.
const HIST_CENTRE: f32 = 16.0;
// Diffuse history length from which the firefly cut stops (dtemporal).
const FIREFLY_FRAMES: f32 = 16.0;
// The specular history's length from which it is resampled with the sharper kernel in motion (`catrom`).
const SPEC_CATROM_FROM: f32 = 8.0;

// The Catmull-Rom kernel's four weights along one axis, for the pixels at -1, 0, 1 and 2 of a position f past pixel 0.
fn catrom(f: f32) -> vec4<f32> {
    return vec4<f32>(f * (-0.5 + f * (1.0 - 0.5 * f)), 1.0 + f * f * (-2.5 + 1.5 * f), f * (0.5 + f * (2.0 - 1.5 * f)), f * f * (-0.5 + 0.5 * f));
}

// ---- The response of the histories: how long a pixel's history may be, and how it follows the lighting.
// (Written 2026-11; docs/RUNTIME.md "The temporal response of the live denoiser". Sources are named where a rule
// rests on one, and only texts that were opened for this work: Schied, Peters and Dachsbacher 2018, "Gradient
// Estimation for Real-Time Adaptive Temporal Filtering"; Karis 2014, "High-Quality Temporal Supersampling",
// SIGGRAPH Advances in Real-Time Rendering course slides; Stachowiak 2015, "Stochastic Screen-Space Reflections",
// same course, slides and notes; the NIST/SEMATECH e-Handbook of Statistical Methods, § 6.3.2.4, "EWMA Control
// Charts". The rest is this project's own.)
//
// Within the frame's bound (`L.misc.y`) a history's length is the pixel's own:
// - In motion. A history that moves over the grid is resampled bilinearly every frame, and each resampling blurs it
//   (Karis 2014, slide 47, "reprojection diffusion": reduce the feedback when reprojecting off the pixel). A
//   bilinear tap at a fraction f of a pixel is a two-point kernel of variance f (1 - f) pixels^2, so a history n
//   frames long has been blurred by about n times that; `moving_frames` bounds n so that the blur stays under a
//   variance budget, with f (1 - f) taken at the pixel's speed (its upper envelope beyond half a pixel a frame, so
//   the bound does not come and go with the fraction).
// - On animated shading: ANIM_FRAMES.
// - While the scene's lighting changes (`L.mode.z`), by a change chart per pixel, and a drift:
//   The renderer cannot re-trace last frame's path with last frame's random numbers, so the temporal gradient of
//   Schied et al. 2018 is not to be had; a difference of two independent one-sample estimates carries both their
//   variances (their § 3.2). What is to be had is each frame's sample against the pixel's own history. That is the
//   setting of a control chart: a stream of noisy readings whose mean may shift, watched by an exponentially
//   weighted moving average of the readings, which signals when it leaves a band of k of its own standard
//   deviations (NIST e-Handbook § 6.3.2.4, which credits the chart to Roberts 1959).
//   - The reading is not the sample but its share against the history, s / (s + h') per channel (`chart_share`): 0
//     for a dark sample, about a half for one at the history's level, towards 1 for one far above. A path-traced
//     sample is heavy-tailed (most are dark, a few carry the light), and a chart on the samples themselves reads
//     every run of dark ones as the light having gone. A share is bounded, so one sample moves the chart by a
//     bounded step however bright it is, and the chart counts how many samples changed sides, not by how much.
//   - Its residual is taken from the pixel's own running mean of that share (the level: about a half on a steadily
//     lit pixel, near 0 on one lit by rare bright samples), so every pixel's residual has mean 0 while its lighting
//     holds, whatever its surface, shadow edges or noise are. Residuals of different pixels can then be pooled.
//   - Pooled, because one pixel's few frames prove nothing: each frame the average is read from the pixel where
//     this one was and four at distance sqrt 5 around it (`chart_tap`), averaged, and this frame's residual added
//     with weight CHART_A. That recursion spreads over a few pixels' radius and CHART_A^-1 frames: about 250
//     residuals stand behind a pooled value, where one pixel's own average has 15 (the pooled value's deviation,
//     measured on white residuals: 0.063 of one residual's, CHART_SD; 0.073 without the pixel's own tap). The
//     pooled value is read before this frame's residual is added: the test lags a frame, and is on four times as
//     many samples.
//   - The band: CHART_K deviations of the pooled value, the residuals' own mean square pooled the same way standing
//     in for their variance (a bright sample is in the residual and in the mean square alike), and never less than
//     CHART_FLOOR. (K is 3.5 and not the handbook's usual 3: the residuals are not white. A bright sample raises
//     the history it is measured against, and the samples after it read low until it has faded.)
//   - The response is Schied et al.'s (eq. 15): the blend weight a becomes a + drop (1 - a), `drop` rising from 0 at
//     the band to 1 at 1 + CHART_GAIN^-1 bands (`chart_drop`). The history's length is what that weight leaves, so
//     the frames after it are plain accumulation from the shorter history. The level starts again with the history
//     (its weight is the history's, CHART_LEVEL frames at most), and a history of a frame or two is no level to
//     compare with: its residual counts by CHART_MATURE.
//   - In colour: the chart is kept per channel, and the largest channel's deviation decides. A red light switched
//     off next to a white one moves the red channel's share by far more than the luminance.
//   - The drift. A chart whose level follows the history sees a change and then gets used to it: under a light that
//     falls a little every frame (a dusk) the shares settle at a lower level, the residuals return to 0, and the
//     history trails the light by its whole length for as long as the fall lasts (the model: 2.4 times the light
//     after 170 frames of a fall of 2.6 % a frame under a bound of 24 frames; bench-window's tokyo-dusk under 48:
//     the city's diffuse light 3.5 times the held frame's). What does not get used to it is the plain relative
//     residual (l - h) / h of the luminance: its mean is 0 for a history that is the samples' mean, whatever their
//     distribution, and minus the lag for one that trails. It is pooled as the chart's average is, each pixel's
//     weighted by 1 / (1 + cv^2), cv its samples' own relative deviation (from the luminance moments; a pixel lit
//     by rare bright samples has a large one and counts for little, and its residual is bounded above by
//     DRIFT_CLIP besides, which is where a bounded mean of a skewed sample is biased: on such pixels the drift is
//     blind, and says so). The response is not to shorten the history but to move it: each frame the history (and
//     its moments) is scaled by 1 + DRIFT_GAIN x the pooled residual, less what the pixel's noise allows the
//     pooled value to be by chance (DRIFT_ALLOW of its deviations, DRIFT_ALLOW_UP above, where a sample's tail
//     is). A proportional correction on a pooled error: it takes the lag out and leaves the noise of a full
//     history, where a shorter history took the lag out by letting the noise in. The same factor goes to the
//     specular history of a rough surface (`stemporal`).
//   The constants are from a model of these rules on synthetic samples (tools/chart-model.py: a grid of pixels;
//   steady, exponential, one bright sample in 10 and in 100, a steady half with rare bright ones), then set on the
//   benches (docs/RUNTIME.md has the tables). In the model (frame bound 24), the mean of the histories over the
//   truth 2 / 4 / 8 / 16 frames after the light fell to 1/13: 7.6 / 1.00 / 1.00 / 1.00 on steady samples, 12.0 /
//   0.99 / 0.99 / 1.01 on exponential ones; halved: 1.90 / 1.48 / 1.01 / 1.00 and 1.92 / 1.80 / 1.20 / 1.04; under
//   a fall of 2.6 % a frame, after 170 frames: 1.13 and 1.28 (without the drift 2.41 and 2.21), a steady half with
//   one bright sample in 10: 1.49 (2.41), one bright sample in 10 alone: 2.25 (as without); with nothing changing
//   the histories kept 24.0 of 24 frames and their mean within 0.5 % on every kind but the last (1.8 % low), and
//   histories that started again (a surface uncovered) were 14 to 16 frames long after 16. What was tried and
//   dropped there: letting the chart's average give up the share it was acted on (the response stalled at partial
//   drops), a level that does not follow the history (false signals on exponential samples, 0.2 % of pixels a
//   frame), a level that counts a history's first share (every history that started again read its next frames as
//   the light having fallen: 1.3 frames long after 8), a floor of 0.025 (a steady pixel with rare bright samples
//   signalled on 1.4 % of pixels a frame), shortening the history by the drift instead of moving it (under a fall of
//   0.7 % a frame, steady samples: 1.10 of the light on 14 frames for 1.07 on 48), and a drift not weighted by the pixels' noise (it darkened pixels lit by
//   rare samples by a fifth).
//   The chart's and the drift's state lasts in `diffuse_fast` (per traced sample, eight bits each, rounded at
//   random so that a weight below a step still moves it in the mean: x the level's three channels and the drift; y
//   the residual average's three channels and the root of the mean square) and is kept up whether or not the
//   lighting changes, so that it is warm when it does. With `L.mode.z` 0 nothing responds: the history is the
//   plain mean of its frames.
// The specular history has the same chart on one channel (the mean of the three, `stemporal`), in `diffuse_mom`.z.

// The blur a moving history may have gathered, as a variance (previous traced pixels^2): diffuse irradiance (64
// frames at half a pixel a frame and faster), and the specular history (32 frames).
// The bound trades blur for noise, and which costs more depends on the scene and on how long the motion lasts; what
// a reflection needs in a move of the camera is not this bound but the parallax's (`stemporal`). Measured on the
// integrated tree, 2026-11-24, bench-ghosting --quick (Bistro night; excess dE over the settled frame: mid-turn,
// mid-strafe, half a second after turning back, after strafing back, 0.1 s after a stop), with the parallax bound
// as it is, for budgets of 8 and 8, 16 and 8, 16 and 16: 0.89 / 1.42 / 1.12 / 1.21 / 1.33, 0.87 / 1.39 / 1.13 /
// 1.22 / 1.31, 0.88 / 1.39 / 1.14 / 1.22 / 1.31 (the previous release: 0.85 / 1.60 / 1.13 / 1.25 / 1.34; these
// with rough surfaces still held to their neighbourhood in a move, which was then dropped for its cost: the last
// figure is 1.36 now). And
// bench-window's rooms-turn (768 lamps, a 24-frame turn out of a settled view) in the tree before it had specular
// light, dE to offline at the last moving frame for a diffuse budget of 4 / 8 / none: 2.23 / 2.12 / 1.99: a turn
// that short gathers little blur, and a history cut for it is that much noisier for seconds. (Not 4 for another
// reason too: its 16 frames are FIREFLY_FRAMES and HIST_CENTRE, and a history held at exactly their threshold
// falls to either side of it by rounding.)
const MOVE_BLUR: f32 = 16.0;
const SPEC_MOVE_BLUR: f32 = 8.0;
// Frames of history on animated shading.
const ANIM_FRAMES: f32 = 4.0;
// The change chart. CHART_A: the weight of a frame's residual in the pooled average. CHART_SD: the pooled average's
// standard deviation, in deviations of one residual (see above). CHART_K: the band, in deviations. CHART_FLOOR: the
// least deviation of the pooled share that counts. CHART_GAIN: `drop` per band beyond the band. CHART_MATURE: the
// history length from which a pixel's residual counts in full (a history of a frame or two is no level to compare
// with). CHART_LEVEL: the frames the level averages over at most. CHART_CHANNEL: the share of the history's
// luminance added to each channel's own level in the share's denominator, so that a channel the light has next to
// none of does not read its own noise as change. CHART_DARK: the light (display units at the current exposure)
// below which a change is none.
const CHART_A: f32 = 0.125;
const CHART_SD: f32 = 0.063;
const CHART_K: f32 = 3.5;
const CHART_FLOOR: f32 = 0.04;
const CHART_GAIN: f32 = 2.0;
const CHART_MATURE: f32 = 4.0;
const CHART_LEVEL: f32 = 32.0;
const CHART_CHANNEL: f32 = 0.25;
const CHART_DARK: f32 = 1.0e-3;
// The drift. DRIFT_GAIN: the share of the pooled relative residual taken out of the history a frame. DRIFT_ALLOW,
// DRIFT_ALLOW_UP: what of it is the noise's, in deviations of the pooled value, below and above (a sample's
// distribution has its tail above). DRIFT_CLIP: the most a sample's relative residual counts for.
const DRIFT_GAIN: f32 = 0.25;
const DRIFT_ALLOW: f32 = 2.0;
const DRIFT_ALLOW_UP: f32 = 4.0;
const DRIFT_CLIP: f32 = 7.0;

// The most frames a history moving `speed` pixels a frame over its grid may hold for its blur to stay under `blur`.
fn moving_frames(speed: f32, blur: f32) -> f32 {
    let f = min(speed, 0.5);
    return blur / max(f * (1.0 - f), 1.0e-6);
}

// The four pixels the chart's average is pooled from, around where the pixel was: a quarter turn apart at distance
// sqrt 5, mirrored every other frame (the recursion's reach is then the same along both diagonals).
fn chart_tap(k: i32) -> vec2<i32> {
    var o = vec2<i32>(-2, -1);
    if (k == 1) { o = vec2<i32>(1, -2); }
    if (k == 2) { o = vec2<i32>(2, 1); }
    if (k == 3) { o = vec2<i32>(-1, 2); }
    if ((L.size.z & 1u) == 1u) { o.x = -o.x; }
    return o;
}

// A sample's share against the history h (`level`: the history's own, luminance or mean), per channel.
fn chart_share(s: vec3<f32>, h: vec3<f32>, level: f32) -> vec3<f32> {
    return s / (s + h + vec3<f32>(CHART_CHANNEL * level + CHART_DARK / max(exposure_scale(), 1.0e-8)));
}

// The weight of this frame's share in the level, the history `frames` long with it: the level is the mean of the
// shares since the history started, but for the first (a share against no history is 1 whatever the light: counted,
// every history that started again read its next frames as the light having fallen, and started again: in the
// model 14 to 23 % of such pixels signalled a frame and their histories were 1.3 frames long after 8).
fn chart_level_weight(frames: f32) -> f32 {
    return 1.0 / clamp(frames - 1.0, 1.0, CHART_LEVEL);
}

fn chart_mature(frames: f32) -> f32 {
    return clamp((frames - 1.0) / (CHART_MATURE - 1.0), 0.0, 1.0);
}

// The share of the history a pooled residual average `dev` (its size) takes, `spread` the pooled mean square: none
// within the band, all of it from 1 + 1 / CHART_GAIN bands on.
fn chart_drop(dev: f32, spread: f32) -> f32 {
    return clamp((dev / max(CHART_K * CHART_SD * sqrt(max(spread, 0.0)), CHART_FLOOR) - 1.0) * CHART_GAIN, 0.0, 1.0);
}

// Three numbers in 0 .. 1 for sample q this frame, to round the chart's level at random.
fn chart_dither(q: u32) -> vec3<f32> {
    let k = reconstruction_phase(q);
    return vec3<f32>(f32((k * 3u) >> 8u), f32((k * 5u + 0x9e3779b9u) >> 8u), f32((k * 7u + 0x3c6ef372u) >> 8u)) / 16777216.0;
}

// The rank test follows the idea in RELAX AntiFirefly. Our history contains irradiance
// without albedo, so compare reprojected depth and normals. Keep the centre chromaticity
// and require temporal evidence of an outlier before compressing the bright tail.
// Only read the completed half of the history, including in the fused temporal pass.
fn supported_irradiance(centre: vec2<i32>, z: f32, n: vec3<f32>, colour: vec3<f32>, variance: f32) -> vec3<f32> {
    let y = lum(colour);
    if (variance <= 0.0625 * y * y) { return colour; }
    let size = vec2<i32>(L.isz.zw);
    var support = 0.0;
    var neighbours = vec3<f32>(0.0);
    var taps = 0u;
    var aligned = 0u;
    for (var j = -1; j <= 1; j++) {
        for (var i = -1; i <= 1; i++) {
            let p = centre + vec2<i32>(i, j);
            if ((i == 0 && j == 0) || any(p < vec2<i32>(0)) || any(p >= size)) { continue; }
            if (!same_surface_n(p.x, p.y, z, n, z, 0.5)) { continue; }
            let h = diffuse_hist[last_half(u32(p.y * size.x + p.x))];
            if (h.w < select(4.0, 1.0, L.lt.z != 0u)) { continue; }
            neighbours += h.rgb;
            if (same_surface_n(p.x, p.y, z, n, z, 0.95)) { aligned++; }
            support = max(support, lum(h.rgb));
            taps++;
        }
    }
    // A coplanar neighbourhood does not certify an isolated path. One such
    // sample can dominate the mean for many frames and then get spread over
    // a whole wavelet footprint. Only restrict the *display* estimate; as
    // independent hits accumulate their relative error falls and it recovers.
    if (taps < 3u || y <= support) { return colour; }
    let error = sqrt(variance);
    if (L.lt.z != 0u) {
        // Leave ordinary fluctuations (including sparse emitter sampling)
        // alone. Reject a tail only with evidence in both time and space.
        if (support <= 0.0 || y <= 6.0 * support) { return colour; }
        let isolated = smoothstep(6.0, 24.0, y / support);
        let rare = smoothstep(0.82, 0.96, error / y);
        return mix(colour, neighbours / f32(taps), isolated * rare);
    }
    if (aligned >= 6u) { return colour; }
    let outlier_weight = smoothstep(0.25, 0.65, error / y);
    let excess = y - support;
    let removed = min(error, excess) * outlier_weight;
    return colour * (1.0 - removed / y);
}

// 旧控制图跟踪过去的变化。发光几何移动时，再看这一帧同表面邻居相对各自历史的
// 漫反射亮度变化。中心样本不参与自己的权重选择，避免偏爱亮噪点。只传变化比例，
// 不把邻居的颜色混入中心；罕见光路连续几次未命中时，旧矩估计的噪声仍然有效。
struct EmitterResponse {
    gain: f32,   // 对应同方向的连续渐变，先修正旧历史的亮度。
    drop: f32,   // 有显著跳变时，仍要减少旧样本的权重。
}
fn emitter_response(pixel: vec2<i32>, prev: vec2<i32>, n: vec3<f32>, t: f32, z: f32) -> EmitterResponse {
    var count = 0.0;
    var total = 0.0;
    var squares = 0.0;
    var noise = 0.0;
    var previous = 0.0;
    let inv_spp = 1.0 / max(L.misc2.w, 1.0);
    let ceiling = sample_clamp();
    let floor_l = CHART_DARK / max(exposure_scale(), 1.0e-8);
    // 两个稀疏环，避免全取高度相关的近邻；运动边界两侧的点不能互相投票。
    for (var k = 0; k < 16; k++) {
        let ray = k & 7;
        let tap = ray + select(0, 1, ray >= 4);
        let offset = vec2<i32>(tap % 3 - 1, tap / 3 - 1) * select(1, 3, k >= 8);
        let c = pixel + offset;
        let p = prev + offset;
        if (any(c < vec2<i32>(0)) || any(c >= vec2<i32>(L.isz.xy)) ||
            any(p < vec2<i32>(0)) || any(p >= vec2<i32>(L.isz.zw))) { continue; }
        let j = u32(c.y) * L.isz.x + u32(c.x);
        let v = sample_px[j].color;
        if (v.w <= 0.0 || abs(v.w - t) >= 0.04 * t + 0.002 || dot(sample_px[j].normal.xyz, n) < 0.8) { continue; }
        if (!same_surface(p.x, p.y, z, n, t)) { continue; }
        let i = last_half(u32(p.y) * L.isz.z + u32(p.x));
        let old = diffuse_mom[i];
        if (old.w <= 0.0 || non_finite(v.rgb)) { continue; }
        // 与中心相同的单帧上限、样本数和反照率去调制。
        let raw = v.rgb * inv_spp;
        let limited = raw * min(1.0, ceiling / max(lum(raw), 1.0e-8));
        let irradiance = limited / max(sample_px[j].albedo.rgb, vec3<f32>(0.02));
        let now = max(lum(irradiance), 0.0);
        let delta = now - old.x;
        total += delta;
        squares += delta * delta;
        noise += max(old.y - old.x * old.x, 0.0);
        previous += old.x + floor_l;
        count += 1.0;
    }
    if (count < 6.0) { return EmitterResponse(1.0, 0.0); }
    let scatter = max((squares * count - total * total) / (count - 1.0), 0.0);
    let sigma = sqrt(max(scatter, noise));
    // 用总和的标准误检验同向变化，单个离群点的比值至多约为 1。
    // 与当前/过去两侧较亮者比较，升亮和降亮共用同一尺度。
    let scale = previous + max(total, 0.0);
    let change = abs(total) / scale;
    let evidence = smoothstep(1.25, 2.75, abs(total) / max(sigma, 0.02 * scale));
    let gain = 1.0 + clamp(total / previous, -0.5, 1.0) * evidence * smoothstep(0.035, 0.12, change);
    return EmitterResponse(gain, evidence * smoothstep(0.10, 0.35, change));
}

// Diffuse temporal accumulation on the traced grid: the sample's irradiance (diffuse lighting / albedo) blended into
// the previous traced grid's history at its reprojected position (motion vectors for moving objects), with its
// moments (variance for the denoiser, firefly and change tests). Writes the denoiser input (fb, traced grid).
@compute @workgroup_size(8, 8, 1)
fn dtemporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let iw = L.isz.x;
    let ih = L.isz.y;
    if (gid.x >= iw || gid.y >= ih) { return; }
    let q = gid.y * iw + gid.x;
    let c0 = sample_px[q].color;
    let a0 = sample_px[q].albedo;
    let t = c0.w;
    let n = normalize(sample_px[q].normal.xyz + vec3<f32>(1e-6));
    let anim = a0.w > 1.5 || (a0.w > 1.1 && camera_moves());
    let sp = sample_pos(i32(gid.x), i32(gid.y));
    let dir = ray_dir(L.cur, sp.x, sp.y);
    let p = select(L.cur.pos.xyz + dir * 1.0e6, L.cur.pos.xyz + dir * t, t > 0.0);
    var d_raw = c0.rgb / max(L.misc2.w, 1.0);
    if (non_finite(d_raw)) { d_raw = vec3<f32>(0.0); }
    let cl_d = sample_clamp();
    let ld_raw = lum(d_raw);
    if (ld_raw > cl_d) { d_raw *= cl_d / ld_raw; }
    var irr = d_raw / max(a0.rgb, vec3<f32>(0.02));
    var l = lum(irr);
    var hd = vec4<f32>(0.0);
    var hm = vec4<f32>(0.0);
    // (For the response below: how far the pixel's centre moved over the previous traced grid this frame, in its
    // pixels; the history tap that counts most, -1: none; and the previous grid's pixel the history was read around.)
    var speed = 0.0;
    var prev_z = 0.0;
    var near_tap = -1;
    var around = vec2<i32>(0);
    let ps = vec2<i32>(L.isz.zw);
    if (L.size.w == 0u && ps.x > 0) {
        let mv = motion_in[q];
        let pp = prev_pixel(p + select(vec3<f32>(0.0), mv.xyz, mv.w > 0.5 && t > 0.0));
        if (pp.z > 0.0) {
            prev_z = pp.z;
            // Where the jittered sample itself was: resampled bilinearly at a random sub-pixel offset every frame, a
            // blur that denoises a young history but grows with it (light bled from lit surfaces into the shadow next
            // to them, and the steep glow of a small lamp on a wall flattened: Bistro's lantern-lit facade 31 m away
            // read 0.46 of the offline radiance; Bistro / Zero Day ΔE rose from 64 to 256 frames). From HIST_CENTRE
            // frames on, the history is fetched where this pixel's centre was (moved by the sample's motion).
            let osz = vec2<f32>(f32(L.size.x), f32(L.size.y));
            let still = !camera_moves() && !(mv.w > 0.5 && t > 0.0) && all(ps == vec2<i32>(L.isz.xy));
            // 固定相机的重投影是恒等。不要让近景的世界坐标舍入、窗口原点或行跨度改变历史权重。
            let grid = vec2<f32>(gid.xy);
            var tc = (pp.xy + 0.5) * vec2<f32>(ps) / osz - 0.5;
            let centre = (vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5) * osz / vec2<f32>(L.isz.xy) - 0.5;
            let tcc = select((centre + pp.xy - (sp - 0.5) + 0.5) * vec2<f32>(ps) / osz - 0.5, grid, still);
            let jc = clamp(vec2<i32>(round(tcc)), vec2<i32>(0), ps - 1);
            // Holding still the centre lands on one history pixel exactly, whose stored normal is another jittered
            // sample's: on normal-mapped stones and facade detail it often missed 0.8 and the history restarted
            // (Bistro's street and facades at 256 frames held 8-30). The centre fetch takes 0.5 (depth unchanged).
            // A fixed sensor samples its own pixel every frame. Mixing a rare
            // path into adjacent histories also breaks its variance estimate.
            let centred = (still && L.lt.z != 0u) || diffuse_hist[last_half(u32(jc.y * ps.x + jc.x))].w >= HIST_CENTRE;
            if (centred) { tc = tcc; }
            if (!still) { speed = length(tcc - grid); }
            // Static history weights depend on jitter alone, never the size of
            // an integer pixel coordinate (or which power of two it straddles).
            let rel = select(L.jit.xy - 0.5, vec2<f32>(0.0), centred);
            let base = select(vec2<i32>(floor(tc)), vec2<i32>(gid.xy) + vec2<i32>(floor(rel)), still);
            around = select(vec2<i32>(round(tc)), vec2<i32>(gid.xy) + vec2<i32>(round(rel)), still);
            let x0 = base.x;
            let y0 = base.y;
            let f = select(fract(tc), fract(rel), still);
            var wsum = 0.0;
            var most = 0.0;
            for (var k = 0; k < 4; k++) {
                let tx = x0 + (k & 1);
                let ty = y0 + (k >> 1u);
                if (tx < 0 || ty < 0 || tx >= ps.x || ty >= ps.y || !same_surface_n(tx, ty, pp.z, n, t, select(0.8, 0.5, centred))) { continue; }
                let bw = select(1.0 - f.x, f.x, (k & 1) == 1) * select(1.0 - f.y, f.y, (k >> 1u) == 1);
                let j = u32(ty * ps.x + tx);
                hd += diffuse_hist[last_half(j)] * bw;
                hm += diffuse_mom[last_half(j)] * bw;
                wsum += bw;
                if (bw > most) {
                    most = bw;
                    near_tap = i32(j);
                }
            }
            if (wsum > 1e-3) {
                hd /= wsum;
                hm /= wsum;
            } else {
                hd = vec4<f32>(0.0);
                hm = vec4<f32>(0.0);
            }
            // In motion a bilinear tap blurs the history a little every frame. A history old enough to be fetched at
            // its centre, whose 4 x 4 pixels around (less the corners) all show this surface, is resampled with the
            // Catmull-Rom kernel instead and held within the range of the four pixels around the position (the
            // kernel's negative lobes ring at a steep edge). Its length and its moments stay the bilinear ones.
            if (centred && speed > 0.0 && wsum > 0.999 && hd.w > 0.0) {
                let wx = catrom(f.x);
                let wy = catrom(f.y);
                var whole = true;
                var cs = vec3<f32>(0.0);
                var cw = 0.0;
                var lo = vec3<f32>(1.0e30);
                var hi = vec3<f32>(-1.0e30);
                for (var k = 0; k < 16; k++) {
                    let i = k % 4;
                    let j = k / 4;
                    if (!whole || ((i == 0 || i == 3) && (j == 0 || j == 3))) { continue; }
                    let tx = x0 + i - 1;
                    let ty = y0 + j - 1;
                    if (tx < 0 || ty < 0 || tx >= ps.x || ty >= ps.y || !same_surface_n(tx, ty, pp.z, n, t, 0.5)) { whole = false; continue; }
                    let v = diffuse_hist[last_half(u32(ty * ps.x + tx))].rgb;
                    let w_ij = vec4_lane(wx, i) * vec4_lane(wy, j);
                    cs += v * w_ij;
                    cw += w_ij;
                    if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                        lo = min(lo, v);
                        hi = max(hi, v);
                    }
                }
                if (whole && cw > 0.5) { hd = vec4<f32>(clamp(cs / cw, lo, hi), hd.w); }
            }
            if (non_finite(hd.rgb) || non_finite(hm.xyz)) {
                hd = vec4<f32>(0.0);
                hm = vec4<f32>(0.0);
            }
            if (hd.w <= 0.0) { near_tap = -1; }
        }
    }
    // ---- How long this pixel's history may be, and how it follows a change of the lighting ("The response of the
    // histories" above).
    // The change chart's state where this pixel was: its level at the history tap that counts most, the pooled
    // residual and its mean square from that tap and four pixels around (`chart_tap`).
    var level = vec3<f32>(0.0);
    var pooled = vec3<f32>(0.0);
    var spread = 0.0;
    var drift = 0.0;
    if (near_tap >= 0) {
        let own = diffuse_fast[last_half(u32(near_tap))];
        let l0 = unpack4x8snorm(own.x);
        level = l0.xyz * (127.0 / 255.0) + 0.5;
        drift = l0.w;
        let e0 = unpack4x8snorm(own.y);
        pooled = e0.xyz;
        spread = e0.w * e0.w;
        var taps = 1.0;
        for (var k = 0; k < 4; k++) {
            let c = around + chart_tap(k);
            if (c.x < 0 || c.y < 0 || c.x >= ps.x || c.y >= ps.y) { continue; }
            let tap = diffuse_fast[last_half(u32(c.y * ps.x + c.x))];
            let e = unpack4x8snorm(tap.y);
            pooled += e.xyz;
            spread += e.w * e.w;
            drift += unpack4x8snorm(tap.x).w;
            taps += 1.0;
        }
        pooled /= max(taps, 1.0);
        spread /= max(taps, 1.0);
        drift *= 0.5 / max(taps, 1.0);
    }
    // The drift ("The response of the histories"): what the pooled relative residual says the history is off by,
    // less what the pixel's own noise allows it to be, taken out of the history at DRIFT_GAIN a frame. The
    // luminance moments go with it.
    let cv2 = max(hm.y / max(hm.x * hm.x, 1.0e-12) - 1.0, 0.0);
    let trust = 1.0 / (1.0 + cv2);
    var drifted = 1.0;
    var emitter = EmitterResponse(1.0, 0.0);
    if (L.mode.z != 0u && !anim) {
        let allow = select(DRIFT_ALLOW, DRIFT_ALLOW_UP, drift > 0.0) * CHART_SD * trust * sqrt(cv2);
        drifted = 1.0 + DRIFT_GAIN * sign(drift) * max(abs(drift) - allow, 0.0) / max(trust, 0.5);
        // 仅当中心的重投影能代表相邻像素时使用同一位移；其余交给原运动路径。
        if ((L.mode.z & 2u) != 0u && near_tap >= 0 && t > 0.0 && speed < 0.5 && all(L.isz.xy == L.isz.zw)) {
            emitter = emitter_response(vec2<i32>(gid.xy), around, n, t, prev_z);
            // 两个估计都相对于同一历史，不能连乘。
            if (emitter.gain != 1.0) { drifted = emitter.gain; }
        }
        hd = vec4<f32>(hd.rgb * drifted, hd.w);
        hm = vec4<f32>(hm.x * drifted, hm.y * drifted * drifted, hm.z, hm.w);
    }
    let cap = min(select(L.misc.y, min(L.misc.y, ANIM_FRAMES), anim), moving_frames(speed, MOVE_BLUR));
    var m1 = hm.x;
    var m2 = hm.y;
    let sd = sqrt(max(m2 - m1 * m1, 0.0));
    if (L.lt.z == 0u && hd.w >= 4.0 && hd.w < FIREFLY_FRAMES) {
        // Firefly, while the history is young (after a disocclusion or a lighting change): a sample moves the pixel by
        // (l - mean) / frames; cut only what would show as a sparkle (more than half the mean above it). Not from
        // FIREFLY_FRAMES on: histories are capped while the view moves or the lighting changes, so a cut tied to the frame count
        // kept clipping the rare bright samples of small strong lights for good. Bistro crowd at 10 s, held: diffuse
        // 0.70 of our offline render with it, 0.82 without; moving ΔE 15.3 -> 12.9.
        let hi = m1 + 4.0 * sd + 0.5 * m1 * hd.w + 1e-4;
        if (l > hi) { irr *= hi / l; l = hi; }
    }
    // This frame's sample against the history, per channel, as a share (`chart_share`), and its residual from the
    // level: by how much more or less of the light the sample holds than this pixel's samples usually do.
    let hist = max(hd.rgb, vec3<f32>(0.0));
    let hist_l = lum(hist);
    let share = chart_share(max(irr, vec3<f32>(0.0)), hist, hist_l);
    let res = (share - level) * chart_mature(hd.w);
    // (The relative residual, for the drift: bounded above, weighted by how far the pixel's samples can be trusted.)
    let rel = clamp((l - hist_l) / (hist_l + CHART_DARK / max(exposure_scale(), 1.0e-8)), -1.0, DRIFT_CLIP) * chart_mature(hd.w) * trust;
    // The response: only while the scene's lighting changes, and not on animated shading (a few frames already).
    var drop = 0.0;
    if (L.mode.z != 0u && !anim) { drop = chart_drop(max(max(abs(pooled.x), abs(pooled.y)), abs(pooled.z)), spread); }
    drop = max(drop, emitter.drop);
    // (Schied et al. 2018, eq. 15: the blend weight is the plain one, moved towards 1 by the share of the history the
    // change takes.)
    let plain = 1.0 / max(min(hd.w + 1.0, cap), 1.0);
    let a = plain + drop * (1.0 - plain);
    let count = 1.0 / a;
    // (z: the drift's factor this frame, for `stemporal`, which then puts its own chart there.)
    let mom = vec4<f32>(mix(m1, l, a), mix(m2, l * l, a), drifted, 1.0e-30);
    let d = mix(hd.rgb, irr, a);
    diffuse_hist[this_half(q)] = vec4<f32>(d, count);
    diffuse_mom[this_half(q)] = mom;
    // The chart's state: the level follows the history (it starts again with it); the pooled averages take this
    // frame's residual. (None on animated shading or the sky.)
    let level_now = mix(level, share, chart_level_weight(count));
    var e_now = vec4<f32>(0.0);
    var drift_now = 0.0;
    if (!anim && t > 0.0) {
        e_now = vec4<f32>(mix(pooled, res, CHART_A), sqrt(mix(spread, max(max(res.x * res.x, res.y * res.y), res.z * res.z), CHART_A)));
        // (Less what a signal of the chart has just acted on: the history it leaves is of this frame, and a drift
        // read before it would be taken out again, an overshoot of a few per cent after a lamp came on.)
        drift_now = clamp(mix(drift, rel, CHART_A), -0.5, 0.5) * (1.0 - drop);
    }
    // (Eight bits each, rounded at random: the level about a half, the drift doubled.)
    let dither = (vec4<f32>(chart_dither(q), fract(chart_dither(q).x * 7.0 + 0.37)) - 0.5) / 127.0;
    diffuse_fast[this_half(q)] = vec2<u32>(pack4x8snorm(vec4<f32>((level_now - 0.5) * (255.0 / 127.0), 2.0 * drift_now) + dither), pack4x8snorm(e_now));
    // Denoiser input; w = variance of the accumulated mean luminance (its noise estimate).
    let variance = max(mom.y - mom.x * mom.x, 0.0) / max(count, 1.0);
    var filtered = max(d, vec3<f32>(0.0));
    if (near_tap >= 0 && t > 0.0 && count >= select(4.0, 2.0, L.lt.z != 0u) && !anim) {
        filtered = supported_irradiance(around, prev_z, n, filtered, variance);
    }
    // Do not pass an isolated path’s original variance to the range gate
    // after replacing its radiance. The next iteration must see matching units.
    let carried = select(variance, min(variance, lum(filtered) * lum(filtered)), L.lt.z != 0u);
    fb[q] = vec4<f32>(filtered, carried);
}

// A traced sample's surface (`dtemporal` copies it to sb): normal, first-hit distance (0 = sky).
fn traced_surface(q: u32) -> vec4<f32> {
    let v = sb[q];
    return vec4<f32>(v.xyz, abs(v.w));
}

// ------------------------------------------------------------------------------------------------ denoise

// Diffuse: edge-avoiding a-trous on demodulated irradiance, luminance edge-stop scaled by the pixel's temporal
// standard deviation (SVGF). Stage 0 reads the temporal output; odd stages read fa / write fb, even stages read fb /
// write fa. The last stage adds the denoised specular and the directly seen emission back (result in fa).
fn read_stage(stage: u32, q: u32) -> vec4<f32> {
    if (stage == 0u) { return fb[q]; }
    if ((stage & 1u) == 1u) { return fa[q]; }
    return fb[q];
}

fn write_stage(stage: u32, i: u32, v: vec4<f32>) {
    if ((stage & 1u) == 1u) { fb[i] = v; } else { fa[i] = v; }
}


// max_noise is relative to luminance. Beyond max_count only noisy intermediate
// scales can still run. The widest pass remains limited to very short histories.
fn atrous_w1d(ad: i32) -> f32 {
    if (ad == 0) { return 0.375; }
    if (ad == 1) { return 0.25; }
    return 0.0625;
}

fn atrous_gated(gid: vec3<u32>, stage: u32, step: i32, max_noise: f32, max_count: f32) {
    let w = L.isz.x;
    let h = L.isz.y;
    if (stage < 2u && (gid.x >= w || gid.y >= h)) { return; }
    let in_bounds = gid.x < w && gid.y < h;
    var i = 0u;
    var c = vec4<f32>(0.0);
    var count = 0.0;
    var li = 0.0;
    var need = false;
    if (in_bounds) {
        i = gid.y * w + gid.x;
        c = read_stage(stage, i);
        count = diffuse_hist[this_half(i)].w;
        // Large history counts are not a convergence test for rare paths. Let the
        // estimated noise of the preceding scale reopen intermediate wavelets.
        li = lum(c.rgb);
        let noisy = (stage == 2u || stage == 3u) && c.w > 0.0025 * max(1.0e-8, li * li);
        if (count < max_count || noisy) {
            let strength = L.misc2.x / sqrt(max(count, 1.0));
            if (strength >= 0.02) {
                // A pixel that has only seen black rays so far also has zero
                // measured variance. It needs local evidence, not a permanent
                // early-out. Sky and animated shading keep their own rules.
                let unresolved = L.lt.z != 0u && stage <= 1u && li <= 1.0e-8 && sb[i].w > 0.0;
                if (unresolved || count < 4.0 || sqrt(max(c.w, 0.0)) > max_noise * max(li, 1e-4)) {
                    need = sb[i].w >= 0.0;
                }
            }
        }
    }
    /* @sg-begin
    if (stage >= 2u && subgroupAll(!need)) {
        if (in_bounds) { write_stage(stage, i, c); }
        return;
    }
    @sg-end */
    if (!in_bounds) { return; }
    if (!need) { write_stage(stage, i, c); return; }
    let irr = c.rgb;
    let g = traced_surface(i);
    var lmean = 0.0;
    var vmean = 0.0;
    var nmean = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let qx = i32(gid.x) + dx * step;
            let qy = i32(gid.y) + dy * step;
            if (qx < 0 || qy < 0 || qx >= i32(w) || qy >= i32(h)) { continue; }
            let cq = read_stage(stage, u32(qy) * w + u32(qx));
            lmean += lum(cq.rgb);
            vmean += max(cq.w, 0.0);
            nmean += 1.0;
        }
    }
    lmean = max(lmean / max(nmean, 1.0), 0.0);
    vmean /= max(nmean, 1.0);
    var sd = sqrt(max(max(c.w, 0.0), vmean));
    if (count < 4.0) { sd = max(sd, lmean); }
    let inv_z = 1.0 / (0.02 * g.w + 0.01);
    let inv_l = 1.0 / (4.0 * sd + 0.1 * lmean + 1e-4);
    let skip_lum = stage == 0u && count < 4.0;
    // sb stores ray distance, not view depth. The screen differential of
    // normalize(plane) projected onto the normal predicts how much distance
    // varies along a tilted plane (floor, ceiling). Keep a separate depth guard.
    let fixed = L.lt.z != 0u;
    let screen = traced_centre(gid.xy);
    let plane = film_plane(L.cur, screen);
    let inv_len = inverseSqrt(dot(plane, plane));
    let ray = plane * inv_len;
    let facing = dot(g.xyz, ray);
    let tangent = g.xyz - ray * facing;
    let slope = vec2<f32>(dot(tangent, L.cur.right.xyz) * L.cur.fwd.w, -dot(tangent, L.cur.up.xyz))
        * (2.0 * L.cur.pos.w * inv_len * f32(step)) / vec2<f32>(L.film.zw);
    let inv_plane = 1.0 / max(g.w * (0.004 + 0.0006 * f32(step)), 0.0001);
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    var variance_sum = 0.0;
    var sigma_sum = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        let qy = i32(gid.y) + dy * step;
        if (qy < 0 || qy >= i32(h)) { continue; }
        let wy = atrous_w1d(abs(dy));
        for (var dx = -2; dx <= 2; dx++) {
            let qx = i32(gid.x) + dx * step;
            if (qx < 0 || qx >= i32(w)) { continue; }
            let q = u32(qy) * w + u32(qx);
            let gq = traced_surface(q);
            let tap = read_stage(stage, q);
            let iq = tap.rgb;
            var wt = atrous_w1d(abs(dx)) * wy * pow32_pos(max(dot(g.xyz, gq.xyz), 0.0));
            if ((g.w == 0.0) != (gq.w == 0.0)) { wt = 0.0; }
            let depth_delta = gq.w - g.w;
            let dz = abs(depth_delta) * inv_z;
            let residual = abs(depth_delta * facing + gq.w * dot(slope, vec2<f32>(f32(dx), f32(dy))));
            let distance = select(dz, residual * inv_plane + max(dz - 3.0, 0.0), fixed);
            var range = 0.0;
            if (!skip_lum) {
                let edge = min(inv_l, inverseSqrt(max(16.0 * tap.w, 1.0e-12)));
                range = abs(lum(iq) - li) * edge;
            }
            wt *= exp(-distance - range);
            sum += iq * wt;
            wsum += wt;
            variance_sum += wt * wt * max(tap.w, 0.0);
            sigma_sum += wt * sqrt(max(tap.w, 0.0));
        }
    }
    var outv = select(irr, sum / wsum, wsum > 1e-6);
    if (non_finite(outv)) { outv = max(c.rgb, vec3<f32>(0.0)); }
    // Carry local uncertainty along with the estimate. Fade out the extra scales
    // continuously so isolated high-variance pixels do not reveal a grid of hard cuts.
    if (count >= max_count) {
        let amount = smoothstep(0.05, 0.14, sqrt(max(c.w, 0.0)) / max(li, 1e-4));
        outv = mix(irr, outv, amount);
    }
    // Independent weighted estimates give sum(w² var)/sum(w)². Neighbouring
    // kernels overlap, especially at large strides: retain a fraction of the
    // fully correlated upper bound. Never report a gain for an isolated tap.
    var next_var = select(c.w, max(c.w, vmean), stage <= 1u) * 0.5;
    if (fixed && wsum > 1.0e-6) {
        let corr = select(0.30, 0.60, stage >= 2u);
        let pooled_var = mix(variance_sum, sigma_sum * sigma_sum, corr) / (wsum * wsum);
        let amount = select(1.0, smoothstep(0.05, 0.14, sqrt(max(c.w, 0.0)) / max(li, 1e-4)), count >= max_count);
        next_var = mix(c.w, pooled_var, amount);
    }
    write_stage(stage, i, vec4<f32>(outv, next_var));
}

// Keep the short-history budgets. For a mature estimate, scales 2 and 3 fade back in
// above 5% estimated relative noise; scale 4 stays off to preserve stable detail.
@compute @workgroup_size(8, 8, 1) fn atrous0(@builtin(global_invocation_id) gid: vec3<u32>) { atrous_gated(gid, 0u, 1, 0.004, 1.0e9); }
@compute @workgroup_size(8, 8, 1) fn atrous1(@builtin(global_invocation_id) gid: vec3<u32>) { atrous_gated(gid, 1u, 2, 0.008, 1.0e9); }
@compute @workgroup_size(8, 8, 1) fn atrous2(@builtin(global_invocation_id) gid: vec3<u32>) { atrous_gated(gid, 2u, 4, 0.02, 32.0); }
@compute @workgroup_size(8, 8, 1) fn atrous3(@builtin(global_invocation_id) gid: vec3<u32>) { atrous_gated(gid, 3u, 8, 0.05, 8.0); }
@compute @workgroup_size(8, 8, 1) fn atrous4(@builtin(global_invocation_id) gid: vec3<u32>) { atrous_gated(gid, 4u, 16, 0.05, 8.0); }

// ------------------------------------------------------------------------------------------------ render resolution
// Everything noisy is accumulated and filtered on the traced grid (the render resolution), composed there into one
// colour, and one temporal upscaler takes that to the output grid (`upscale`): the structure of UE's TSR after Lumen
// and of the vendor upscalers after a denoiser. `gbuffer` is the traced grid's g-buffer.

// Specular history at previous-frame position pp (prev_pixel: output pixels, view depth) on the previous traced grid:
// bilinear over the taps that show this surface; `virt`: through a reflection (the reflecting surface's normal and
// roughness must match, not its depth).
fn spec_tap(tx: i32, ty: i32, pz: f32, n: vec3<f32>, t: f32, rough: f32, virt: bool) -> bool {
    let ps = vec2<i32>(L.isz.zw);
    if (tx < 0 || ty < 0 || tx >= ps.x || ty >= ps.y) { return false; }
    let raw = gbuffer[last_half(u32(ty * ps.x + tx))];
    let dr = unpack2x16float(raw.y);
    let depth = dr.x;
    if (virt) {
        if (depth <= 0.0) { return false; }
        let rq = select(dr.y, -1.0 - dr.y, dr.y < -0.5);
        if (abs(rq - rough) >= 0.1) { return false; }
        return dot(oct_dec(raw.x), n) > 0.95;
    }
    if (t > 0.0) {
        if (depth <= 0.0 || abs(depth - pz) >= 0.04 * pz + 0.002) { return false; }
        return dot(oct_dec(raw.x), n) > 0.8;
    }
    return depth == 0.0;
}

fn spec_history(pp: vec3<f32>, n: vec3<f32>, t: f32, rough: f32, virt: bool) -> vec4<f32> {
    let ps = vec2<i32>(L.isz.zw);
    let tc = select((pp.xy + 0.5) * vec2<f32>(ps) / vec2<f32>(L.size.xy) - 0.5, pp.xy, all(L.isz.zw == L.size.xy));
    let x0 = i32(floor(tc.x));
    let y0 = i32(floor(tc.y));
    let f = tc - floor(tc);
    var h = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var k = 0; k < 4; k++) {
        let tx = x0 + (k & 1);
        let ty = y0 + (k >> 1u);
        if (!spec_tap(tx, ty, pp.z, n, t, rough, virt)) { continue; }
        let bw = select(1.0 - f.x, f.x, (k & 1) == 1) * select(1.0 - f.y, f.y, (k >> 1u) == 1);
        h += spec_hist[last_half(u32(ty * ps.x + tx))] * bw;
        wsum += bw;
    }
    if (wsum <= 1e-3) { return vec4<f32>(0.0); }
    h /= wsum;
    // (Off a pixel's centre, a history of some length whose 4 x 4 pixels around, less the corners, all pass: the
    // Catmull-Rom kernel, within the range of the four around, as the diffuse history's in `dtemporal`.)
    if (wsum > 0.999 && h.w >= SPEC_CATROM_FROM && max(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)) > 1.0e-3) {
        let wx = catrom(f.x);
        let wy = catrom(f.y);
        var whole = true;
        var cs = vec3<f32>(0.0);
        var cw = 0.0;
        var lo = vec3<f32>(1.0e30);
        var hi = vec3<f32>(-1.0e30);
        for (var k = 0; k < 16; k++) {
            let i = k % 4;
            let j = k / 4;
            if (!whole || ((i == 0 || i == 3) && (j == 0 || j == 3))) { continue; }
            if (!spec_tap(x0 + i - 1, y0 + j - 1, pp.z, n, t, rough, virt)) { whole = false; continue; }
            let v = spec_hist[last_half(u32((y0 + j - 1) * ps.x + x0 + i - 1))].rgb;
            let w_ij = vec4_lane(wx, i) * vec4_lane(wy, j);
            cs += v * w_ij;
            cw += w_ij;
            if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                lo = min(lo, v);
                hi = max(hi, v);
            }
        }
        if (whole && cw > 0.5) { h = vec4<f32>(clamp(cs / cw, lo, hi), h.w); }
    }
    if (non_finite(h.rgb) || non_finite(vec3<f32>(h.w))) { return vec4<f32>(0.0); }
    return h;
}

// ---- The specular history's rules (`stemporal`; the lengths and the chart as "The response of the histories").
// Set on the integrated tree, 2026-11-24 (bench-ghosting, bench-object-ghosting, bench-temporal's water and edit,
// bench-window; docs/RUNTIME.md has the tables).
// A reflection's history is tried through the reflection too when the two places lie this far apart (previous traced
// pixels): nearer, they are one fetch.
const SPEC_PAR_MIN: f32 = 0.25;
// The roughness from which the reflection's own place is not tried (no second fetch), and from which the surface's
// history starts to lose against the reflection's below it.
const SPEC_VIRT_ROUGH: f32 = 0.6;
const SPEC_VIRT_FROM: f32 = 0.3;
// What the surface's history counts for on a mirror, where it is right only if nothing in the reflection differs.
const SPEC_SURFACE_MIRROR: f32 = 0.1;
// The neighbourhood's band a history is clamped into on animated shading, in the samples' deviations, and as a share
// of the history's own level.
const SPEC_GAMMA: f32 = 1.25;
const SPEC_REL: f32 = 0.1;
// The chart level below which a pixel counts as lit by rare samples (a dark neighbourhood is then no evidence against
// its history), and from which it counts as steadily lit.
const SPEC_RARE: f32 = 0.3;
const SPEC_STEADY: f32 = 0.45;
// How far a history may have slid against what it shows (previous traced pixels, summed over its frames) on a
// surface of roughness 0, and how much further by roughness squared (the lobe's width: a blurred image hides a
// slide); the share of the parallax that counts on a mirror, where the reflection's own place is known; and the
// share of the bound lifted where the history is the one found at the reflection's place.
const SPEC_SLIDE: f32 = 4.0;
const SPEC_SLIDE_ROUGH: f32 = 32.0;
const SPEC_PAR_MIRROR: f32 = 0.25;
const SPEC_FOUND: f32 = 0.9;
// On animated shading: the share of the band's allowance for rare samples that is kept. bench-temporal --shot
// water (a canal's waves under two lamps and a sign; dE to the converged frame of the same moment, the water's
// reflections, time held / running), for 1 (no clamp there) / 0.5 / 0.25 / 0: 1.16 / 3.22 / 3.67 / 3.77 and 20.6 /
// 12.5 / 10.8 / 9.0 (the previous release: 3.08 and 13.4); with a bound of 2 frames and no clamp 5.51 and 12.2.
const SPEC_ANIM_RARE: f32 = 0.5;
// The most frames while the scene's lighting changes: on a mirror, at the roughness where a reflection is still
// sharp but the filter already reaches (SPEC_GLOSS), and from SPEC_VIRT_ROUGH on (there the frame's bound alone).
const SPEC_LIVE_MIRROR: f32 = 24.0;
const SPEC_LIVE_GLOSS: f32 = 12.0;
const SPEC_GLOSS: f32 = 0.3;
// A traced sample's specular lighting, as `sample_specular`, the ceiling `cl` (`sample_clamp`) read once.
fn spec_sample(q: u32, cl: f32) -> vec3<f32> {
    var s = sample_px[q].spec.rgb / max(L.misc2.w, 1.0) + refl_res[q].rgb;
    if (non_finite(s)) { s = vec3<f32>(0.0); }
    let l = lum(s);
    if (l > cl) { s *= cl / l; }
    return max(s, vec3<f32>(0.0));
}

// The specular chart's state, a whole number below 2^24 in `diffuse_mom`.z (a float holds it exactly; 0, a cleared
// buffer, is no state): the level (8 bits, rounded at random), the residual average (8 bits, signed) and the root of
// the residuals' mean square (8 bits).
fn spec_chart(v: f32) -> vec3<f32> {
    let u = u32(clamp(v, 0.0, 16777215.0));
    return vec3<f32>(f32(u & 255u) / 255.0, f32(i32(((u >> 8u) & 255u) ^ 128u) - 128) / 127.0, f32((u >> 16u) & 255u) / 255.0);
}

fn spec_chart_pack(level: f32, e: f32, rms: f32, dither: f32) -> f32 {
    let a = u32(clamp(level * 255.0 + dither, 0.0, 255.0));
    let b = u32(i32(round(clamp(e, -1.0, 1.0) * 127.0))) & 255u;
    let c = u32(clamp(round(rms * 255.0), 0.0, 255.0));
    return f32(a | (b << 8u) | (c << 16u));
}

// 固定传感器上跟踪镜面亮度的时间方差。这个估计只控制空间重建，不能
// 改写 spec_hist 的 RGB 或帧龄，否则孤立亮斑会在反馈中被反复削弱。
fn static_specular(q: u32, h: vec4<f32>, sample_y: f32, y: f32, a: f32) -> vec2<f32> {
    // 加权 Welford 递推。只有固定网格的有效本像素历史与二阶矩对齐。
    let frames = 1.0 / a;
    if (h.w <= 0.0 || frames <= 1.0) { return vec2<f32>(0.0, frames); }
    let delta = sample_y - lum(h.rgb);
    let variance = (1.0 - a) * (diffuse_mom[last_half(q)].w + a * delta * delta);
    // 用均值方差的倒相对误差平方估计滤波置信度。一个罕见的强路径
    // 不应因为帧龄长而被当成精确观测；反复出现的亮度会恢复正常权重。
    let uncertainty = variance / (frames - 1.0);
    var confidence = frames;
    if (uncertainty > 0.0) { confidence = clamp(y * y / uncertainty, 1.0, frames); }
    return vec2<f32>(variance, confidence);
}

// 原生网格的像素中心就是半整数。GPU 可能把同宽相除改为乘倒数，
// 再与坐标重排，令视线随工作窗行宽变化；时域深度和空间滤波必须用同一个中心。
fn traced_centre(pixel: vec2<u32>) -> vec2<f32> {
    let centre = vec2<f32>(pixel) + 0.5;
    if (all(L.size.xy == L.isz.xy)) { return centre; }
    return centre * (vec2<f32>(L.size.xy) / vec2<f32>(L.isz.xy));
}

// Specular temporal accumulation on the traced grid: this frame's specular sample (with the resolved reflection,
// `refl`) blended into its history. Writes `spec_hist` (rgb, frames), the specular filter's input (`spec_store(0u, ..)`),
// the specular chart's state (`diffuse_mom`.z of this frame's half, which `dtemporal` has written by then) and the
// traced grid's g-buffer.
// - Where the history is. A reflection's image does not move with the surface that shows it: "reflected objects
//   move according to their depth, not the depth of the surface which reflects them", and reprojected by the
//   surface they smear (Stachowiak 2015, notes to the slides on temporal reprojection, who reproject by the average
//   depth of what is reflected). Here: seen in a plane mirror, a thing at distance d behind the surface point at
//   distance t lies at t + d along the view ray. Both places are read when they differ: where the surface point was
//   (`prev_pixel`, moving objects by their motion), and where that point behind the surface was (for a surface
//   that moved: carried by twice its move along its normal, the law of reflection for an image of what stands
//   still). Which to believe this frame's samples cannot say: both count, by what the roughness says of each place
//   (the reflection's on a mirror, the surface's from SPEC_VIRT_ROUGH), the reflection's being a history that was
//   found there, on surfaces of this normal and roughness (`spec_history`). Until 2026-12-02 each also counted by
//   exp(-e^2), e its distance from the mean of the nine samples around in bands of their deviation. One path a
//   pixel is heavy-tailed: nine samples of a reflection that comes by rare bright ones are mostly dark, so of two
//   histories the darker lay nearer them and won, frame after frame, for as long as the camera moved past. The
//   hall of machines' specular signal against its offline render (linear, the whole frame; an M4 at half
//   resolution): mid-strafe 0.73, as the camera stops from 8 m/s 0.84, a tenth of a second on 0.86, along its own
//   path 0.76, for 0.87, 0.95, 0.92 and 0.82 without that count (0.86 standing still either way), and the frame's
//   light at the stop 0.87 of the offline frame's for 0.95. Nothing else measured moved: bench-object-ghosting's
//   sixteen readings (the thrown lamp's trail a tenth of a second after its flight 84 pixels for 74),
//   bench-ghosting's five within 0.02, bench-temporal's water and edit to the last digit (a still camera has one
//   history).
// - How long it may be: the frame's bound; the bound of a history resampled in motion (`moving_frames`); and a bound
//   by the parallax, the distance between the two places a frame: a history n frames long has slid n times that
//   against one of them, and may by SPEC_SLIDE pixels and more the wider the lobe. The parallax is none in a turn
//   of the camera, when nothing bounds, and in a move it is what a reflection needs: where the sample has no hit
//   distance the parallax of a far reflection is taken (the most it can be), and rough surfaces are bound too (a
//   lamp's highlight on wet stones slides with the view as a mirror's image does, only blurred: without that, the
//   street 0.1 s after a stop read an excess dE of 1.78 for 1.33). On a mirror only a share of it counts, and
//   little of it where the history is the one found in the reflection's place. While the
//   lighting changes, a bound by roughness: shortest where a reflection is sharp enough to show a lag and the
//   filter already reaches (SPEC_GLOSS), longer on a mirror, which has the temporal mean alone against its noise,
//   and the frame's bound alone on rough surfaces, whose reflection is too blurred to show one. Their histories
//   take the diffuse history's drift instead (above).
// - What it follows while the lighting changes: the chart (above), on the mean of the three channels, pooled around
//   where the surface point was. The history is not held to this frame's nine samples there, nor where a reflection
//   moves against its surface: one sample a pixel is heavy-tailed, and a band around nine of them cut light that
//   comes by rare bright samples and flickered with them, for nothing the chart does not follow. (Held to them:
//   Bistro crowd 4 % darker than the mean of its samples, and bench-object-ghosting's orb, a light thrown over a
//   polished floor, at its end and 0.1 s after: dE 8.30 / 4.67, trail 393 / 121 px, for 7.45 / 4.30 and 233 / 63.)
// - On animated shading (waves, ripples), always: the neighbourhood's band. The surface holds still and its normal
//   does not, so what it reflects is another thing each frame, which the chart does not say: the history is clamped
//   into mean +- (SPEC_GAMMA deviations + a share of its own level), Karis's neighbourhood clamp (slides 30 to 34)
//   on those statistics, with one more term. Where the light comes by rare bright samples, nine dark ones around
//   say nothing against a history that holds their mean, and clipping it to them every frame darkens the
//   reflection for good. The chart's level knows which pixels those are (the mean share of their samples is far
//   below a half): there the band is wider by SPEC_ANIM_RARE of the history's level (a glint that has moved on is
//   not a rare sample; a glint under a stopped clock is), and tight only where the samples were steady. While the
//   lighting changes, a history the clamp raises (all nine samples above it at once) has its level set to a steady
//   one, and a pixel takes the highest level of the pixels its chart pools from. What the clamp takes shortens the
//   history by the same share. (A bound in frames did worse both ways: short, the stopped water is noise; long,
//   the running water is the blur of its waves. Without the clamp, bench-temporal --shot water's reflections, time
//   held / running: dE 1.16 / 20.58 for 3.22 / 12.45.)
@compute @workgroup_size(8, 8, 1)
fn stemporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    let iw = L.isz.x;
    let ih = L.isz.y;
    if (gid.x >= iw || gid.y >= ih) { return; }
    let q = gid.y * iw + gid.x;
    let t = sample_px[q].color.w;
    let n = normalize(sample_px[q].normal.xyz + vec3<f32>(1e-6));
    let rough = sample_px[q].emit.w;
    let sp0 = sample_px[q].spec;
    let alb_w = sample_px[q].albedo.w;
    // The history is the traced pixel's, whatever sub-pixel point each frame's jitter sampled it at: it is fetched
    // where the pixel's centre was (the sample's surface, through the centre). Fetched where the jittered sample
    // itself was, it was resampled at a new sub-pixel offset every frame, each time a little blurrier: the wet
    // street's reflections converged to blobs (Kabukichō, bench-ghosting's converged frames).
    let sp = traced_centre(gid.xy);
    let dir = ray_dir(L.cur, sp.x, sp.y);
    var p = L.cur.pos.xyz + dir * 1.0e6;
    var depth = 0.0;
    if (t > 0.0) {
        p = L.cur.pos.xyz + dir * t;
        depth = dot(p - L.cur.pos.xyz, L.cur.fwd.xyz);
    }
    let cl = sample_clamp();
    var cur = sp0.rgb / max(L.misc2.w, 1.0) + refl_res[q].rgb;
    if (non_finite(cur)) { cur = vec3<f32>(0.0); }
    let cur_l = lum(cur);
    if (cur_l > cl) { cur *= cl / cur_l; }
    cur = max(cur, vec3<f32>(0.0));
    let mv = motion_in[q];
    let live = L.mode.z != 0u;
    // The diffuse history's drift factor at this pixel this frame (`dtemporal` left it in this frame's half).
    let drifted = diffuse_mom[this_half(q)].z;
    let ps = vec2<i32>(L.isz.zw);
    var h = vec4<f32>(0.0);  // the surface's history
    var hv = vec4<f32>(0.0); // the reflection's
    var speed = 0.0;
    var par = 0.0;
    var chart = vec3<f32>(0.0); // the level where the surface point was, the pooled residual average and mean square
    var around_level = 0.0;     // the highest level among the pooled pixels
    if (L.size.w == 0u && ps.x > 0) {
        let object_moves = mv.w > 0.5 && t > 0.0;
        let moved = select(vec3<f32>(0.0), mv.xyz, object_moves);
        let in_motion = camera_moves() || object_moves || any(ps != vec2<i32>(L.isz.xy));
        let projected = prev_pixel(p + moved);
        let pps = vec3<f32>(select(vec2<f32>(gid.xy), projected.xy, in_motion), projected.z);
        if (pps.z > 0.0) {
            let k = vec2<f32>(ps) / vec2<f32>(f32(L.size.x), f32(L.size.y));
            if (in_motion) { speed = length((pps.xy - (sp - 0.5)) * k); }
            h = spec_history(pps, n, t, rough, false);
            // The reflection's hit distance: this sample's ray's, or the resolved one (`refl`) on a near mirror and
            // where the sample has none (it took the diffuse lobe). With neither, the frame knows nothing of the
            // reflection's place: the surface's history, and for the bound the parallax of a reflection far away,
            // which is the most it can be (none in a turn of the camera, the surface's own motion against the
            // distance in a move).
            var dist = sp0.w;
            if (rough < NEAR_MIRROR || !(dist > 0.0 && dist < 1.0e3)) { dist = refl_res[q].w; }
            let known = dist > 0.0 && dist < 1.0e3;
            if (t > 0.0 && in_motion) {
                // Local surface curvature from immediate neighbours compresses the virtual reflection distance on
                // convex surfaces so curved reflectors do not over-shift under camera translation.
                var virt_d = select(1.0e4, dist, known);
                if (known && gid.x + 1u < iw && gid.y + 1u < ih) {
                    let tr_r = sample_px[q + 1u].color.w;
                    let tu_u = sample_px[q + iw].color.w;
                    let full_ih = f32(ih) * (f32(L.film.w) / f32(L.size.y));
                    let step_w = max(t * 2.0 * L.cur.pos.w / max(full_ih, 1.0), 1e-4);
                    var dn = 0.0;
                    if (tr_r > 0.0 && abs(tr_r - t) < 0.05 * t) { dn = max(dn, length(normalize(sample_px[q + 1u].normal.xyz + vec3<f32>(1e-6)) - n)); }
                    if (tu_u > 0.0 && abs(tu_u - t) < 0.05 * t) { dn = max(dn, length(normalize(sample_px[q + iw].normal.xyz + vec3<f32>(1e-6)) - n)); }
                    let curv = dn / step_w;
                    virt_d = dist / (1.0 + 2.0 * curv * dist / max(abs(dot(n, -dir)), 0.12));
                }
                let ppv = prev_pixel(p + dir * virt_d + 2.0 * dot(moved, n) * n);
                if (ppv.z > 0.0) {
                    par = length((ppv.xy - pps.xy) * k);
                    if (known && par >= SPEC_PAR_MIN && rough < SPEC_VIRT_ROUGH) { hv = spec_history(ppv, n, t, rough, true); }
                }
            }
            // The chart's state: the level at the pixel the surface point was in, the averages from it and four
            // around it.
            let c0 = vec2<i32>(round((pps.xy + 0.5) * k - 0.5));
            if (t > 0.0 && c0.x >= 0 && c0.y >= 0 && c0.x < ps.x && c0.y < ps.y) {
                chart = spec_chart(diffuse_mom[last_half(u32(c0.y * ps.x + c0.x))].z);
                around_level = chart.x;
                chart.z *= chart.z;
                var taps = 1.0;
                for (var j = 0; j < 4; j++) {
                    let c = c0 + chart_tap(j);
                    if (c.x < 0 || c.y < 0 || c.x >= ps.x || c.y >= ps.y) { continue; }
                    let e = spec_chart(diffuse_mom[last_half(u32(c.y * ps.x + c.x))].z);
                    around_level = max(around_level, e.x);
                    chart.y += e.y;
                    chart.z += e.z * e.z;
                    taps += 1.0;
                }
                chart.y /= max(taps, 1.0);
                chart.z /= max(taps, 1.0);
            }
        }
    }
    // (The two histories: by the roughness alone. This frame's samples around are read only to hold a history to
    // them on animated shading, below.)
    // The light that drifts for the diffuse history drifts for a rough reflection of it too: the same factor, from
    // SPEC_GLOSS on (a sharp reflection is of one thing, and has its own short bound).
    if (live && drifted > 0.0) {
        let share = smoothstep(SPEC_GLOSS, SPEC_VIRT_ROUGH, rough);
        h = vec4<f32>(h.rgb * mix(1.0, drifted, share), h.w);
        hv = vec4<f32>(hv.rgb * mix(1.0, drifted, share), hv.w);
    }
    // Animated shading (waves, ripples, or bent glass under camera motion) that is sharp enough to show it: held to
    // this frame's samples, whether or not the lighting changes.
    let anim = (alb_w > 1.5 || (alb_w > 1.1 && camera_moves())) && rough < SPEC_GLOSS;
    let two = hv.w > 0.0;
    let held = anim && (h.w > 0.0 || two);
    var clamped = 0.0; // the share of the history the clamp took
    var found = 0.0;   // how far the history is the one found at the reflection's place
    var risen = 0.0;   // the share by which the clamp raised the history
    if (two) {
        // (What the roughness says of each place; the reflection's history is one that was found there, `spec_history`.)
        let of_surface = smoothstep(SPEC_VIRT_FROM, SPEC_VIRT_ROUGH, rough);
        let ws = select(0.0, mix(SPEC_SURFACE_MIRROR, 1.0, smoothstep(0.0, SPEC_VIRT_FROM, rough)), h.w > 0.0);
        let wv = 1.0 - of_surface;
        h = (h * ws + hv * wv) / max(ws + wv, 1.0e-6);
        found = wv / max(ws + wv, 1.0e-6);
    }
    if (held && h.w > 0.0) {
        var s1 = vec3<f32>(0.0);
        var s2 = vec3<f32>(0.0);
        var sn = 0.0;
        for (var j = 0; j < 9; j++) {
            let qx = i32(gid.x) + j % 3 - 1;
            let qy = i32(gid.y) + j / 3 - 1;
            if (qx < 0 || qy < 0 || qx >= i32(iw) || qy >= i32(ih)) { continue; }
            let y = ycocg(select(spec_sample(u32(qy) * iw + u32(qx), cl), cur, j == 4));
            s1 += y;
            s2 += y * y;
            sn += 1.0;
        }
        let mean = s1 / sn;
        let dev = sqrt(max(s2 / sn - mean * mean, vec3<f32>(0.0)));
        let dark = CHART_DARK / max(exposure_scale(), 1.0e-8);
        let hy = ycocg(h.rgb);
        // (Steadily lit: by the level, and by a history long enough for its level to mean it. While the lighting
        // changes, by the level here or of a pooled pixel beside it, the rim of a passing reflection being lit
        // as its middle is, and from a history half as long.)
        let steady = smoothstep(SPEC_RARE, SPEC_STEADY, select(chart.x, around_level, live)) * chart_mature(select(0.5, 1.0, live) * h.w);
        let rare = (1.0 - steady) * SPEC_ANIM_RARE;
        // (Chroma to twice the luma: a saturated colour's Co is.)
        let band = SPEC_GAMMA * dev + (SPEC_REL + rare) * max(hy.x, 0.0) * vec3<f32>(1.0, 2.0, 2.0) + dark;
        let hc = clamp(hy, mean - band, mean + band);
        let took = abs(hc - hy);
        clamped = clamp(max(max(took.x, took.y), took.z) / (max(hy.x, mean.x) + dark), 0.0, 1.0);
        // (Raised: all nine samples are above the history at once. That is no rare sample but a light that
        // has come, a reflection passing: the level is told so below, or when it has passed, the nine dark
        // samples would count for nothing against it: a thrown light's reflection stayed along its path.)
        if (live && hc.x > hy.x) { risen = clamped; }
        h = vec4<f32>(max(ycocg_rgb(hc), vec3<f32>(0.0)), h.w);
    }
    // The chart: this frame's share against the history (one channel: the mean of the three), its residual from the
    // level, and, while the lighting changes, what the pooled average takes of the history.
    let third = vec3<f32>(1.0 / 3.0);
    let level = dot(h.rgb, third);
    let share = chart_share(vec3<f32>(dot(cur, third)), vec3<f32>(level), level).x;
    let res = (share - chart.x) * chart_mature(h.w);
    var drop = 0.0;
    if (live) { drop = chart_drop(abs(chart.y), chart.z); }
    // The history's length.
    var cap = min(L.misc.y, moving_frames(speed, SPEC_MOVE_BLUR));
    if (par > 0.0) {
        // (The share of the parallax that counts: SPEC_PAR_MIRROR on a mirror, all of it from NEAR_MIRROR, none
        // from SPEC_VIRT_ROUGH, where the reflection stays with its surface.)
        // Less where the history is the one found at the reflection's place: the bound is for a place that is not
        // known.
        let counts = mix(SPEC_PAR_MIRROR, 1.0, smoothstep(0.0, NEAR_MIRROR, rough)) * (1.0 - SPEC_FOUND * found);
        cap = min(cap, 1.0 + (SPEC_SLIDE + SPEC_SLIDE_ROUGH * rough * rough) / max(par * counts, 1.0e-6));
    }
    if (live) {
        let sharp = mix(SPEC_LIVE_MIRROR, SPEC_LIVE_GLOSS, smoothstep(0.0, SPEC_GLOSS, rough));
        cap = min(cap, mix(sharp, max(L.misc.y, sharp), smoothstep(SPEC_GLOSS, SPEC_VIRT_ROUGH, rough)));
    }
    // What the clamp took shortens the history by the same share, as the chart's signal does (the response's rule),
    // but not below CHART_MATURE frames, and the chart's level does not start again for it as it does with a history
    // the chart itself cut. The clamp leaves the history at the band's edge, still off (by several times the light
    // where the samples are noisy), and the chart is what follows the rest: a history too short to count in it, or
    // a level learnt against a history still off, and the chart went quiet. (A synthetic signal through this pass,
    // the lamp's pool 8 frames after it went out, over the settled frame: 1.58 so, 1.23 as it is; and not
    // shortened at all, the pool 8 frames after the lamp came on: 0.88 for 0.94.)
    let plain = 1.0 / max(min(h.w + 1.0, cap), 1.0);
    let a = max(plain + drop * (1.0 - plain), min(plain + clamped * (1.0 - plain), max(plain, 1.0 / CHART_MATURE)));
    let count_s = 1.0 / a;
    let count_chart = 1.0 / (plain + drop * (1.0 - plain));
    let s_out = max(mix(h.rgb, cur, a), vec3<f32>(0.0));
    var keep_dist = sp0.w;
    if (rough < NEAR_MIRROR || !(keep_dist > 0.0 && keep_dist < 1.0e3)) { keep_dist = refl_res[q].w; }
    refl_res[q].w = select(0.0, keep_dist, keep_dist > 0.0 && keep_dist < 1.0e3);
    spec_hist[this_half(q)] = vec4<f32>(s_out, count_s);
    var estimate = vec2<f32>(0.0, count_s);
    if (L.lt.z != 0u && !anim && mv.w <= 0.5 && t > 0.0) {
        estimate = static_specular(q, h, lum(cur), lum(s_out), a);
    }
    spec_store(0u, q, vec4<f32>(s_out, estimate.y));
    var state = 0.0;
    if (t > 0.0) {
        state = spec_chart_pack(mix(mix(chart.x, share, chart_level_weight(count_chart)), 1.0 / (2.0 + CHART_CHANNEL), risen), mix(chart.y, res, CHART_A), sqrt(mix(chart.z, res * res, CHART_A)), chart_dither(q).x);
    }
    diffuse_mom[this_half(q)].z = state;
    diffuse_mom[this_half(q)].w = max(estimate.x, 1.0e-30);
    // `moves`: a moving object's surface that crossed a traced sample this frame. One that moved less (a leaf in the
    // wind, a walker far away) has not left its place among the nine: what it shows and hides is the jitter's, as at
    // a still edge, and the rules for what a moving object uncovers made every such edge start again each frame.
    var swept = false;
    if (mv.w > 0.5 && t > 0.0) {
        let now = prev_pixel(p + mv.xyz);
        let still = prev_pixel(p);
        swept = now.z <= 0.0 || still.z <= 0.0 || length(now.xy - still.xy) >= f32(L.size.x) / f32(max(L.isz.z, 1u));
    }
    gbuffer[this_half(q)] = gb_pack(n, depth, rough, swept);
}

// The specular filter's reach (traced pixels) a unit of roughness squared. bench-window's rooms-turn (a floor of
// roughness 0.3 under 768 lamps, turning), p99 dE to offline at the last moving frame and 30 frames after the
// stop: 3.88 and 2.74 at 25 (the floor got the first pass alone), 3.32 and 2.43 from 64 on (all three; the previous
// release: 3.44 and 2.50).
const SPEC_REACH: f32 = 64.0;

// The specular filter on the traced grid: checks packed `(depth, rough)` first so sky and smooth mirror pixels copy raw
// `vec2<u32>` `spec_pp` words without unpacking octahedral normals or reading `refl_res`.
fn spec_filter_traced(gid: vec3<u32>, step: i32, from_a: bool) {
    let w = L.isz.x;
    let h = L.isz.y;
    let in_bounds = gid.x < w && gid.y < h;
    let cap = L.size.x * L.size.y;
    let src_off = select(cap, 0u, from_a);
    let dst_off = select(0u, cap, from_a);
    var i = 0u;
    var raw_v = vec2<u32>(0u);
    var c = vec4<f32>(0.0);
    var gb0 = vec2<u32>(0u);
    var depth = 0.0;
    var rough = 0.0;
    var strength = 0.0;
    var need = false;
    if (in_bounds) {
        i = gid.y * w + gid.x;
        raw_v = spec_pp[src_off + i];
        gb0 = gbuffer[this_half(i)];
        let dr = unpack2x16float(gb0.y);
        depth = dr.x;
        rough = select(dr.y, -1.0 - dr.y, dr.y < -0.5);
        if (SPEC_REACH * rough * rough >= f32(step)) {
            c = vec4<f32>(unpack2x16float(raw_v.x), unpack2x16float(raw_v.y));
            // 固定视角下，当前帧一条射线的命中距离会让粗糙反射随机跳过
            // 后续尺度，留下逐像素亮点。按材质决定尺度，按双侧方差保留细节。
            if (L.lt.z != 0u && rough >= 0.24) {
                need = true;
            } else {
                let hit_d = refl_res[i].w;
                let contact = select(1.0, clamp(hit_d / (hit_d + depth * max(rough * 2.5, 0.06)), 0.18, 1.0), hit_d > 0.0 && depth > 0.0);
                let reach = SPEC_REACH * rough * rough * contact;
                strength = (0.25 + smoothstep(0.08, 0.5, rough)) * contact / sqrt(max(c.w, 1.0)) * 4.0;
                need = strength >= 0.02 && f32(step) <= reach;
            }
        }
    }
    /* @sg-begin
    if (step >= 2 && subgroupAll(!need)) {
        if (in_bounds) { spec_pp[dst_off + i] = raw_v; }
        return;
    }
    @sg-end */
    if (!in_bounds) { return; }
    if (!need) {
        spec_pp[dst_off + i] = raw_v;
        return;
    }
    let gn = oct_dec(gb0.x);
    let young = c.w < 4.0;
    let sp = traced_centre(gid.xy);
    let vdir = ray_dir(L.cur, sp.x, sp.y);
    let nov = abs(dot(gn, -vdir));
    let n_scr = vec2<f32>(dot(gn, L.cur.right.xyz), -dot(gn, L.cur.up.xyz));
    let n_len = length(n_scr);
    let axis_y = select(vec2<f32>(0.0, 1.0), n_scr / max(n_len, 1e-5), n_len > 0.1);
    let axis_x = vec2<f32>(-axis_y.y, axis_y.x);
    let aniso = select(1.0, mix(1.0, clamp(nov * 1.8 + 0.15, 0.28, 1.0), 1.0 - rough), n_len > 0.1);
    let src = select(1u, 0u, from_a);
    // The old cross-shaped pilot allowed one bright sample to set the range
    // weight of four unrelated pixels. Use the actual pair instead. At rest
    // alpha stores squared SNR, not frame count; carry the uncertainty with
    // the colour through the wavelet levels, never back into spec_hist.
    let fixed = L.lt.z != 0u;
    let li = lum(c.rgb);
    let sigma = li * inverseSqrt(max(c.w, 1.0));
    let cone = smoothstep(0.12, 0.32, rough);
    let spread = select(1, 2, fixed && step == 1 && rough >= 0.24);
    let plane = film_plane(L.cur, sp);
    let centre_z = dot(gn, plane);
    let pitch = 2.0 * L.cur.pos.w * vec2<f32>(L.cur.fwd.w, 1.0) / vec2<f32>(L.film.zw);
    let slope = n_scr * pitch * vec2<f32>(L.size.xy) / vec2<f32>(L.isz.xy);
    let tolerance = 1.0 / max(0.005 * depth, 1.0e-5);
    let inv_z = 1.0 / (0.02 * depth + 0.01);
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    var variance = 0.0;
    var pooled = 0.0;
    for (var dy = -spread; dy <= spread; dy++) {
        let qy = i32(gid.y) + dy * step;
        if (qy < 0 || qy >= i32(h)) { continue; }
        let wy = select(select(0.25, 0.5, dy == 0), atrous_w1d(abs(dy)), spread == 2);
        for (var dx = -spread; dx <= spread; dx++) {
            let qx = i32(gid.x) + dx * step;
            if (qx < 0 || qx >= i32(w)) { continue; }
            let q = u32(qy) * w + u32(qx);
            let raw_q = gbuffer[this_half(q)];
            let tap = spec_load(src, q);
            let dr_q = unpack2x16float(raw_q.y);
            let dq = dr_q.x;
            let rq = select(dr_q.y, -1.0 - dr_q.y, dr_q.y < -0.5);
            // The plane residual is zero along a tilted floor. View depth is
            // still a guard against nearly parallel rays crossing silhouettes.
            let offset = vec2<f32>(f32(dx), f32(dy));
            let plane_dist = abs((dq - depth) * centre_z + dq * dot(slope, offset) * f32(step));
            let distance = select(abs(dq - depth) * inv_z, plane_dist * tolerance + max(abs(dq - depth) * inv_z - 3.0, 0.0), fixed);
            let ndot = clamp(dot(gn, oct_dec(raw_q.x)), 0.0, 1.0);
            let nw = select(pow64_pos(ndot), pow8_pos(ndot), young);
            let normal = select(nw, mix(pow64_pos(ndot), pow8_pos(ndot), cone), fixed);
            let across = abs(dot(offset, axis_x)) / aniso;
            let wx = select(select(0.25, 0.5, dx == 0), atrous_w1d(abs(dx)), spread == 2);
            var wt = wx * wy * normal;
            if ((depth == 0.0) != (dq == 0.0)) { wt = 0.0; }
            let lq = lum(tap.rgb);
            let sq = lq * inverseSqrt(max(tap.w, 1.0));
            let error = sqrt(sigma * sigma + sq * sq);
            let delta = abs(lq - li);
            // Do not suppress energy inside the noise band. Stable highlights
            // separate again when repeated samples narrow the band.
            let excess = max(delta - mix(0.25, 1.5, cone) * error, 0.0);
            let range = select(delta / max(strength * 8.0 * (max(lq, li) + 1e-3), 1e-7),
                               excess / max(2.0 * error + 0.05 * (lq + li), 1e-7), fixed);
            wt *= exp(-max(across - 1.0, 0.0) * 1.2 - distance - abs(rq - rough) * 10.0 - range);
            sum += tap.rgb * wt;
            wsum += wt;
            variance += wt * wt * sq * sq;
            pooled += wt * sq;
        }
    }
    var outv = select(c.rgb, sum / wsum, wsum > 1e-6);
    if (non_finite(outv)) { outv = c.rgb; }
    // Independent taps give sum(w² var)/sum(w)²; overlapping histories are
    // correlated. Retain part of the fully correlated bound at wider scales.
    let corr = select(0.15, 0.5, step > 1);
    let uncertainty = mix(variance, pooled * pooled, corr);
    let weighted_y = lum(sum);
    var confidence = c.w;
    if (fixed && uncertainty > 0.0 && wsum > 1e-6) {
        confidence = clamp(weighted_y * weighted_y / uncertainty, 1.0, max(1.0, L.misc.y));
    }
    spec_store(1u - src, i, vec4<f32>(outv, confidence));
}

@compute @workgroup_size(8, 8, 1) fn sfilt0(@builtin(global_invocation_id) gid: vec3<u32>) { spec_filter_traced(gid, 1, true); }
@compute @workgroup_size(8, 8, 1) fn sfilt1(@builtin(global_invocation_id) gid: vec3<u32>) { spec_filter_traced(gid, 2, false); }
@compute @workgroup_size(8, 8, 1) fn sfilt2(@builtin(global_invocation_id) gid: vec3<u32>) { spec_filter_traced(gid, 4, true); }
