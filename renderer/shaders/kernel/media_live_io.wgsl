// ------------------------------------------------------------------------------------------------
// The sky's aerial perspective (F_AERIAL): the atmosphere between a viewer and a surface. Its extinction is the
// SkyAtmosphere's own (sky.rs Atmosphere::earth): Rayleigh 5.8 / 13.6 / 33.1 per 1000 km and Mie 4.0 x scale + 0.44 per
// 1000 km at sea level (y = 0), thinning with scale heights of 8 km and 1.2 km, times P.aerial.x. The light it
// scatters toward the viewer is taken as the sky's own radiance at the horizon in the ray's direction, (1 - T) of it:
// a horizontal ray through the same air ends on that horizon, so far land fades into the sky behind it.
fn aerial_od(y0: f32, dy: f32, t: f32, h: f32) -> f32 {
    // the integral of exp(-(y0 + dy s) / h) over s < t
    let a = exp(-max(y0, -500.0) / h);
    let k = dy / h;
    if (abs(k * t) < 1e-4) { return a * t; }
    return a * (1.0 - exp(clamp(-k * t, -80.0, 80.0))) / k;
}

fn aerial_tr(o: vec3<f32>, d: vec3<f32>, t: f32) -> vec3<f32> {
    let rayleigh = vec3<f32>(5.802e-6, 13.558e-6, 33.1e-6) * P.aerial.y;
    let mie = 3.996e-6 * P.aerial.z + 0.444e-6;
    if (P.aerial.w > 0.0) {
        let c = aerial_planet(o - P.cam_pos.xyz, d, t, P.aerial.w);
        return exp(-P.aerial.x * (rayleigh * c.x + mie * c.y));
    }
    return exp(-P.aerial.x * (rayleigh * aerial_od(o.y, d.y, t, 8000.0) + mie * aerial_od(o.y, d.y, t, 1200.0)));
}

// On a planet (SkyAtmosphere.altitude: P.aerial.w, the camera's altitude in m): the air over a sphere of the sky's
// ground radius whose centre is straight below the camera, so that from high up the haze thins with altitude instead of
// lying at sea-level density around the camera. The columns of air and haze (m at sea-level density) along the
// segment from the camera-relative point `q`, by Chapman's function as an erfcx; the derivation, its sources and the
// tests that hold it to a quadrature: sky.rs `aerial_columns`, of which this is a copy line by line.
const AERIAL_R: f32 = 6.36e6;

fn aerial_erfcx(y: f32) -> f32 {
    return 1.1283792 / (y + sqrt(y * y + 0.6166356 * y + 1.2732395)) * (1.0 + 0.0295 * y * y / (1.0 + 0.312 * y * y * y));
}

fn aerial_column(h: f32, mu: f32, scale: f32) -> f32 {
    let x = (AERIAL_R + h) / scale;
    return scale * exp(-max(h, -500.0) / scale) * sqrt(0.5 * PI * x) * aerial_erfcx(max(mu, 0.0) * sqrt(0.5 * x));
}

// A point's altitude and the zenith cosine of `d` there (`q`: the point less the camera).
fn aerial_at(q: vec3<f32>, d: vec3<f32>, h0: f32) -> vec2<f32> {
    let up = q.y + h0;
    let s2 = q.x * q.x + q.z * q.z;
    let y = up + AERIAL_R;
    let r = sqrt(y * y + s2);
    return vec2<f32>(up + s2 / (r + y), (q.x * d.x + y * d.y + q.z * d.z) / r);
}

fn aerial_planet(q: vec3<f32>, d: vec3<f32>, t: f32, h0: f32) -> vec2<f32> {
    let a = aerial_at(q, d, h0);
    let b = aerial_at(q + d * t, d, h0);
    let lowest = -(q.x * d.x + (q.y + h0 + AERIAL_R) * d.y + q.z * d.z);
    let p = aerial_at(q + d * clamp(lowest, 0.0, t), d, h0);
    var od = vec2<f32>(0.0);
    for (var i = 0u; i < 2u; i++) {
        let scale = select(1200.0, 8000.0, i == 0u);
        var c: f32;
        if (lowest <= 0.0) {
            c = aerial_column(a.x, a.y, scale) - aerial_column(b.x, b.y, scale);
        } else if (lowest >= t) {
            c = aerial_column(b.x, -b.y, scale) - aerial_column(a.x, -a.y, scale);
        } else {
            c = 2.0 * aerial_column(p.x, 0.0, scale) - aerial_column(a.x, -a.y, scale) - aerial_column(b.x, b.y, scale);
        }
        od[i] = max(c, 0.0);
    }
    return od;
}

// The sky a little above the horizon (2.3 degrees: clear of the baked sky's fade to its black lower half), or where
// the ray points if higher: the haze's light, and what camera rays see of the sky near the horizon with F_AERIAL, so
// that the hazed land meets the sky without the fade's dark seam.
// On a planet (P.aerial.w > 0) the bake is black below its dipped horizon; the haze's light is the limb's, the air
// seen edge on in the ray's azimuth: the bake's row the horizon crosses (P.sky_color.w, its v), read back whole (its
// alpha: the share of the row the sky covers; sky.rs `Horizon::Planet`), for rays up to a row above its centre too (the
// globe's own silhouette may be there, and the map read between the limb and the row above it is darker than either).
// Higher, the sky where the ray points.
fn aerial_light(d: vec3<f32>) -> vec3<f32> {
    if (P.aerial.w > 0.0 && P.sky_color.w > 0.0 && P.env.x > 0.5) {
        let uv = env_uv(d);
        if (uv.y < P.sky_color.w - 1.0 / P.env.z) { return env_radiance(d); }
        let l = textureSampleLevel(env_tex, samp, vec2<f32>(uv.x, P.sky_color.w), 0.0);
        return l.rgb / max(l.a, 1e-3);
    }
    return env_radiance(normalize(vec3<f32>(d.x, max(d.y, 0.04), d.z)));
}

// Exponential height fog: extinction density * exp(-falloff * (y - height)).

fn fog_base(o: vec3<f32>, d: vec3<f32>, t0: f32) -> f32 {
    return P.fog.x * exp(clamp(-P.fog.y * (o.y + d.y * t0 - P.fog.z), -80.0, 80.0));
}

// Optical depth along o + d t, t in [t0, t1].
fn fog_depth(o: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32) -> f32 {
    let len = t1 - t0;
    if (len <= 0.0) { return 0.0; }
    let a = fog_base(o, d, t0);
    let k = P.fog.y * d.y;
    if (abs(k * len) < 1e-4) { return a * len; }
    return a * (1.0 - exp(clamp(-k * len, -80.0, 80.0))) / k;
}

// Single scattering along a camera ray segment: one distance sampled by optical depth, then lights (RIS), one
// emissive point and the directional lights, each with a shadow ray. `tr` = segment transmittance.
fn fog_scatter(o: vec3<f32>, d: vec3<f32>, t0: f32, t1: f32, tr: f32, rd: u32) -> vec3<f32> {
    let r2 = rng2(rd);
    let pe = 1.0 - tr;
    if (pe < 1e-4) { return vec3<f32>(0.0); }
    let tau = -log(max(1.0 - r2.x * pe, 1e-8));
    let a = fog_base(o, d, t0) * max(P.vol.z, 1e-3);
    let k = P.fog.y * d.y;
    var t = tau / max(a, 1e-12);
    if (abs(k) > 1e-6) { t = -log(max(1.0 - tau * k / a, 1e-8)) / k; }
    let x = o + d * (t0 + clamp(t, 0.0, t1 - t0));
    var ls = vec3<f32>(0.0);
    for (var i = 0u; i < P.counts2.x; i++) {
        let li = light_at(i);
        let l = -li.dir.xyz;
        if (all(li.color.rgb <= vec3<f32>(0.0))) { continue; } // black: no shadow ray (direct_light)
        let vis = light_vis(li.ext.w >= 0.5, x, l, INF, rng_sub(rd, 0x30u + i));
        if (any(vis > vec3<f32>(0.0))) { ls += li.color.rgb * hg_phase(P.vol.y, dot(l, d)) * li.x.x * tr3(vis); }
    }
    // One shadow ray: either the local lights (RIS) or one emissive point, chosen with equal odds when both exist.
    let has_l = P.counts.x > P.counts2.x;
    let has_e = emitters_on();
    let both = has_l && has_e;
    let use_e = has_e && (!has_l || r2.y < 0.5);
    let wk = select(1.0, 2.0, both);
    if (use_e) {
        // Emitters picked by global power are mostly far away from a fog point: resample 4 candidates by their
        // unshadowed contribution here (RIS), one shadow ray for the winner.
        var wsum = 0.0;
        var pick: ES;
        var pick_t = 0.0;
        for (var c = 0u; c < 4u; c++) {
            mis_x = x;
            mis_n = vec3<f32>(0.0);
            let es = sample_emitter(x, vec3<f32>(0.0), rng_sub(rd, 0x10u + c));
            if (es.pdf_w <= 0.0) { continue; }
            let t = luminance(es.le) * hg_phase(P.vol.y, dot(es.l, d));
            let w = t / es.pdf_w;
            if (w <= 0.0) { continue; }
            wsum += w;
            if (rng1(rng_sub(rd, 0x20u + c)) * wsum < w) {
                pick = es;
                pick_t = t;
            }
        }
        if (pick_t > 0.0) {
            let vis = any_tr(x, pick.l, pick.dist * 0.999, rng_sub(rd, 0x40u));
            if (vis > 0.0) { ls += wk * pick.le * hg_phase(P.vol.y, dot(pick.l, d)) * (wsum / (4.0 * pick_t)) * tr1(vis); }
        }
    } else if (has_l) {
        var dummy_s: Surface;
        var dummy_l: Lobes;
        ls += wk * local_lights(dummy_s, dummy_l, -d, x, x, true, d, rng_sub(rd, 0x50u));
    }
    return P.vol.x * P.vol2.rgb * pe * ls;
}

// ------------------------------------------------------------------------------------------------
// Bounded participating media (F_MEDIA): `VolumeMesh` nodes, a box or sphere each, whose volume function gives
// extinction, albedo and emission at a point (docs/MATERIAL_FUNCTIONS.md, "Volume functions"). Paths sample them by
// delta tracking, shadow rays by ratio tracking (Novák et al. 2018); single and multiple scattering, emission.

struct VIn {
    p: vec3<f32>,      // world position, m
    lp: vec3<f32>,     // position in the volume's own space: the box [-0.5, 0.5]^3 / the sphere of radius 0.5
    time: f32,         // scene time, s
    custom: vec4<f32>, // the node's customData
    grid: vec2<u32>, // the node's density grid: its first layer in the atlas, its cells (10 bits an axis; 0: none)
};

struct VOut {
    extinction: f32,    // 1/m (clamped to the volume's majorant)
    albedo: vec3<f32>,  // scattering / extinction
    emission: vec3<f32>, // emitted radiance per metre (absorption x emitted radiance)
};

// The node's density grid at `lp` (the volume's own space, the box [-0.5, 0.5]^3): field A's four numbers, trilinear
// between cell centres, the border cells' beyond them; zeros for a node without a grid.
fn vgrid(i: VIn, lp: vec3<f32>) -> vec4<f32> {
    if (i.grid.y == 0u) { return vec4<f32>(0.0); }
    let n = vec3<f32>(vec3<u32>(i.grid.y & 1023u, (i.grid.y >> 10u) & 1023u, (i.grid.y >> 20u) & 1023u));
    let c = clamp((lp + 0.5) * n, vec3<f32>(0.5), n - 0.5) + vec3<f32>(0.0, 0.0, f32(i.grid.x));
    return textureSampleLevel(grid_tex, samp, c / vec3<f32>(textureDimensions(grid_tex)), 0.0);
}

// @volume-functions-begin
fn volume_function(f: u32, i: VIn, p: array<vec4<f32>, 8>) -> VOut { return VOut(0.0, vec3<f32>(1.0), vec3<f32>(0.0)); }
// @volume-functions-end

fn medium_local(m: Medium, x: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(m.w0.xyz, x) + m.w0.w, dot(m.w1.xyz, x) + m.w1.w, dot(m.w2.xyz, x) + m.w2.w);
}

// The ray's (o + d t) parameter interval inside medium m (x > y: it misses).
fn medium_span(m: Medium, o: vec3<f32>, d: vec3<f32>) -> vec2<f32> {
    let lo = medium_local(m, o);
    let ld = vec3<f32>(dot(m.w0.xyz, d), dot(m.w1.xyz, d), dot(m.w2.xyz, d));
    // (Its node hidden: scene.rs MEDIUM_HIDDEN. No ray crosses it.)
    if (m.a.y >= 2u) { return vec2<f32>(1.0, 0.0); }
    if (m.a.y == 1u) {
        let a = dot(ld, ld);
        let b = dot(lo, ld);
        let disc = b * b - a * (dot(lo, lo) - 0.25);
        if (disc < 0.0 || a <= 0.0) { return vec2<f32>(1.0, 0.0); }
        let r = sqrt(disc);
        return vec2<f32>((-b - r) / a, (-b + r) / a);
    }
    let inv = 1.0 / select(ld, vec3<f32>(1e-20), abs(ld) < vec3<f32>(1e-20));
    let ta = (vec3<f32>(-0.5) - lo) * inv;
    let tb = (vec3<f32>(0.5) - lo) * inv;
    let lo_t = min(ta, tb);
    let hi_t = max(ta, tb);
    return vec2<f32>(max(max(lo_t.x, lo_t.y), lo_t.z), min(min(hi_t.x, hi_t.y), hi_t.z));
}

fn medium_eval(k: u32, x: vec3<f32>) -> VOut {
    let m = medium_at(k);
    var i: VIn;
    i.p = x;
    i.lp = medium_local(m, x);
    i.time = P.time.x;
    i.custom = m.c;
    i.grid = vec2<u32>(bitcast<u32>(m.b.z), bitcast<u32>(m.b.w));
    var r = volume_function(m.a.x, i, m.p);
    r.extinction = clamp(r.extinction, 0.0, m.b.x);
    return r;
}

struct Track { t: f32, albedo: vec3<f32>, g: f32, emission: vec3<f32> };

// Delta tracking along o + d t, t < tmax: the first real collision (t < 0: none) with its albedo and HG anisotropy,
// and the emission met on the way (emission / majorant at every tentative collision). The ray is taken a stretch at
// a time, between the points where it enters or leaves a medium: in each the media it is in are one medium, their
// majorants and their coefficients summed (media may overlap). A collision is one of theirs, by extinction.
// (Until 2026-11-13 each medium was tracked whole, in the order the ray entered them: a collision in the first hid
// what a medium inside it emitted or scattered before that point: a fire inside smoke was drawn behind the smoke.)
fn media_track(o: vec3<f32>, d: vec3<f32>, tmax: f32, rd: u32) -> Track {
    var stp = 0u;
    var r = Track(-1.0, vec3<f32>(1.0), 0.0, vec3<f32>(0.0));
    let n = min(u32(P.time.w), 32u);
    var t = 0.0;
    for (var s = 0u; s <= 2u * n; s++) {
        var mask = 0u;
        var mj = 0.0;
        var end = tmax;
        for (var k = 0u; k < n; k++) {
            let sp = medium_span(medium_at(k), o, d);
            let a = max(sp.x, 0.0);
            let b = min(sp.y, tmax);
            if (a >= b) { continue; }
            if (a > t) {
                end = min(end, a);
            } else if (b > t) {
                mask |= 1u << k;
                mj += medium_at(k).b.x;
                end = min(end, b);
            }
        }
        if (mask != 0u && mj > 0.0) {
            loop {
                let r3 = rng_hash3(rng_sub(rd, stp));
                stp++;
                t -= log(1.0 - r3.x) / mj;
                if (t >= end) { break; }
                var st = 0.0;
                var em = vec3<f32>(0.0);
                for (var k = 0u; k < n; k++) {
                    if (((mask >> k) & 1u) == 0u) { continue; }
                    let v = medium_eval(k, o + d * t);
                    st += v.extinction;
                    em += v.emission;
                    // The medium a collision here is in: each by its extinction (the first without a draw).
                    if (v.extinction > 0.0 && (st <= v.extinction || rng_hash(rng_sub(rng_sub(rd, stp), k), 0u) * st < v.extinction)) {
                        r.albedo = v.albedo;
                        r.g = medium_at(k).b.y;
                    }
                }
                r.emission += em / mj;
                if (r3.z * mj < st) {
                    r.t = t;
                    return r;
                }
            }
        }
        if (end >= tmax) { break; }
        t = end;
    }
    r.albedo = vec3<f32>(1.0);
    r.g = 0.0;
    return r;
}

// Transmittance through the media along o + d t, t < tmax (ratio tracking; an unbiased estimate).
fn media_tr(o: vec3<f32>, d: vec3<f32>, tmax: f32, rd: u32) -> f32 {
    var tr = 1.0;
    let n = min(u32(P.time.w), 32u);
    for (var k = 0u; k < n; k++) {
        let sp = medium_span(medium_at(k), o, d);
        let b = min(sp.y, tmax);
        let mj = medium_at(k).b.x;
        if (max(sp.x, 0.0) >= b || mj <= 0.0) { continue; }
        var t = max(sp.x, 0.0);
        var step = 0u;
        loop {
            t -= log(1.0 - rng_hash(rng_sub(rd, (k << 24u) + step), 0u)) / mj;
            step++;
            if (t >= b) { break; }
            tr *= 1.0 - medium_eval(k, o + d * t).extinction / mj;
            if (tr < 1e-4) { return 0.0; }
        }
    }
    return tr;
}

// Live camera rays through media: transmittance and in-scattered light by ray marching (MEDIA_STEPS jittered steps
// per volume) instead of delta tracking, so the surface behind stays the pixel's first hit for the temporal filter.
// In-scattering takes the radiance cache's volume voxels (the mean incident radiance: isotropic scattering) plus the
// medium's emission. The voxels are trained by `media_train`, a pass of its own (point_radiance inlined here would
// copy surface shading and every material function into the kernel: minutes of compile on Kabukichō).
const MEDIA_STEPS: u32 = 8u;
const MEDIA_STEPS_INDIRECT: u32 = 4u; // later segments: transmittance only
const MEDIA_TRAIN_POINTS: u32 = 4096u;
// tr, light: the transmittance and the light of every medium on the ray; moving: those of the media that change with
// time alone (their transmittance, their light's luminance).
struct March { tr: f32, light: vec3<f32>, moving: vec2<f32> };

fn media_march(o: vec3<f32>, d: vec3<f32>, tmax: f32, camera: bool, rd: u32) -> March {
    var r = March(1.0, vec3<f32>(0.0), vec2<f32>(1.0, 0.0));
    let n = min(u32(P.time.w), 32u);
    let u = rng1(rd);
    let per = f32(select(MEDIA_STEPS_INDIRECT, MEDIA_STEPS, camera));
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    // A stretch at a time, between the points where the ray enters or leaves a medium (as `media_track`): the media
    // it is in there are marched together, their coefficients summed, at the finest of their steps: a medium's is its
    // crossing over `per`, and an eighth of that with a density grid (b.w: its cells; a grid has detail 8 steps miss).
    var t = 0.0;
    for (var s = 0u; s <= 2u * n; s++) {
        var mask = 0u;
        var end = tmax;
        var dt = 1.0e30;
        var gridded = false;
        for (var k = 0u; k < n; k++) {
            let sp = medium_span(medium_at(k), o, d);
            let a = max(sp.x, 0.0);
            let b = min(sp.y, tmax);
            if (a >= b) { continue; }
            if (a > t) {
                end = min(end, a);
            } else if (b > t) {
                mask |= 1u << k;
                end = min(end, b);
                let grid = bitcast<u32>(medium_at(k).b.w) != 0u;
                gridded = gridded || grid;
                dt = min(dt, (b - a) / (per * select(1.0, 8.0, grid)));
            }
        }
        if (mask != 0u) {
            let steps = max(u32(ceil((end - t) / dt - 1e-3)), 1u);
            let ds = (end - t) / f32(steps);
            for (var j = 0u; j < steps; j++) {
                let x = o + d * (t + (f32(j) + u) * ds);
                // All the media here, and those of them that change with time (`March::moving`).
                var st = 0.0;
                var sc = vec3<f32>(0.0);
                var em = vec3<f32>(0.0);
                var st_m = 0.0;
                var sc_m = vec3<f32>(0.0);
                var em_m = vec3<f32>(0.0);
                for (var k = 0u; k < n; k++) {
                    if (((mask >> k) & 1u) == 0u) { continue; }
                    let v = medium_eval(k, x);
                    st += v.extinction;
                    sc += v.albedo * v.extinction;
                    em += v.emission;
                    if (medium_at(k).a.w != 0u) {
                        st_m += v.extinction;
                        sc_m += v.albedo * v.extinction;
                        em_m += v.emission;
                    }
                }
                let ti = exp(-st * ds);
                // Over the step (constant medium): emitted + scattered radiance x (1 - e^-st dt) / st.
                let w = select(ds, (1.0 - ti) / st, st > 1e-6);
                var lin = vec3<f32>(0.0);
                // (No lookup where a step through a grid finds nothing: most of a grid is empty air.)
                if (camera && cache_on() && (st > 0.0 || !gridded)) {
                    // Looked up at a point jittered within a voxel: the accumulation filters the voxels instead of
                    // showing them as blocks. A jitter out of the medium finds a voxel no training point reached (dark):
                    // then the voxel of the point itself. Near the boundary that lost light, at every scattering order
                    // through the training's feedback (volume/furnace-live 0.931 of 1 without the emission clamp).
                    let vs = exp2(floor(log2(max(length(x - P.cam_pos.xyz) * CACHE_ANGLE, CACHE_MIN_VOXEL))) + VOLUME_FINE);
                    let jv = cache_point(x + (rng3(rng_sub(rd, (s << 16u) + j)) - 0.5) * vs);
                    lin = jv.rgb;
                    if (jv.w < CACHE_WARM) { lin = cache_point(x).rgb; }
                }
                r.light += r.tr * (sc * lin + em) * w;
                r.moving = vec2<f32>(r.moving.x * exp(-st_m * ds), r.moving.y + dot(r.tr * (sc_m * lin + em_m) * w, lw));
                r.tr *= ti;
            }
        }
        if (end >= tmax) { break; }
        t = end;
    }
    return r;
}

// A direction scattered from `d` by the Henyey-Greenstein phase function (its pdf: hg_phase(g, dot(d, result))).
fn sample_hg(d: vec3<f32>, g: f32) -> vec3<f32> {
    let r = rng2(rng_dim(D_PHASE));
    let ct = interior_hg_cos(g, r.x);
    let st = sqrt(max(0.0, 1.0 - ct * ct));
    let phi = 2.0 * PI * r.y;
    return basis(d) * vec3<f32>(st * cos(phi), st * sin(phi), ct);
}

// Direct light scattered at x along a path travelling in direction d (phase function HG g; shadow rays through the
// media), MIS against phase sampling where the light can also be hit: directional disks, emitters, the environment.
fn phase_direct(x: vec3<f32>, d: vec3<f32>, g: f32, rd: u32) -> vec3<f32> {
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < P.counts2.x; i++) {
        let li = light_at(i);
        let cos_max = li.dir.w;
        let u = rng2(rng_sub(rd, i));
        let cos_t = 1.0 - u.x * (1.0 - cos_max);
        let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
        let phi = 2.0 * PI * u.y;
        let l = basis(-li.dir.xyz) * vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
        if (all(li.color.rgb <= vec3<f32>(0.0))) { continue; } // black: no shadow ray (direct_light)
        let ph = hg_phase(g, dot(l, d));
        let vis = light_vis(li.ext.w >= 0.5, x, l, INF, rng_sub(rd, 0x100u + i));
        if (any(vis > vec3<f32>(0.0))) {
            sum += li.color.rgb * tr3(vis) * ph * power_heuristic(1.0 / (2.0 * PI * (1.0 - cos_max)), ph);
        }
    }
    let nd = P.counts2.x;
    let nl = P.counts.x - nd;
    if (nl > 0u) {
        var wsum = 0.0;
        var pick = 0u;
        var pick_w = 0.0;
        var pick_ls: LS;
        for (var k = 0u; k < 3u; k++) {
            let r4 = rng4(rng_sub(rd, 0x200u + k));
            let idx = nd + min(u32(r4.x * f32(nl)), nl - 1u);
            let ls = local_light(light_at(idx), x, r4.yz);
            let wk = luminance(ls.c) * hg_phase(g, dot(ls.l, d));
            if (wk <= 0.0) { continue; }
            wsum += wk;
            if (r4.w * wsum < wk) {
                pick = idx;
                pick_w = wk;
                pick_ls = ls;
            }
        }
        if (pick_w > 0.0) {
            let vis = light_vis(light_at(pick).ext.w >= 0.5, x, pick_ls.sl, pick_ls.dist * 0.999, rng_sub(rd, 0x300u));
            if (any(vis > vec3<f32>(0.0))) { sum += pick_ls.c * tr3(vis) * hg_phase(g, dot(pick_ls.l, d)) * (wsum * f32(nl) / (3.0 * pick_w)); }
        }
    }
    if (emitters_on()) {
        mis_x = x;
        mis_n = vec3<f32>(0.0);
        let es = sample_emitter(x, vec3<f32>(0.0), rng_sub(rd, 0x400u));
        if (es.pdf_w > 0.0) {
            let vis = any_tr(x, es.l, es.dist * 0.999, rng_sub(rd, 0x401u));
            if (vis > 0.0) {
                let ph = hg_phase(g, dot(es.l, d));
                sum += es.le * ph * power_heuristic(es.pdf_w, ph) * es.w * tr1(vis);
            }
        }
    }
    if (P.counts2.y != 0u && (P.env.x > 0.5 || luminance(P.sky_color.rgb) > 0.0)) {
        let l = sample_env(rng_sub(rd, 0x500u));
        let pdf_e = env_pdf(l);
        if (pdf_e > 0.0) {
            let vis = sky_tr(x, l, rng_sub(rd, 0x501u));
            if (any(vis > vec3<f32>(0.0))) {
                let ph = hg_phase(g, dot(l, d));
                sum += env_radiance(l) * ph * power_heuristic(pdf_e, ph) / pdf_e * tr3(vis);
            }
        }
    }
    return sum;
}

// ------------------------------------------------------------------------------------------------
// Volume voxels of the radiance cache (translucent.wgsl, participating media in the live viewport).
// Lighting at points in the air (translucency now, participating media later): keyed by position alone
// (non-directional) and coarser than surface voxels at the same distance (UE's translucency lighting volume has ~0.5 m
// cells near the camera). Value: the mean radiance arriving from all directions, i.e. what a white isotropic scatterer
// there sends back. Two levels are trained together; lookups take the fine one once it is warm.
const VOLUME_FINE: f32 = 2.0;   // levels above the surface voxel at the same distance
const VOLUME_COARSE: f32 = 4.0;

fn cache_key_point(p: vec3<f32>, coarser: f32) -> vec2<u32> {
    let lvl = floor(log2(max(length(p - P.cam_pos.xyz) * CACHE_ANGLE, CACHE_MIN_VOXEL))) + coarser;
    let q = bitcast<vec3<u32>>(vec3<i32>(floor(p * exp2(-lvl))));
    // Side code 6: no surface side (surface voxels use 0..5).
    let tag = (u32(lvl + 64.0) << 3u) | 6u;
    let h = pcg(q.x ^ pcg(q.y ^ pcg(q.z ^ pcg(tag))));
    let c = pcg((q.x * 73856093u) ^ (q.y * 19349663u) ^ (q.z * 83492791u) ^ (tag * 2654435761u)) | 1u;
    return vec2<u32>(h, c);
}

// Mean incident radiance at p (w = history samples, 0: none yet).
fn cache_point(p: vec3<f32>) -> vec4<f32> {
    let f = cache_find(cache_key_point(p, VOLUME_FINE), false);
    var v = vec4<f32>(0.0);
    if (f != 0xffffffffu) {
        let fv = cache_val_load(f * 2u);
        v = vec4<f32>(fv.rgb, floor(fv.w));
    }
    if (v.w >= CACHE_WARM) { return v; }
    let c = cache_find(cache_key_point(p, VOLUME_COARSE), false);
    if (c != 0xffffffffu) {
        let cv0 = cache_val_load(c * 2u);
        let cv = vec4<f32>(cv0.rgb, floor(cv0.w));
        if (cv.w > v.w) { return cv; }
    }
    return v;
}

// Direct light at a point for an isotropic receiver (phase 1 / 4π): the directional lights (cone), the local lights
// and the sampled emitters (each resampled from a few candidates, one shadow ray). The environment and emission that
// no light sampling covers come from the sphere ray of `point_radiance`.
fn point_direct(x: vec3<f32>, rd: u32) -> vec3<f32> {
    let ph = 1.0 / (4.0 * PI);
    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < P.counts2.x; i++) {
        let li = light_at(i);
        let cos_max = li.dir.w;
        let u = rng2(rng_sub(rd, i));
        let cos_t = 1.0 - u.x * (1.0 - cos_max);
        let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
        let phi = 2.0 * PI * u.y;
        let l = basis(-li.dir.xyz) * vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
        if (all(li.color.rgb <= vec3<f32>(0.0))) { continue; } // black: no shadow ray (direct_light)
        let vis = light_vis(li.ext.w >= 0.5, x, l, INF, rng_sub(rd, 0x100u + i));
        if (any(vis > vec3<f32>(0.0))) { sum += li.color.rgb * ph * tr3(vis); }
    }
    let nd = P.counts2.x;
    let nl = P.counts.x - nd;
    if (nl > 0u) {
        var wsum = 0.0;
        var pick = 0u;
        var pick_w = 0.0;
        var pick_ls: LS;
        for (var k = 0u; k < 3u; k++) {
            let r4 = rng4(rng_sub(rd, 0x200u + k));
            let idx = nd + min(u32(r4.x * f32(nl)), nl - 1u);
            let ls = local_light(light_at(idx), x, r4.yz);
            let wk = luminance(ls.c);
            if (wk <= 0.0) { continue; }
            wsum += wk;
            if (r4.w * wsum < wk) {
                pick = idx;
                pick_w = wk;
                pick_ls = ls;
            }
        }
        if (pick_w > 0.0) {
            let vis = light_vis(light_at(pick).ext.w >= 0.5, x, pick_ls.sl, pick_ls.dist * 0.999, rng_sub(rd, 0x300u));
            if (any(vis > vec3<f32>(0.0))) { sum += pick_ls.c * ph * (wsum * f32(nl) / (3.0 * pick_w)) * tr3(vis); }
        }
    }
    if (emitters_on()) {
        var wsum = 0.0;
        var pick: ES;
        var pick_t = 0.0;
        for (var c = 0u; c < 4u; c++) {
            mis_x = x;
            mis_n = vec3<f32>(0.0);
            let es = sample_emitter(x, vec3<f32>(0.0), rng_sub(rd, 0x400u + c));
            if (es.pdf_w <= 0.0) { continue; }
            let t = luminance(es.le);
            let w = t / es.pdf_w;
            if (w <= 0.0) { continue; }
            wsum += w;
            if (rng1(rng_sub(rd, 0x410u + c)) * wsum < w) {
                pick = es;
                pick_t = t;
            }
        }
        if (pick_t > 0.0) {
            let vis = any_tr(x, pick.l, pick.dist * 0.999, rng_sub(rd, 0x420u));
            if (vis > 0.0) { sum += pick.le * ph * (wsum / (4.0 * pick_t)) * tr1(vis); }
        }
    }
    return sum;
}

// One estimate of the mean incident radiance at x: the direct light, plus one uniformly sampled direction for the
// rest (the environment, emission that light sampling does not cover, and light reflected off the surface it hits:
// that surface's cached irradiance when warm, else its direct light).
fn point_radiance(x: vec3<f32>) -> vec3<f32> {
    cur_depth = 2u;
    let e = point_direct(x, rng_dim(D_VOL_LIGHT));
    return e + point_sphere(x, false);
}

// A training estimate for the volume voxels: point_radiance with the firefly clamp (`clamp_v`, luminance) on the sphere
// ray alone. Direct light is sampled and needs no clamp; clamping it lost the light of bright lamps and suns
// (volume/box-sun-scatter-live: 1000 lux at EV100 0 read 21 % low).
fn point_radiance_train(x: vec3<f32>, clamp_v: f32) -> vec3<f32> {
    cur_depth = 2u;
    let e = point_direct(x, rng_dim(D_VOL_LIGHT));
    // Scattering orders past the first only when the scene allows bounces (max bounces 0: direct light only).
    var r = point_sphere(x, media_voxels && P.counts.z > 0u);
    let lum = luminance(r);
    if (lum > clamp_v) { r *= clamp_v / lum; }
    return e + r;
}

// The sphere-ray part of point_radiance. In the media voxel training (`media`) the ray crosses the media too: it is
// attenuated and gathers their in-scattered light from the voxels. Trained frame after frame, that feedback adds every
// scattering order, so the voxels converge to multiple scattering (a lamp inside a sphere of albedo-0.9 medium read 22 %
// of the offline reference with single scattering alone).
fn point_sphere(x: vec3<f32>, media: bool) -> vec3<f32> {
    let r2 = rng2(rng_dim(D_VOXEL));
    let z = 1.0 - 2.0 * r2.x;
    let r = sqrt(max(0.0, 1.0 - z * z));
    let phi = 2.0 * PI * r2.y;
    var l = vec3<f32>(r * cos(phi), r * sin(phi), z);
    var o = x;
    var light = vec3<f32>(0.0);
    var tr = 1.0;
    for (var k = 0u; k < 4u; k++) {
        let hit = trace(o, l, INF, TRACE_CLOSEST);
        if (media) {
            let mm = media_march(o, l, select(hit.t, 1.0e30, hit.tri == 0xffffffffu), true, rng_sub(rng_dim(D_VOXEL), 0x20u + k));
            light += tr * mm.light;
            tr *= mm.tr;
        }
        // In the media training, glass (a water surface over its body) passes the ray or reflects it, as the paths'
        // BSDF does (transmission share 1 - E_spec, none past the critical angle): stopped there, the voxels under
        // water saw neither the sky through the surface nor what it reflects back (a white furnace read 0.29).
        if (media && has(F_GLASS) && hit.tri != 0xffffffffu && k < 3u) {
            let g = glass_hit(hit, l, hit.t);
            if (g.share > 0.0) {
                let p = o + l * hit.t;
                if (g.tir || rng1(rng_sub(rng_dim(D_VOXEL), 0x10u + k)) >= g.share) { l = reflect(l, g.ng); }
                o = offset_origin(p, select(g.ng, -g.ng, dot(g.ng, l) < 0.0));
                continue;
            }
        }
        return light + tr * sphere_hit(o, l, hit);
    }
    return light;
}

// Light arriving at x along l from the sphere ray's hit (the environment where it hits nothing).
fn sphere_hit(x: vec3<f32>, l: vec3<f32>, hit: Hit) -> vec3<f32> {
    var e = vec3<f32>(0.0);
    if (hit.tri == 0xffffffffu) {
        return env_radiance(l);
    }
    cur_depth = 3u;
    let s = surface(x, l, hit, hit.t * 0.05);
    // Emission that emitter sampling covers is in the direct part (its MIS weight against any other pdf is below 1).
    mis_x = x;
    mis_n = vec3<f32>(0.0);
    if (any(s.emissive > vec3<f32>(0.0)) && (s.front || !s.card) && emit_mis(hit, l, 1.0 / (4.0 * PI)) >= 1.0) {
        e += s.emissive;
    }
    if (s.card) { return e; }
    let c = cache_get(s, false);
    var irr = c.rgb;
    if (!cache_on() || c.w < CACHE_WARM) {
        nee_alone = true;
        irr = direct_light(s, white_lobes(), -l);
        nee_alone = false;
    }
    return e + cache_reflectance(lobes(s, max(dot(s.n, -l), 1e-4))) * irr;
}

// ------------------------------------------------------------------------------------------------
// What a live trace leaves the live passes (live.wgsl).

// Group 1, the buffers the kernel writes, used through the functions below in every layout:
//  - refl: reflection resolve inputs (live; live.wgsl `refl`), 2 per traced pixel: the camera hit's specular-lobe ray
//    (radiance it brought back, its lobe pdf; pdf 0 = the pixel sampled another lobe), (specular albedo E at the hit,
//    octahedral ray direction). Neighbours reuse each other's rays weighted by their own BRDF (Lumen / SSSR);
//  - motion_out: live motion vectors per traced pixel: where the camera hit was the previous frame, as a world-space
//    offset (w = 1: on a moving triangle);
//  - direct_out: live deterministic direct light per traced pixel (`dl_det` at the camera hit; w: the light it
//    reports, "Light tiles");
//  - light_lists: the light tiles' lists, 64 vec4s a tile, as the live pass `light_tiles` made them last frame;
//  - first_hits: a live frame's camera hits, 2 per traced pixel (`first_store`): `first_hit` writes them, `main`
//    starts its paths from them;
//  - cache_keys, cache_acc, cache_val: the radiance cache (below, at `cache_on`);
//  - loop_guard_trips: the loop guard's count (first word: the invocations a loop of which was stopped).
@if(merged) {
    // The merged layout (merged.rs: a browser's eight storage buffers): one buffer (gpu.rs `KernelBufs`; heap.rs
    // `Live` places its parts). The radiance cache's atomic words and the loop guard's count are at fixed places (the
    // cache's size is the kernel's own constant); the vec4 arrays follow as the sections of `vecs`, each from the
    // vec4 `P.live_first` names and as long as `P.live_len` says, so a view of another size is the same kernel. What
    // the live passes read of it they bind as buffers of their own (a section starts at a multiple of 256 bytes).
    struct MergedLive {
        cache_keys: array<atomic<u32>, CACHE_SIZE>,
        @align(256) cache_acc: array<atomic<u32>, CACHE_SIZE * 8u>,
        @align(256) @size(512) loop_guard_trips: array<atomic<u32>, GUARD_WORDS>,
        @align(256) vecs: array<vec4<f32>>,
    };
    @group(1) @binding(1) var<storage, read_write> ML: MergedLive;
    fn refl_len() -> u32 { return P.live_len.x; }
    fn refl_load(i: u32) -> vec4<f32> { return ML.vecs[P.live_first[0].y + i]; }
    fn refl_store(i: u32, v: vec4<f32>) { ML.vecs[P.live_first[0].y + i] = v; }
    fn motion_len() -> u32 { return P.live_len.y; }
    fn motion_load(i: u32) -> vec4<f32> { return ML.vecs[P.live_first[0].z + i]; }
    fn motion_store(i: u32, v: vec4<f32>) { ML.vecs[P.live_first[0].z + i] = v; }
    fn direct_len() -> u32 { return P.live_len.z; }
    fn direct_load(i: u32) -> vec4<f32> { return ML.vecs[P.live_first[0].w + i]; }
    fn direct_store(i: u32, v: vec4<f32>) { ML.vecs[P.live_first[0].w + i] = v; }
    fn lists_len() -> u32 { return P.live_len.w; }
    fn list_load(i: u32) -> vec4<f32> { return ML.vecs[P.live_first[1].x + i]; }
    fn first_len() -> u32 { return P.live_first[1].z; }
    fn first_vec_load(i: u32) -> vec4<f32> { return ML.vecs[P.live_first[1].y + i]; }
    fn first_vec_store(i: u32, v: vec4<f32>) { ML.vecs[P.live_first[1].y + i] = v; }
    fn cache_key_load(i: u32) -> u32 { return atomicLoad(&ML.cache_keys[i]); }
    fn cache_key_claim(i: u32, k: u32) -> bool { let r = atomicCompareExchangeWeak(&ML.cache_keys[i], 0u, k); return r.exchanged || r.old_value == k; }
    fn cache_key_clear(i: u32) { atomicStore(&ML.cache_keys[i], 0u); }
    fn cache_acc_add(i: u32, v: u32) -> u32 { return atomicAdd(&ML.cache_acc[i], v); }
    fn cache_acc_load(i: u32) -> u32 { return atomicLoad(&ML.cache_acc[i]); }
    fn cache_acc_clear(i: u32) { atomicStore(&ML.cache_acc[i], 0u); }
    // (The cache's values are `vecs`' first section: from vec4 0.)
    fn cache_val_load(i: u32) -> vec4<f32> { return ML.vecs[i]; }
    fn cache_val_store(i: u32, v: vec4<f32>) { ML.vecs[i] = v; }
    fn res_len() -> u32 { return 0u; }
    fn res_load(_i: u32) -> vec4<f32> { return vec4<f32>(0.0); }
    fn res_store(_i: u32, _v: vec4<f32>) {}
    @if(guard) fn loop_guard_stopped() { atomicAdd(&ML.loop_guard_trips[0], 1u); }
} @else {
    @group(1) @binding(1) var<storage, read_write> cache_keys: array<atomic<u32>>;
    @group(1) @binding(2) var<storage, read_write> cache_acc: array<atomic<u32>>;
    @group(1) @binding(3) var<storage, read_write> cache_val: array<vec4<f32>>;
    @group(1) @binding(4) var<storage, read> light_lists: array<vec4<f32>>;
    @group(1) @binding(5) var<storage, read_write> refl: array<vec4<f32>>;
    @group(1) @binding(6) var<storage, read_write> motion_out: array<vec4<f32>>;
    @group(1) @binding(7) var<storage, read_write> direct_out: array<vec4<f32>>;
    fn refl_len() -> u32 { return arrayLength(&refl); }
    fn refl_load(i: u32) -> vec4<f32> { return refl[i]; }
    fn refl_store(i: u32, v: vec4<f32>) { refl[i] = v; }
    fn motion_len() -> u32 { return arrayLength(&motion_out); }
    fn motion_load(i: u32) -> vec4<f32> { return motion_out[i]; }
    fn motion_store(i: u32, v: vec4<f32>) { motion_out[i] = v; }
    fn direct_len() -> u32 { return arrayLength(&direct_out); }
    fn direct_load(i: u32) -> vec4<f32> { return direct_out[i]; }
    fn direct_store(i: u32, v: vec4<f32>) { direct_out[i] = v; }
    fn lists_len() -> u32 { return arrayLength(&light_lists); }
    fn list_load(i: u32) -> vec4<f32> { return light_lists[i]; }
    fn cache_key_load(i: u32) -> u32 { return atomicLoad(&cache_keys[i]); }
    fn cache_key_claim(i: u32, k: u32) -> bool { let r = atomicCompareExchangeWeak(&cache_keys[i], 0u, k); return r.exchanged || r.old_value == k; }
    fn cache_key_clear(i: u32) { atomicStore(&cache_keys[i], 0u); }
    fn cache_acc_add(i: u32, v: u32) -> u32 { return atomicAdd(&cache_acc[i], v); }
    fn cache_acc_load(i: u32) -> u32 { return atomicLoad(&cache_acc[i]); }
    fn cache_acc_clear(i: u32) { atomicStore(&cache_acc[i], 0u); }
    fn cache_val_load(i: u32) -> vec4<f32> { return cache_val[i]; }
    fn cache_val_store(i: u32, v: vec4<f32>) { cache_val[i] = v; }
    @if(guard) {
        @group(1) @binding(8) var<storage, read_write> loop_guard_trips: array<atomic<u32>, GUARD_WORDS>;
        fn loop_guard_stopped() { atomicAdd(&loop_guard_trips[0], 1u); }
    }
    // The pixels of this sample that `finish` ends (below `cache_end`): their number, then a record each.
    struct Deferred { n: atomic<u32>, recs: array<vec4<u32>> };
    @group(1) @binding(9) var<storage, read_write> deferred: Deferred;
    @group(1) @binding(10) var<storage, read_write> first_hits: array<vec4<f32>>;
    fn first_len() -> u32 { return arrayLength(&first_hits); }
    fn first_vec_load(i: u32) -> vec4<f32> { return first_hits[i]; }
    fn first_vec_store(i: u32, v: vec4<f32>) { first_hits[i] = v; }
    @if(native_tier) {
        @group(1) @binding(11) var<storage, read_write> reservoirs: array<vec4<f32>>;
        fn res_len() -> u32 { return arrayLength(&reservoirs); }
        fn res_load(i: u32) -> vec4<f32> { return reservoirs[i]; }
        fn res_store(i: u32, v: vec4<f32>) { reservoirs[i] = v; }
    } @else {
        fn res_len() -> u32 { return 0u; }
        fn res_load(_i: u32) -> vec4<f32> { return vec4<f32>(0.0); }
        fn res_store(_i: u32, _v: vec4<f32>) {}
    }
}

// A camera hit as the first-hit pass leaves it: (t, u, v, triangle low) (triangle high, instance low, instance high,
// part + 65536 x its mirror chain). The integers as 16-bit halves: a float keeps those exactly, and its bits are not
// an integer's to keep. The chain: how many mirrors the pixel's ray goes on through (`mirror_alone`); what the last
// one shows is the surface the pixel has for the passes after (`Chain`).
struct FirstHit { hit: Hit, chain: u32 };
fn hit_store(at: u32, h: Hit, chain: u32) {
    first_vec_store(at, vec4<f32>(h.t, h.u, h.v, f32(h.tri & 0xffffu)));
    first_vec_store(at + 1u, vec4<f32>(f32(h.tri >> 16u), f32(h.inst & 0xffffu), f32(h.inst >> 16u), f32(h.part | (chain << 16u))));
}
fn hit_load(at: u32) -> FirstHit {
    let a = first_vec_load(at);
    let b = first_vec_load(at + 1u);
    let pc = u32(b.w);
    return FirstHit(Hit(a.x, u32(a.w) | (u32(b.x) << 16u), a.y, a.z, u32(b.y) | (u32(b.z) << 16u), pc & 0xffffu), pc >> 16u);
}
fn first_store(pix: u32, h: Hit, chain: u32) { hit_store(pix * 2u, h, chain); }
fn first_load(pix: u32) -> FirstHit { return hit_load(pix * 2u); }
// The distance to the camera hit itself (0: none), whatever its ray went on to: what stands before a mirror is nearer
// than this.
fn first_depth(pix: u32) -> f32 {
    let a = first_vec_load(pix * 2u);
    let b = first_vec_load(pix * 2u + 1u);
    return select(a.x, 0.0, a.w == 65535.0 && b.x == 65535.0);
}
// A mirror chain as the first pass leaves it where there is one, six vec4s a traced pixel after the hits (a scene with
// F_MIRROR has the room): what the paths start from in the camera hit's place.
//  - `seen`, `o`: the hit the last mirror shows and where its ray starts; the ray's direction is the camera ray's
//    turned back through `xf`;
//  - `xf`: what takes a direction at the surface shown to where the pixel sees it, each mirror's reflection in turn
//    from the camera's (orthonormal: two columns kept, the third their cross product, turned for an odd chain);
//  - `way`: the distance to the last mirror, along the camera ray and from mirror to mirror;
//  - `weight`, `light`: what the mirrors and the segments that end at one leave of the light (the mirrors' Fresnel
//    reflectance; the fog's and the haze's attenuation, water's between mirrors), and the light those add on the way
//    (the mirrors' own emission, the fog's and the haze's ambient light). The segment the last mirror shows is
//    `main`'s first: it has there what a camera's segment has.
struct Chain { seen: Hit, o: vec3<f32>, way: f32, xf: mat3x3<f32>, weight: vec3<f32>, light: vec3<f32>, flags: u32 };
const CHAIN_VECS: u32 = 6u;
const CHAIN_GLASS: u32 = 1u;
const CHAIN_BENT_GLASS: u32 = 2u;
const CHAIN_MOVING_GLASS: u32 = 4u;
const GLASS_CHAIN_MAX: u32 = 4u;
fn has_chain_room() -> bool { return has(F_MIRROR) || has(F_GLASS); }
fn chain_at(pix: u32) -> u32 { return 2u * P.size.x * P.size.y + pix * CHAIN_VECS; }
fn chain_store(pix: u32, c: Chain) {
    let at = chain_at(pix);
    hit_store(at, c.seen, c.flags);
    first_vec_store(at + 2u, vec4<f32>(c.o, c.way));
    first_vec_store(at + 3u, vec4<f32>(c.xf[0], c.weight.x));
    first_vec_store(at + 4u, vec4<f32>(c.xf[1], c.weight.y));
    first_vec_store(at + 5u, vec4<f32>(c.light, c.weight.z));
}
fn chain_load(pix: u32, chain: u32) -> Chain {
    let at = chain_at(pix);
    let h = hit_load(at);
    let glass = (h.chain & CHAIN_GLASS) != 0u;
    let a = first_vec_load(at + 2u);
    let b = first_vec_load(at + 3u);
    let c = first_vec_load(at + 4u);
    let d = first_vec_load(at + 5u);
    let z = select(cross(b.xyz, c.xyz) * select(1.0, -1.0, (chain & 1u) == 1u), vec3<f32>(0.0), glass);
    return Chain(h.hit, a.xyz, a.w, mat3x3<f32>(b.xyz, c.xyz, z), vec3<f32>(b.w, c.w, d.w), d.xyz, h.chain);
}
// The longest chain (and all but one of a path's bounces at most: the surface it shows is lit and has its bounce).
const MIRROR_CHAIN: u32 = 8u;

// The surface a live path's camera hit has (the one a mirror chain shows), as `main` evaluated it, with what a pass
// after needs to light it without reading its material again: four vec4s a traced pixel after the hits and the
// chains (gpu.rs `SURFACE_BYTES`; a scene with F_MIRROR has the chains' room before them).
//  - (place, shading normal) (base colour, geometric normal) (`thr`, the pixel's list of the light tiles and its
//    length) (roughness and metalness, specular and transmission, coat's roughness and coat, flags and the index of
//    refraction);
//  - `thr`: what reaches the camera of the light it reflects (a chain's weight, the fog's and the haze's
//    attenuation);
//  - the place, the colour and `thr` as they are; a normal as an octahedral pair of 12 bits a side; the material's
//    numbers in the bits a float's whole number keeps (24): a roughness 16, the index of refraction 16 over 1..5,
//    the others 8 or 12;
//  - not its emission, which no light sample asks for, nor the way to the viewer, which the pass has from the
//    pixel's camera ray (and a chain's turns: `SURF_CHAIN`, `SURF_ODD`).
// `lit`: `main` reached the hit's lighting this frame (not a pixel of sky, an emitter's card, a path without a bounce).
struct Lit { s: Surface, thr: vec3<f32>, list: u32, list_n: u32, chain: bool, odd: bool, lit: bool };
const SURF_VECS: u32 = 4u;
const SURF_LIT: u32 = 1u;
const SURF_FRONT: u32 = 2u;
const SURF_ANIM: u32 = 4u;
const SURF_CHAIN: u32 = 8u;
const SURF_ODD: u32 = 16u;
const SURF_THIN: u32 = 32u;
const SURF_GLTF_SPECULAR: u32 = 64u;
fn surf_at(pix: u32) -> u32 { return (2u + select(0u, CHAIN_VECS, has_chain_room())) * P.size.x * P.size.y + pix * SURF_VECS; }
// (Where the frame says it runs the pass, `P.jitter.w`, and there are such lights now: emitters that are on, more
// shadow-casting local lights than a camera hit sums exactly. Else the paths leave no surface and the pass has
// nothing to do: a sunlit garden paid 9 % of its frame for both, a softbox over glass 4 % for a light it sums
// exactly, a house by day 3 % for lamps that are off. The buffer's length alone does not say that the pass runs: a
// view traced at half its size has the room whatever was asked for.)
fn surf_room() -> bool {
    if (!LIVE || P.jitter.w < 0.5 || !(emitters_on() || min(P.counts.x - P.counts2.x, P.counts.x - P.counts2.w) > RIS_EXACT)) { return false; }
    return first_len() >= (2u + select(0u, CHAIN_VECS, has_chain_room()) + SURF_VECS) * P.size.x * P.size.y;
}
// Where the output is composed from its own guides (live/frame.rs `decoupled`; P.cache.w), `direct_out` is longer
// than the traced pixels' direct light: after an output of vec4s (P.ltile2.z: the output's pixels) come the output
// grid's guides, two vec4s a pixel (`guides`), and in a scene with media a vec4 a traced pixel: a medium's light
// before the surface and its transmittance (`media_composite`).
fn guide_at(pix: u32) -> u32 { return P.ltile2.z + 2u * pix; }
fn seen_medium_at(pix: u32) -> u32 { return 3u * P.ltile2.z + pix; }
// Two numbers of 0..1 as one whole number a float keeps: `bits` of the 24 for the second.
fn pair_pack(a: f32, b: f32, bits: u32) -> f32 {
    let nb = f32(1u << bits);
    return round(saturate(a) * (f32(1u << (24u - bits)) - 1.0)) * nb + round(saturate(b) * (nb - 1.0));
}
fn pair_unpack(v: f32, bits: u32) -> vec2<f32> {
    let nb = f32(1u << bits);
    let hi = floor(v / nb);
    return vec2<f32>(hi / (f32(1u << (24u - bits)) - 1.0), (v - hi * nb) / (nb - 1.0));
}
fn dir_pack(n: vec3<f32>) -> f32 {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    let q = select(p, (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0)), n.z < 0.0);
    return pair_pack(q.x * 0.5 + 0.5, q.y * 0.5 + 0.5, 12u);
}
fn dir_unpack(v: f32) -> vec3<f32> {
    let q = pair_unpack(v, 12u) * 2.0 - 1.0;
    let z = 1.0 - abs(q.x) - abs(q.y);
    let t = max(-z, 0.0);
    return normalize(vec3<f32>(q - select(vec2<f32>(-t), vec2<f32>(t), q >= vec2<f32>(0.0)), z));
}
fn surf_none(pix: u32) { first_vec_store(surf_at(pix) + 3u, vec4<f32>(0.0)); }
fn surf_store(pix: u32, s: Surface, thr: vec3<f32>, chain: u32) {
    let at = surf_at(pix);
    first_vec_store(at, vec4<f32>(s.p, dir_pack(s.n)));
    first_vec_store(at + 1u, vec4<f32>(s.base, dir_pack(s.ng)));
    // (The list's first entry is a multiple of LT_LIST, its length under it: one number, as `finish`'s record has it.)
    first_vec_store(at + 2u, vec4<f32>(thr, f32(lt_list + lt_list_n)));
    let fl = SURF_LIT | select(0u, SURF_FRONT, s.front) | select(0u, SURF_ANIM, s.anim) | select(0u, SURF_CHAIN, chain > 0u) | select(0u, SURF_ODD, (chain & 1u) == 1u) | select(0u, SURF_THIN, s.thin);
    var st = pair_pack(s.specular, s.transmission, 12u);
    var fi = f32(fl) * 65536.0 + round(saturate((s.ior - 1.0) * 0.25) * 65535.0);
    if (s.sg_f0.w >= 2.0) {
        // 不透明扩展无需传输/折射参数：复用 24 + 16 位，RGB 和权重各 10 位。
        let rgb = pack_gltf_f0(s.sg_f0.rgb);
        let weight = u32(round((s.sg_f0.w - 2.0) * 1023.0));
        st = f32(rgb & 0xffffffu);
        fi = f32(((fl | SURF_GLTF_SPECULAR) << 16u) | (weight << 6u) | (rgb >> 24u));
    }
    first_vec_store(at + 3u, vec4<f32>(pair_pack(s.roughness, s.metallic, 8u), st, pair_pack(s.coat_rough, s.coat, 8u), fi));
}
fn surf_load(pix: u32) -> Lit {
    let at = surf_at(pix);
    let d = first_vec_load(at + 3u);
    let fl = u32(d.w / 65536.0);
    var s: Surface;
    if ((fl & SURF_LIT) == 0u) { return Lit(s, vec3<f32>(0.0), 0u, 0u, false, false, false); }
    let a = first_vec_load(at);
    let b = first_vec_load(at + 1u);
    let c = first_vec_load(at + 2u);
    let rm = pair_unpack(d.x, 8u);
    let st = pair_unpack(d.y, 12u);
    let cc = pair_unpack(d.z, 8u);
    s.p = a.xyz;
    s.n = dir_unpack(a.w);
    s.base = b.xyz;
    s.ng = dir_unpack(b.w);
    s.roughness = rm.x;
    s.metallic = rm.y;
    s.specular = st.x;
    s.transmission = st.y;
    s.coat_rough = cc.x;
    s.coat = cc.y;
    s.ior = 1.0 + 4.0 * (d.w - f32(fl) * 65536.0) / 65535.0;
    if ((fl & SURF_GLTF_SPECULAR) != 0u) {
        let low = u32(d.w) & 0xffffu;
        let rgb = unpack_gltf_f0(u32(d.y) | ((low & 63u) << 24u));
        s.sg_f0 = vec4<f32>(rgb, 2.0 + f32(low >> 6u) / 1023.0);
        s.specular = specular_proxy(rgb);
        s.transmission = 0.0;
        s.ior = 1.5; // 非透射分支不再由 IOR 计算反射率。
    }
    s.thin = (fl & SURF_THIN) != 0u;
    s.emissive = vec3<f32>(0.0);
    s.front = (fl & SURF_FRONT) != 0u;
    s.card = false;
    s.anim = (fl & SURF_ANIM) != 0u;
    let list = u32(c.w);
    return Lit(s, c.xyz, list & ~(LT_LIST - 1u), list & (LT_LIST - 1u), (fl & SURF_CHAIN) != 0u, (fl & SURF_ODD) != 0u, true);
}

// The loop guard (gpu.rs `loop_guard_of`; docs/RUNTIME.md "The engine in a browser"): every loop of the kernel, the
// scene's functions' too, begins with `if (loop_guard()) { break; }` (gpu.rs `guard_loops`, a pass over the variant's
// syntax tree). The kernel's traversals follow indices they read from buffers and end only on sound data; with the
// guard a dispatch always ends: an invocation's iterations are counted over all its loops together, past
// LOOP_GUARD_LIMIT it leaves them, and the invocations stopped are counted for the renderer to read back.
@if(guard) var<private> LOOP_GUARD_N: u32 = 0u;
@if(guard) fn loop_guard() -> bool {
    LOOP_GUARD_N += 1u;
    if (LOOP_GUARD_N == LOOP_GUARD_LIMIT + 1u) { loop_guard_stopped(); }
    return LOOP_GUARD_N > LOOP_GUARD_LIMIT;
}

fn resolve_bound() -> bool { return LIVE && refl_len() >= 2u * P.size.x * P.size.y; }
// 固定像素上保留本次路径的镜面份额，交给时空重建。邻域射线比值估计
// 对窄高光有偏，跨帧平均无法挽回；移动、低分辨率和增强路径保持原规则。
// 即时和延迟缓存的镜面分流必须共用这一个判据。
fn resolve_on() -> bool { return resolve_bound() && P.motion.y == 0.0 && P.execution.z == 0u; }

// Density of l under the base specular lobe alone (VNDF sampling).
fn pdf_spec(s: Surface, lb: Lobes, v: vec3<f32>, l: vec3<f32>) -> f32 {
    let nov = max(dot(s.n, v), 1e-4);
    let noh = max(dot(s.n, normalize(v + l)), 0.0);
    return g1(lb.a2, nov) * d_ggx(lb.a2, noh) / (4.0 * nov);
}

// A unit vector, octahedral (snorm16x2).
fn oct_enc(n: vec3<f32>) -> u32 {
    let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
    let q = select(p, (1.0 - abs(p.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0)), n.z < 0.0);
    return pack2x16snorm(q);
}
