// The frame at render resolution: each traced sample's colour (its own albedo times the denoised irradiance, the
// denoised specular, both through the media before the surface, what the camera ray saw directly and the deterministic
// direct light) into fb (w: first-hit distance), and its motion into `sample_vel`: screen velocity (output pixels this
// frame; camera and object), view depth, and the upscaler's reactive mask, as FSR 2 and UE's responsive AA take one
// (what changes there has no motion vector): 1 where the surface's shading is animated (signs, screens), and up to 1
// with the share of the pixel that is a medium changing with time (fire, simulated smoke).
@compute @workgroup_size(8, 8, 1)
fn compose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let iw = L.isz.x;
    let ih = L.isz.y;
    if (gid.x >= iw || gid.y >= ih) { return; }
    let q = gid.y * iw + gid.x;
    let c0 = sample_px[q].color;
    let a0 = sample_px[q].albedo;
    let nw = sample_px[q].normal.w;
    let em0 = sample_px[q].emit.rgb;
    let t = c0.w;
    var lighting: vec3<f32>;
    if (L.mode.w == 1u) {
        // The trace kept the whole specular path, including deferred-cache lighting. No irradiance
        // demodulation or temporal/spatial filter here. Keep the pre-reconstruction signals for snapshots.
        var spec = finite_or_zero(sample_px[q].spec.rgb / L.misc2.w);
        let ceiling = sample_clamp();
        spec *= min(1.0, ceiling / max(lum(spec), 1e-8));
        spec_store(1u, q, vec4<f32>(spec, 1.0));
        var d_s = c0.rgb / max(L.misc2.w, 1.0);
        if (non_finite(d_s)) { d_s = vec3<f32>(0.0); }
        if (lum(d_s) > ceiling) { d_s *= ceiling / lum(d_s); }
        lighting = d_s + spec;
    } else {
        lighting = fa[q].rgb * max(a0.rgb, vec3<f32>(0.02)) + spec_load(1u, q).rgb;
    }
    let m_tr = clamp(fract(nw) * 2.0, 0.0, 1.0);
    let m_sh = floor(nw) / 255.0;
    let em_c = finite_or_zero(em0 / max(L.misc2.w, 1.0));
    let c = lighting * m_tr + em_c + direct_in[q].rgb;
    let sp = sample_pos(i32(gid.x), i32(gid.y));
    let dir = ray_dir(L.cur, sp.x, sp.y);
    var p = L.cur.pos.xyz + dir * 1.0e6;
    var depth = 0.0;
    if (t > 0.0) {
        p = L.cur.pos.xyz + dir * t;
        depth = dot(p - L.cur.pos.xyz, L.cur.fwd.xyz);
    }
    // (A static surface under a camera that holds still has no velocity: exactly none, not the reprojection's rounding,
    // so the upscaler reads its history where it wrote it.)
    var vel = vec2<f32>(0.0);
    let mv = motion_in[q];
    let object_moves = mv.w > 0.5 && t > 0.0;
    if (L.size.w == 0u && (camera_moves() || object_moves)) {
        let pv = prev_pixel(p + select(vec3<f32>(0.0), mv.xyz, object_moves));
        if (pv.z > 0.0) { vel = clamp(sp - 0.5 - pv.xy, vec2<f32>(-2048.0), vec2<f32>(2048.0)); }
    }
    let shown = finite_or_zero(max(c, vec3<f32>(0.0)));
    fb[q] = vec4<f32>(shown, t);
    // (None on animated shading or bent glass in camera motion: it shows this frame's picture without refractive trail.)
    let reactive = max(select(0.0, 1.0, a0.w > 1.5 || (a0.w > 1.1 && camera_moves())), clamp(m_sh / UP_MEDIUM, 0.0, 1.0));
    sample_vel[q] = vec4<f32>(vel, depth, reactive);
}

// ---- The output grid composed from its own guides (live/frame.rs `decoupled`).
// The kernel's guides pass (pathtrace.wgsl `guides`) leaves, for every OUTPUT pixel and at this frame's place in it
// (L.jit.zw), what the camera sees there: the surface's distance, albedo and normal, and the light that is the
// pixel's own (what it sees directly, and the directional lights' direct light on the surface): two vec4s a pixel
// after the traced pixels' direct light in `direct_in` (`guide_px`). The lighting stays on the traced grid, whose
// samples do not move (no jitter): each keeps one surface, and one texel of it, while the camera holds still. Here
// each output pixel takes the denoised irradiance and specular light of the traced samples around it that lie on
// ITS surface (within G_PLANE of its plane, by the normals' agreement), multiplies the irradiance by its own albedo
// and adds its own light.
struct Guide { own: vec3<f32>, t: f32, albedo: vec3<f32>, n: vec3<f32> };
fn guide_px(p: u32) -> Guide {
    let at = L.size.x * L.size.y + 2u * p;
    let a = direct_in[at];
    let b = direct_in[at + 1u];
    // (The normal as the kernel's `dir_pack` has it: octahedral, twelve bits each way in one float.)
    let hi = floor(b.w / 4096.0);
    let q = vec2<f32>(hi, b.w - hi * 4096.0) / 4095.0 * 2.0 - 1.0;
    return Guide(a.rgb, a.w, b.rgb, oct_dec_f(q));
}
// A traced sample counts for a pixel within this share of the pixel's distance off its plane, and by its normal's
// cosine to this power.
const G_PLANE: f32 = 0.01;
const G_NPOW: f32 = 32.0;
struct Lit { irr: vec3<f32>, spec: vec3<f32>, w: f32 };
// Traced sample (qx, qy)'s lighting for a surface point pg (normal ng, at distance tg), by `ws` and its guides.
fn lit_tap(qx: i32, qy: i32, ws: f32, pg: vec3<f32>, ng: vec3<f32>, tg: f32, guided: bool) -> Lit {
    if (qx < 0 || qy < 0 || qx >= i32(L.isz.x) || qy >= i32(L.isz.y)) { return Lit(vec3<f32>(0.0), vec3<f32>(0.0), 0.0); }
    let q = u32(qy) * L.isz.x + u32(qx);
    var wt = ws;
    if (guided) {
        let raw = gbuffer[this_half(q)];
        let s_depth = unpack2x16float(raw.y).x;
        if (s_depth <= 0.0) { return Lit(vec3<f32>(0.0), vec3<f32>(0.0), 0.0); }
        let s_n = oct_dec(raw.x);
        let ndot = dot(ng, s_n);
        if (ndot <= 0.40) { return Lit(vec3<f32>(0.0), vec3<f32>(0.0), 0.0); }
        let sp = sample_pos(qx, qy);
        let unnorm = film_plane(L.cur, sp);
        let ps = L.cur.pos.xyz + unnorm * s_depth;
        let pd = abs(dot(ng, ps - pg)) / (G_PLANE * tg);
        if (pd > 4.2) { return Lit(vec3<f32>(0.0), vec3<f32>(0.0), 0.0); }
        wt *= exp(-pd * pd) * pow32_pos(ndot);
        if (wt <= 1e-7) { return Lit(vec3<f32>(0.0), vec3<f32>(0.0), 0.0); }
    }
    return Lit(fa[q].rgb * wt, spec_load(1u, q).rgb * wt, wt);
}

@compute @workgroup_size(8, 8, 1)
fn gcompose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = L.size.x;
    let h = L.size.y;
    if (gid.x >= w || gid.y >= h) { return; }
    let p = gid.y * w + gid.x;
    let g = guide_px(p);
    let tg = g.t;
    let e = vec2<f32>(f32(gid.x), f32(gid.y)) + L.jit.zw;
    let up = vec2<f32>(f32(w), f32(h)) / vec2<f32>(f32(L.isz.x), f32(L.isz.y));
    // In traced-sample units: sample (qx, qy) sits at (qx, qy).
    let rc = e / up - L.jit.xy;
    let f0 = vec2<i32>(floor(rc));
    let ft = rc - floor(rc);
    // A medium before the surface (smoke, fire: `media_composite` marched the traced samples' rays and left its
    // light and its transmittance after the guides in `direct_in`): between the four samples around. (L.state.z: the
    // scene has such media.)
    var med = vec4<f32>(0.0);
    var mw = 0.0;
    for (var k = 0; k < select(0, 4, L.state.z != 0u); k++) {
        let qx = f0.x + (k & 1);
        let qy = f0.y + (k >> 1u);
        if (qx < 0 || qy < 0 || qx >= i32(L.isz.x) || qy >= i32(L.isz.y)) { continue; }
        let bw = select(1.0 - ft.x, ft.x, (k & 1) == 1) * select(1.0 - ft.y, ft.y, (k >> 1u) == 1);
        med += direct_in[3u * L.size.x * L.size.y + u32(qy) * L.isz.x + u32(qx)] * bw;
        mw += bw;
    }
    med = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), med / mw, mw > 1e-4);
    if (non_finite(med.rgb) || non_finite(vec3<f32>(med.w))) { med = vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    // The pixel's own light: what the camera sees directly, and the directional lights' light on the surface.
    var c = finite_or_zero(g.own) * med.w + med.rgb;
    if (tg > 0.0) {
        let pg = L.cur.pos.xyz + ray_dir(L.cur, e.x, e.y) * tg;
        let ng = g.n;
        var irr = vec3<f32>(0.0);
        var spec = vec3<f32>(0.0);
        var wsum = 0.0;
        for (var k = 0; k < 4; k++) {
            let bw = select(1.0 - ft.x, ft.x, (k & 1) == 1) * select(1.0 - ft.y, ft.y, (k >> 1u) == 1);
            let t = lit_tap(f0.x + (k & 1), f0.y + (k >> 1u), bw, pg, ng, tg, true);
            irr += t.irr; spec += t.spec; wsum += t.w;
        }
        if (wsum < 0.05) {
            // None of the four is of this surface: the sixteen around, by their distance.
            irr = vec3<f32>(0.0); spec = vec3<f32>(0.0); wsum = 0.0;
            for (var k = 0; k < 16; k++) {
                let o = vec2<i32>(k % 4 - 1, k / 4 - 1);
                let d = vec2<f32>(o) - ft;
                let t = lit_tap(f0.x + o.x, f0.y + o.y, exp(-dot(d, d) / 1.5), pg, ng, tg, true);
                irr += t.irr; spec += t.spec; wsum += t.w;
            }
            if (wsum < 1e-4) {
                // Nor of those (a thing thinner than the traced grid): the four nearest as they are.
                irr = vec3<f32>(0.0); spec = vec3<f32>(0.0); wsum = 0.0;
                for (var k = 0; k < 4; k++) {
                    let bw = select(1.0 - ft.x, ft.x, (k & 1) == 1) * select(1.0 - ft.y, ft.y, (k >> 1u) == 1);
                    let t = lit_tap(f0.x + (k & 1), f0.y + (k >> 1u), bw, pg, ng, tg, false);
                    irr += t.irr; spec += t.spec; wsum += t.w;
                }
            }
        }
        if (wsum > 0.0) { c += (max(g.albedo, vec3<f32>(0.02)) * irr + spec) / wsum * med.w; }
    }
    // (Whether the surface moves by itself is the nearest traced sample's to say: the guides have the camera's rays alone.)
    let nq = clamp(vec2<i32>(round(rc)), vec2<i32>(0), vec2<i32>(L.isz.xy) - 1);
    let moves = unpack2x16float(gbuffer[this_half(u32(nq.y) * L.isz.x + u32(nq.x))].y).y < -0.5;
    gout[p] = vec4<f32>(finite_or_zero(max(c, vec3<f32>(0.0))), select(tg, -tg, moves));
    if (atomicLoad(&thin[2u * w * h + p]) != 0u) {
        atomicStore(&thin[2u * w * h + p], 0u);
    }
}

// `Thin`, per output pixel: a thing thinner than two pixels that the pixel's guide saw (`gupscale`), kept while the
// guides of the frames after miss it. Every output pixel has a guide each frame, at the frame's place in the pixel:
// a lamp a third of a pixel wide is seen by one frame in nine, and the others see what is behind it. The history
// holds its light; what the frames that miss it need to know is that it is still there, and where: else its light
// goes with what is behind it (before a sky that does not move with the camera's slide, a field of such lamps left
// 0.79 of its light beside its edge; `upscale` has its locks for this, live.wgsl `Lock`, found by the traced
// samples' emission), and in motion the clamp into this frame's compositions cuts it. Here the test is the guides'
// distances, which have no noise and are every pixel's own: thin is a guide nearer than both of some pair of
// opposite neighbours that no 2 x 2 block of the nine is like (within THIN_FRONT of its distance: `Lock`'s rule, on
// distance for luminance), so a wire and a leaf's tip as a lamp, lit or not. A record is the
// thing's distance, where in its pixel it was seen, and how many frames it is kept without being seen again
// (THIN_LIFE: a sequence and a half of the guides' eight places); in one word: the distance's logarithm in sixteen
// bits (a 2048th of a stop), the life in four, the place in six each way.
// - `gcarry` takes each record of the previous frame to where its point is now, by the two cameras alone (a thing
//   on a surface that moves by itself is not recorded: it is found again when a guide next sees it), onto the pixel
//   it falls in and the eight around that one: the longest-lived where several come to one pixel, then the nearest.
//   (A pixel reads one word so; reading the nine landing places around itself, most of them empty, was a fifth of
//   `gupscale`'s time.)
// - `gupscale` takes, for a pixel, the thing its own guide saw, else the one that came to it if it lies in front
//   of what the pixel sees: the history there moves by that thing's motion (an edge moves with what is in front of
//   it), is spared the clamp in motion while the record's life is young, and `judge`'s finding of something gone
//   is not taken for it. The pixel the thing lies in keeps its record (of things in neighbouring pixels the best
//   one's is kept, and the others are found again when a guide sees them). Where no thing is around now and one
//   was recorded around the place the history comes from, the history holds a thing that has gone on: if this
//   frame's compositions do not explain its colour it is dropped.
const THIN_LIFE: u32 = 12u;
const THIN_FRONT: f32 = 0.05;
// A record's word, 0: none. From the top: the life + 1 in four bits, the distance's code from the far end in
// fourteen (a 512th of a stop), the place in seven each way: from a pixel before this one to a pixel after it, for
// the records `gcarry` leaves at a thing's neighbours. The greater of two words is the longer-lived record, then the
// nearer.
struct Thin { t: f32, life: u32, at: vec2<f32> };
fn thin_pack(t: f32, life: u32, at: vec2<f32>) -> u32 {
    let code = u32(clamp(round((log2(max(t, 1.0e-6)) + 10.0) * 512.0), 0.0, 16383.0));
    let a = vec2<u32>(clamp((at + 1.0) * (128.0 / 3.0), vec2<f32>(0.0), vec2<f32>(127.0)));
    return ((min(life, 13u) + 1u) << 28u) | ((16383u - code) << 14u) | (a.x << 7u) | a.y;
}
fn thin_unpack(v: u32) -> Thin {
    return Thin(exp2(f32(16383u - ((v >> 14u) & 0x3fffu)) / 512.0 - 10.0), (v >> 28u) - 1u, (vec2<f32>(f32((v >> 7u) & 127u), f32(v & 127u)) + 0.5) * (3.0 / 128.0) - 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn gcarry(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = i32(L.size.x);
    let h = i32(L.size.y);
    if (L.size.w != 0u || L.state.w == 0u || i32(gid.x) >= w || i32(gid.y) >= h) { return; }
    let v = atomicLoad(&thin[last_half(gid.y * L.size.x + gid.x)]);
    if ((v >> 28u) <= 1u) { return; }
    let r = thin_unpack(v);
    let was = vec2<f32>(gid.xy) + r.at;
    let pw = L.prev.pos.xyz + ray_dir(L.prev, was.x, was.y) * r.t;
    let c = cur_pixel(pw);
    let at = c.xy + 0.5;
    let q = vec2<i32>(floor(at));
    if (c.z <= 0.0 || q.x < 0 || q.y < 0 || q.x >= w || q.y >= h) { return; }
    let t = distance(pw, L.cur.pos.xyz);
    for (var k = 0; k < 9; k++) {
        let x = q.x + k % 3 - 1;
        let y = q.y + k / 3 - 1;
        if (x < 0 || y < 0 || x >= w || y >= h) { continue; }
        atomicMax(&thin[u32(2 * w * h + y * w + x)], thin_pack(t, r.life - 1u, at - vec2<f32>(f32(x), f32(y))));
    }
}

// The upscaler's state of each traced sample, after `compose`: how much it flickers (`Flicker`) and the thin feature's
// lock (`Lock`), into this frame's half of `up_state`.
@compute @workgroup_size(8, 8, 1)
fn track(@builtin(global_invocation_id) gid: vec3<u32>) {
    let iw = L.isz.x;
    let ih = L.isz.y;
    if (gid.x >= iw || gid.y >= ih) { return; }
    let q = gid.y * iw + gid.x;
    let sp = sample_pos(i32(gid.x), i32(gid.y));
    let sv = sample_vel[q];
    let vel = sv.xy;
    let depth = sv.z;
    let reactive = sv.w;
    // How much this sample flickers (`Flicker`), from where its surface was in the previous frame's traced grid.
    let now = min(lum(fb[q].rgb), 6.0e4);
    var f = Flicker(vec2<f32>(0.0), 0.0, 0.0);
    let ps = vec2<i32>(L.isz.zw);
    if (L.size.w == 0u && ps.x > 0) {
        let pc = vec2<i32>(floor((sp - vel) * vec2<f32>(ps) / vec2<f32>(f32(L.size.x), f32(L.size.y))));
        if (pc.x >= 0 && pc.y >= 0 && pc.x < ps.x && pc.y < ps.y) {
            f = flicker_at(u32(pc.y * ps.x + pc.x));
        }
    }
    let still = 1.0 - clamp(length(vel) / UP_SPEED, 0.0, 1.0);
    // The light here changed (a shadow's edge passed, a lamp's pool moved, a light switched): the composed sample
    // jumped by more than LIGHT_CHANGE of itself since the previous frame at the same surface point, and by far more
    // than it flickers under the jitter (`Flicker`). Its history is of the light before: `upscale` holds it to this
    // frame's samples. Without it, a shadow swept over a still floor (a character running in the sun) left a
    // line of its edge a frame, fading over UP_SAMPLES frames: the floor stands still, so nothing clamped it, and a
    // line a pixel wide widens its own range. While the lighting is live (`mode.z`: something moved, as anti-lag).
    // The flicker's frame count starts again there (`n`): until it is LIGHT_SETTLE again, `upscale` holds the history
    // around to this frame's samples (the line of an edge outlives the frame that edge passed).
    var changed = false;
    if (L.mode.z != 0u && f.n >= 2.0) {
        let jump = abs(now - f.last.x) / max(max(now, f.last.x), 1.0e-4 / exposure_scale());
        // An emitter in continuous motion changes the light by small, persistent steps.
        // Keep the usual flicker test; a lower step threshold lets the existing local
        // rectification follow such a ramp without unlocking a thin geometric feature.
        let step_limit = select(LIGHT_CHANGE, 0.08, (L.mode.z & 2u) != 0u);
        changed = jump > step_limit && jump > LIGHT_FLICKER * f.sd;
    }
    var sd = select(1.0, f.sd, f.n >= 1.0);
    if (f.n >= 2.0) {
        let bend = min(abs(now - 2.0 * f.last.x + f.last.y) / max(max(now, max(f.last.x, f.last.y)), 1e-9), UP_ONSET * max(f.sd, 0.01));
        sd = sqrt(mix(f.sd * f.sd, bend * bend / 6.0, still / min(f.n - 1.0, 8.0)));
    }
    // The thin feature's lock here (`Lock`): new where this sample's emission is one, else the one `lock_carry` brought
    // here, a frame older.
    let floor_l = 0.01 / exposure_scale();
    let inv_s = 1.0 / max(L.misc2.w, 1.0);
    let e4 = lum(sample_px[q].emit.rgb) * inv_s + floor_l;
    var like = 16u;
    var across = false;
    for (var k = 0; k < 4; k++) {
        let ox = k % 3 - 1;
        let oy = k / 3 - 1;
        let ja = u32(clamp(i32(gid.y) + oy, 0, i32(ih) - 1)) * iw + u32(clamp(i32(gid.x) + ox, 0, i32(iw) - 1));
        let jb = u32(clamp(i32(gid.y) - oy, 0, i32(ih) - 1)) * iw + u32(clamp(i32(gid.x) - ox, 0, i32(iw) - 1));
        let a = lum(sample_px[ja].emit.rgb) * inv_s + floor_l;
        let b = lum(sample_px[jb].emit.rgb) * inv_s + floor_l;
        if (max(a, e4) < THIN_LIKE * min(a, e4)) { like |= 1u << u32(k); }
        if (max(b, e4) < THIN_LIKE * min(b, e4)) { like |= 1u << u32(8 - k); }
        across = across || (e4 > THIN_LIKE * max(a, b)) || (THIN_LIKE * e4 < min(a, b));
    }
    let thin = across && (like & 27u) != 27u && (like & 54u) != 54u && (like & 216u) != 216u && (like & 432u) != 432u;
    let fw = atomicLoad(&lock_fwd[q]);
    if (fw != 0u) { atomicStore(&lock_fwd[q], 0u); }
    var was = Carried(0.0, 0.0, 0.0, vec2<f32>(0.0), false);
    // (Not onto a moving object's surface: the thing locked there a frame ago has moved, likely with the object that
    // started moving under it.)
    if (fw != 0u && L.size.w == 0u && ps.x > 0 && !gb_unpack(gbuffer[this_half(q)]).moves) { was = carry((fw & 0x1ffffffu) - 1u); }
    var life = max(was.life - 1.0 / jitter_phases(), 0.0);
    var lz = was.depth;
    var at = clamp(was.at - vec2<f32>(f32(gid.x), f32(gid.y)), vec2<f32>(0.0), vec2<f32>(0.999));
    if (thin) {
        life = 1.0;
        lz = depth;
        at = L.jit.xy;
    }
    life *= 1.0 - reactive;
    up_state[this_half(q)] = vec4<u32>(pack2x16float(vec2<f32>(now, select(now, f.last.x, f.n >= 1.0))), pack2x16float(vec2<f32>(sd * still, select(min(max(f.n + still, 1.0), 9.0), 1.0, changed))), pack2x16float(vec2<f32>(life, min(lz, 6.0e4))), pack2x16float(at));
}

// The upscaler works on linear radiance and its means are plain ones. (Weighted by 1 / (1 + luminance x exposure), so
// that a bright sample does not outweigh its neighbours, the blend with the history lost light around lamps: Bistro
// read 0.974 of offline's luminance for 1.015, with no less flicker and no shorter a trail in motion to show for it.)

// Samples of colour history an output pixel holds at most (a frame adds its nearest traced sample's weight): holding
// still, and moving UP_SPEED output pixels a frame or faster.
const UP_SAMPLES: f32 = 16.0;
const UP_MOVING: f32 = 4.0;
// The most it holds while the scene's lighting changes (`L.mode.z`), as the denoiser's histories are bounded then
// (live/mod.rs `HISTORY_LIVE`): a change of the lighting too slow or too noisy for `reject` to find trails by the
// history's length. A city through an afternoon in ten seconds, the camera still, ΔE against offline 2.32 → 1.91 (a
// still view gathers less under a light that changes: 0.95 of offline's detail → 0.91). Not at a thin feature
// (`Lock`): a lamp finer than a pixel is hit once in a jitter sequence, and a history shorter than the sequence shows
// each hit (thirty-six lamps a centimetre wide before a wall while something moves: the picture's 4 x 4 means change
// 1.40 steps of 255 a frame without the exception, 1.27 with it; the city's ΔE is 1.81 without it). Tried and not
// kept: the same bound for every history that is resampled, whatever the lighting does (no clip's picture, detail or
// flicker differs between 12 and 16 samples there, and with 8 the lamps' wall changes a fifth more than it did);
// 8 samples everywhere (a still room of lamps changes a quarter more from frame to frame).
const UP_LIVE: f32 = 8.0;
const UP_SPEED: f32 = 1.0;
// The reconstruction kernel exp(-UP_SHARP d^2), d in output pixels from the pixel's centre to a traced sample.
const UP_SHARP: f32 = 3.5;
// A history that this frame's samples lie outside of by this share of their luminance is dropped entirely (`reject`).
const UP_REJECT: f32 = 0.25;
// The same on animated shading (`compose`'s reactive mask): it shows this frame's picture, not a mean of the last ones.
const UP_REACTIVE: f32 = 4.0;
// The share of a pixel a medium that changes with time takes (`medium_share`) from which the pixel is as reactive.
const UP_MEDIUM: f32 = 0.25;
// How much a composed sample's luminance changes from the previous frame, as a share of it, and in deviations of its
// own flicker, before the light there counts as changed (`track`), and the flicker frame count from which it counts
// as settled again (`upscale`).
const LIGHT_CHANGE: f32 = 0.35;
const LIGHT_FLICKER: f32 = 2.5;
const LIGHT_SETTLE: f32 = 6.0;
// How far outside the range of the history's pixels around it a point sample may lie (`judge`): this many deviations
// of the traced sample's own flicker (`Flicker`). Of 1, 2, 3 (measured while the deviation was still an amount of
// light): Bistro held still changes 0.49, 0.42, 0.38 from frame to frame, and Tokyo's skyline at dusk is furthest from
// its held frame at 3.
const UP_FLICKER: f32 = 2.0;
// The most a frame's change counts for in the flicker, in deviations of what it was (or of 1 % of the level).
const UP_ONSET: f32 = 4.0;
// A surface counts as gone from in front when what is nearest now lies behind what was nearest by this share of its
// depth (`judge`), and the history as stale there when it lies outside this frame's range by UP_STALE of its luminance.
const UP_GONE: f32 = 0.05;
// How many of its own standard errors the mean distance of the samples around a traced pixel stands from zero before
// it counts as a finding against the history, and from where it counts in full (`reject`).
const UP_FINDING: f32 = 2.5;
const UP_CERTAIN: f32 = 5.0;
const UP_STALE: f32 = 0.05;

// History rejection at the render resolution (where UE's TSR judges its history too), in two passes. What a frame
// can say about the history is its low frequencies. Clipping each output pixel's history into the traced colours'
// range (a full-resolution TAA's rule) cut the detail finer than a traced pixel every frame; here the test is turned
// round: each traced sample is held against the range of the history around the very point it was taken at (where
// that point was a frame ago). A still, converged image explains every sample, however fine its detail and whichever
// side of an edge the jitter put the sample on; what the history cannot explain (a disocclusion, a light switched) is
// how far the sample lies outside that range.

// The one case that test cannot see is the rim of something that went away: output pixels that were part object, part
// background, whose colour the background's samples next to them explain. That is a disocclusion, and it is found the
// way every upscaler finds one, by depth: what is nearest the camera among the nine samples now lies behind what was
// nearest among the nine of the previous frame there (both dilated, so a still edge under the jitter mostly agrees
// with itself), confirmed by colour (the history there lies outside this frame's range), so the still edges that the
// jitter does catch keep their history. Not where a thin feature is locked (`Lock`): a lamp finer than a pixel comes
// and goes among the nine samples with the jitter alone, in front of whatever is behind it, its light in the history
// and not in this frame; every lamp against the sky was something gone each frame the samples missed it, and a field
// of them, held still, kept a third of its light. (Thin things that do not emit, a wire, a lattice by day, are still
// taken so. Asking that the two depths move against each other on screen was tried and is wrong here: a wall blown
// out uncovers what is behind it with nothing moving.)

// A sample is a point and the history's pixels are means over a pixel: of a feature finer than a pixel (a row of
// windows, a grating) a sample lies outside their range in a still picture too, a little further on some jitters than
// on others, and correcting for that flickers. How far is not the history's to say. (It was: half the range of the
// history's nine pixels. A pixel standing off the truth then widened the range of the samples next to it, which were
// allowed to stand off by half of that, and so outward: under a sky that dimmed every frame a silhouette kept the sky
// of seconds ago in a glow ten pixels wide, with nothing but the blend to bound it.) It is the samples': how much the
// traced sample at this place changes from one frame to the next under the jitter, which is what a temporal
// upscaler's flicker history is for (UE's TSR keeps the input's luminance over time for the same decision).

// `Flicker`, per traced sample, in `up_state`'s x and y (f16; `track` keeps it): the composed sample's luminance of
// the last frame and of the one before, the deviation of its frame-to-frame change as a share of its level, and of how
// many frames that is (0: none; the deviation is then 1: unknown, as much as the level), all read where the sample's
// surface was a frame ago (in motion the place on screen would read the motion as flicker).
// - The deviation is of the second difference (this frame's, less twice the last, plus the one before: of
//   independent samples its mean square is six variances), which a steady rise or fall does not have: a sky dimming
//   4 % a frame is no flicker. A running mean over the first eight frames, an exponential one after.
// - A share of the level (the largest of the three frames), not an amount of light: what a lit floor's samples
//   scattered by says nothing of the same floor with the lamp off.
// - Tolerance is earned slowly: a frame's second difference counts for UP_ONSET deviations at most, so a light
//   switched (two large ones) raises it by a fifth and a pixel that really flickers reaches its level in a second.
// - Flicker is the jitter's with all else still: a pixel in motion changes by its motion (a wet street's reflections
//   every frame), so the deviation is added to by how still the pixel is and kept by the same, none from UP_SPEED on
//   (TSR fades its flicker rule out with velocity too): a pixel that moved has none and earns it again at rest,
//   while its history, cut to UP_MOVING samples by the motion, grows back.
// `Lock`, per traced sample, in `up_state`'s z (f16; the other half free): how much longer the picture here counts as a
// thin feature, 1 when a sample showed one, a jitter sequence later 0 (FSR 2's pixel locks). A thin feature is a sample
// no 2 x 2 block of the nine around it is like (within THIN_LIKE of its luminance: FSR 2's rule) and that is above both
// or below both of some pair of opposite neighbours: a lamp or a lit window finer than a traced pixel, which most
// frames' samples miss, and the dark sample between two of them, which is this frame's miss. (FSR 2 asks for a sample
// brighter or darker than all those unlike it, a single line's rule: of lamps strung a pixel apart, in several colours,
// most have a brighter neighbour, and Tokyo Tower's legs went unlocked. A slope is above one neighbour and below the
// other in every direction and stays out.) The rules that hold the history to this frame's samples stand back for a
// locked pixel: at the locked thing its history is not clamped into the nine samples in motion (`upscale`, LOCK_REACH:
// the lamp no sample hit this frame is still there; Tokyo Tower in a turn lost a quarter of its light and its legs), and its
// sample's distance from the history's range is no finding (`judge`: a hit lies above the range, a miss within it, and
// the corrections went one way); nor is a lamp the samples miss this frame something gone from in front (`judge`'s
// depth test). UE's TSR loosens its clamp the same way where it detects thin geometry.
// A lock moves with what it is for, not with the surface the sample behind it hit: it keeps that thing's view depth
// (in z's other half: the lamp's, the sample's that hit it) and where in its traced pixel it was (w: the sample's
// jitter then), and the next frame `lock_carry` takes that point to where it is now, by the two cameras alone (a lamp
// that moves itself is found again when a sample next hits it), onto the traced sample whose pixel it falls in. And
// it moves the history there: in `judge` a locked lamp is a candidate for the nearest surface among the nine, with the
// motion of its own depth. (Before, a lamp no sample hit this frame went with what was behind it: its lock drifted
// over the background in a parallax, and its history was read where the background had been, a second copy of the
// lamp where something else had been one; the clamp in motion, spared only in part over the nine samples around a
// lock, bounded that copy.)
// The test runs on what the camera ray saw directly (the sample's emission: lamps, windows, signs), which has no noise:
// FSR 2's test is made for a rasterised frame, and on the composed sample of a traced one (short histories in motion,
// reflections without a spatial filter: more than 5 % from sample to sample) it called most of Kabukichō thin; the
// clamp was then off everywhere and the reflections on the wet street trailed 78 pixels in a strafe for 53.
const THIN_LIKE: f32 = 1.05;
// How far from the locked thing (output pixels, from where in its traced pixel it is: `Lock`) the lock spares the
// history from the clamp in motion, in full; half a pixel further, not at all. The reconstruction's own reach (a
// sample's weight a pixel away is 3 %, UP_SHARP). Nearer, the lamp's own light is cut; further, the halo that
// resampling the history spreads around it every frame is kept. Tokyo Tower in a quick orbit of the play window (1.146
// degrees a frame about a point 50 m ahead) against offline, the last moving frame, ΔE / luminance: 0.5 pixel
// 4.31 / 0.73, 1 pixel 3.90 / 0.97, 1.5 pixels 4.17 / 1.17; before (every output pixel of the nine traced samples
// around a lock spared by 0.75) 4.30 / 0.99. In a turn (0.25 degrees a frame) 2.29 / 0.69, 2.01 / 0.92, 2.13 / 1.06;
// before 2.12 / 0.84. (Spared in full over the nine, the tower was too bright even in the turn, where nothing moves
// against what is behind it: 1.10.)
const LOCK_REACH: f32 = 1.0;
// The frames of the jitter sequence (live/frame.rs: 8 at full resolution, as many more as an output pixel has fewer samples).
fn jitter_phases() -> f32 {
    return clamp(round(8.0 * f32(L.size.x) * f32(L.size.y) / (f32(L.isz.x) * f32(L.isz.y))), 8.0, 512.0);
}
// (In full for the first half of its life, fading over the second.)
fn locked(q: u32) -> f32 { return clamp(2.0 * unpack2x16float(up_state[this_half(q)].z).x, 0.0, 1.0); }

// The previous frame's lock at its traced sample p (`Lock`): its life, the view depth of what it is for in the previous
// frame's view (`was`: the previous g-buffer's) and in this frame's (`depth`; 0 both: the sky), and where it is now,
// in this frame's traced coordinates (sample q sits at q + L.jit.xy); `ahead`: in front of the camera.
struct Carried { life: f32, was: f32, depth: f32, at: vec2<f32>, ahead: bool };
fn carry(p: u32) -> Carried {
    let ps = vec2<f32>(L.isz.zw);
    let v = up_state[last_half(p)];
    let lz = unpack2x16float(v.z);
    if (!camera_moves() && all(L.isz.xy == L.isz.zw)) {
        return Carried(lz.x, lz.y, lz.y, vec2<f32>(f32(p % L.isz.z), f32(p / L.isz.z)) + unpack2x16float(v.w), true);
    }
    let was = (vec2<f32>(f32(p % L.isz.z), f32(p / L.isz.z)) + unpack2x16float(v.w)) * vec2<f32>(f32(L.size.x), f32(L.size.y)) / ps;
    let c = cur_pixel(view_point(L.prev, was, lz.y));
    return Carried(lz.x, lz.y, select(0.0, c.z, lz.y > 0.0), (c.xy + 0.5) * vec2<f32>(f32(L.isz.x), f32(L.isz.y)) / vec2<f32>(f32(L.size.x), f32(L.size.y)), c.z > 0.0);
}

// Each lock of the previous frame onto the traced sample its point falls in now (`Lock`), the longest-lived where two
// fall in one (the later sample where they tie): an atomic max of (life in 7 bits, the sample + 1 in 25: an 8K grid),
// which `track` reads. And the previous frame's g-buffer learns what was locked there: the nearest thing in that
// traced pixel was the lamp, which its sample most frames missed (`judge`'s test for something gone from in front
// reads it: the sky a lamp has passed over keeps the lamp in its history otherwise, which no sample there contradicts,
// since the history's pixels around a sparse lamp are dark too). Over the previous frame's traced grid (live/frame.rs).
@compute @workgroup_size(8, 8, 1)
fn lock_carry(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (L.size.w != 0u || gid.x >= L.isz.z || gid.y >= L.isz.w) { return; }
    let p = gid.y * L.isz.z + gid.x;
    let c = carry(p);
    let g = gb_unpack(gbuffer[last_half(p)]);
    // (A lock on a moving object's surface went with it: the two cameras cannot take it there, and left where it was
    // it kept the object's light in the history over whatever it uncovered, a copy of its screen's text a frame. It
    // is found again where a sample next shows the thing.)
    if (g.moves) { return; }
    if (c.life > 0.0 && c.was > 0.0 && (g.depth <= 0.0 || c.was < g.depth)) {
        gbuffer[last_half(p)].y = gb_dr(c.was, g.rough, g.moves);
    }
    if (c.life * jitter_phases() <= 1.0 || !c.ahead) { return; }
    let q = vec2<i32>(floor(c.at));
    if (q.x < 0 || q.y < 0 || q.x >= i32(L.isz.x) || q.y >= i32(L.isz.y)) { return; }
    atomicMax(&lock_fwd[u32(q.y) * L.isz.x + u32(q.x)], ((u32(c.life * 126.0) + 1u) << 25u) | (p + 1u));
}

// The motion of the lock at traced sample j (`Lock`) by its own depth: from where its point was the previous frame
// to where it is (output pixels, as `compose`'s).
fn lock_vel(j: u32) -> vec2<f32> {
    if (!camera_moves() && all(L.isz.xy == L.isz.zw)) { return vec2<f32>(0.0); }
    let v = up_state[this_half(j)];
    let up = vec2<f32>(f32(L.size.x), f32(L.size.y)) / vec2<f32>(f32(L.isz.x), f32(L.isz.y));
    let e = (vec2<f32>(f32(j % L.isz.x), f32(j / L.isz.x)) + unpack2x16float(v.w)) * up;
    let pv = prev_pixel(view_point(L.cur, e, unpack2x16float(v.z).y));
    if (pv.z <= 0.0) { return vec2<f32>(0.0); }
    return clamp(e - 0.5 - pv.xy, vec2<f32>(-2048.0), vec2<f32>(2048.0));
}

struct Flicker { last: vec2<f32>, sd: f32, n: f32 };
fn flicker_at(q: u32) -> Flicker {
    let v = up_state[last_half(q)];
    let b = unpack2x16float(v.y);
    return Flicker(unpack2x16float(v.x), b.x, b.y);
}

// `judge`: per traced sample, into `judged_slot` (f16): that distance (linear RGB), the sample's luminance (< 0: no
// history there), the motion its output pixels reproject by: the surface nearest the camera among the nine samples
// around (the sky the farthest), since an edge moves with what is in front of it; and whether its history is of
// something that is gone.
// (`dark`: the light that counts as none at this frame's exposure, a hundredth of display white; for `gupscale`, which
// has the frame's exposure from here.)
struct Judged { d: vec3<f32>, lum: f32, vel: vec2<f32>, gone: bool, moved: bool, dark: f32 };
fn judged_at(q: u32) -> Judged {
    let v = up_state[judged_slot(q)];
    let b = unpack2x16float(v.y);
    return Judged(vec3<f32>(unpack2x16float(v.x), b.x), b.y, unpack2x16float(v.z), (v.w & 3u) != 0u, (v.w & 3u) == 2u, unpack2x16float(v.w).y);
}

@compute @workgroup_size(8, 8, 1)
fn judge(@builtin(global_invocation_id) gid: vec3<u32>) {
    let iw = i32(L.isz.x);
    let ih = i32(L.isz.y);
    if (i32(gid.x) >= iw || i32(gid.y) >= ih) { return; }
    let q = gid.y * L.isz.x + gid.x;
    var near = 1.0e30;
    var vel = vec2<f32>(0.0);
    // (A lock's depth among them, for the motion only: a lamp the samples missed moves the history by its own.)
    var vnear = 1.0e30;
    let parallax = L.size.w == 0u && camera_moves();
    for (var k = 0; k < 9; k++) {
        let qx = i32(gid.x) + k % 3 - 1;
        let qy = i32(gid.y) + k / 3 - 1;
        if (qx < 0 || qy < 0 || qx >= iw || qy >= ih) { continue; }
        let j = u32(qy * iw + qx);
        let mv = sample_vel[j];
        let z = select(1.0e29, mv.z, mv.z > 0.0);
        near = min(near, z);
        if (z < vnear) {
            vnear = z;
            vel = mv.xy;
        }
        // (Not the lamp this sample hit: its own depth, to f16's rounding, and its own motion, the lamp's if it moves.)
        if (parallax) {
            let lz = unpack2x16float(up_state[this_half(j)].z);
            if (lz.x > 0.0 && lz.y > 0.0 && lz.y < vnear && lz.y < 0.98 * z) {
                vnear = lz.y;
                vel = lock_vel(j);
            }
        }
    }
    var d = vec3<f32>(0.0);
    var l = -1.0;
    var gone = false;
    var gone_moving = false;
    if (L.size.w == 0u) {
        let up = vec2<f32>(f32(L.size.x), f32(L.size.y)) / vec2<f32>(f32(iw), f32(ih));
        // Where this sample's point was a frame ago (output pixels; a pixel's centre at + 0.5).
        let was = (vec2<f32>(f32(gid.x), f32(gid.y)) + L.jit.xy) * up - vel;
        let pp = vec2<i32>(floor(was));
        var lo = vec3<f32>(1.0e30);
        var hi = vec3<f32>(-1.0e30);
        var hsum = vec3<f32>(0.0);
        var hn = 0.0;
        for (var k = 0; k < 9; k++) {
            let x = pp.x + k % 3 - 1;
            let y = pp.y + k / 3 - 1;
            if (x < 0 || y < 0 || x >= i32(L.size.x) || y >= i32(L.size.y)) { continue; }
            let hv = color_hist[last_half(u32(y) * L.size.x + u32(x))];
            if (hv.w <= 0.0 || non_finite(hv.rgb)) { continue; }
            lo = min(lo, hv.rgb);
            hi = max(hi, hv.rgb);
            hsum += hv.rgb;
            hn += 1.0;
        }
        if (hn > 0.0) {
            // (The sample is a point and the history's pixels are means: UP_FLICKER deviations of its own flicker
            // outside their range are the jitter's.)
            let c = fb[q].rgb;
            let slack = UP_FLICKER * unpack2x16float(up_state[this_half(q)].y).x * c;
            d = clamp(c - clamp(c, lo - slack, hi + slack), vec3<f32>(-6.0e4), vec3<f32>(6.0e4));
            l = min(lum(c), 6.0e4);
            // Gone from in front: the previous frame's nearest depth around where this point was (its traced grid's
            // g-buffer) against this frame's nearest, taken to the previous view by this sample's own depths.
            let ps = vec2<i32>(L.isz.zw);
            if (ps.x > 0) {
                var zr = 1.0;
                let t = fb[q].w;
                let z = sample_vel[q].z;
                if (t > 0.0 && z > 0.0) {
                    let sp = sample_pos(i32(gid.x), i32(gid.y));
                    let mv = motion_in[q];
                    let pv = prev_pixel(L.cur.pos.xyz + ray_dir(L.cur, sp.x, sp.y) * t + select(vec3<f32>(0.0), mv.xyz, mv.w > 0.5));
                    if (pv.z > 0.0) { zr = pv.z / z; }
                }
                let pc = vec2<i32>(floor(was * vec2<f32>(ps) / vec2<f32>(f32(L.size.x), f32(L.size.y))));
                var was_near = 1.0e30;
                var was_moving = false;
                for (var k = 0; k < 9; k++) {
                    let x = pc.x + k % 3 - 1;
                    let y = pc.y + k / 3 - 1;
                    if (x < 0 || y < 0 || x >= ps.x || y >= ps.y) { continue; }
                    let gq = gb_unpack(gbuffer[last_half(u32(y * ps.x + x))]);
                    let zq = select(1.0e29, gq.depth, gq.depth > 0.0);
                    if (zq < was_near) {
                        was_near = zq;
                        was_moving = gq.moves;
                    }
                }
                let now_near = select(near * zr, 1.0e29, near >= 1.0e29);
                // Uncovered by something moving: this sample's own surface (not the nearest of the nine) stands still
                // and lies behind the moving object's surface that was nearest here. The band behind a moving edge
                // takes the edge's motion (the nearest of the nine is still the object), so its history is the
                // object's, and the clamp in motion keeps it (the object's colour is among the nine): each frame
                // left a line of it where the edge had been.
                let own = select(1.0e29, sample_vel[q].z * zr, sample_vel[q].z > 0.0);
                let uncovered = was_moving && motion_in[q].w <= 0.5 && was_near < 1.0e29 && own > was_near * (1.0 + UP_GONE) + 0.01;
                if (was_near < 1.0e29 && (uncovered || now_near > was_near * (1.0 + UP_GONE) + 0.01)) {
                    var clo = vec3<f32>(1.0e30);
                    var chi = vec3<f32>(-1.0e30);
                    // (And no thin feature's lock alive among the nine: a lamp the samples miss this frame is not gone.
                    // The lock is where the lamp is now, `lock_carry`; one that has gone on leaves its last place.)
                    var alive = 0.0;
                    for (var k = 0; k < 9; k++) {
                        let qx = i32(gid.x) + k % 3 - 1;
                        let qy = i32(gid.y) + k / 3 - 1;
                        if (qx < 0 || qy < 0 || qx >= iw || qy >= ih) { continue; }
                        let j = u32(qy * iw + qx);
                        let cq = fb[j].rgb;
                        clo = min(clo, cq);
                        chi = max(chi, cq);
                        alive = max(alive, unpack2x16float(up_state[this_half(j)].z).x);
                    }
                    let hm = hsum / hn;
                    // (What was in front and is gone was a moving object's surface: it went, the jitter did not take it
                    // out of the nine. No colour asked: a rim half the object's light, half what it uncovers, lies
                    // within the noisy range of the samples of what it uncovers, and stayed a line where the object's
                    // edge was, one a frame, fading over UP_SAMPLES frames.)
                    gone = alive <= 0.0 && (was_moving || lum(abs(hm - clamp(hm, clo, chi))) > UP_STALE * lum(hm) + 0.01 / exposure_scale());
                    gone_moving = was_moving;
                }
            }
        }
    }
    // A locked sample's distance from the history's range is no finding (a lamp finer than a pixel lies above it
    // whenever a sample hits it).
    d *= 1.0 - locked(q);
    // (w: 1 gone, 2 gone with what was in front moving; its other half `dark`.)
    up_state[judged_slot(q)] = vec4<u32>(pack2x16float(d.xy), pack2x16float(vec2<f32>(d.z, l)), pack2x16float(vel), select(u32(gone), 2u, gone && gone_moving) | pack2x16float(vec2<f32>(0.0, min(0.01 / exposure_scale(), 6.0e4))));
}

// `reject`: per traced pixel, into `spec_pp`'s slot 0 (free once the specular filter is done; f16): the correction
// `upscale` adds to every output pixel's history here (linear RGB), and the share of that history to drop. The
// correction is the mean of the distances of the 5 x 5 samples around (binomial weights), as far as it is a finding. A
// traced sample is noisy: one bright sample of a lamp's light lies outside the history's range by more than the range,
// and its distance is no change of the picture. Noise is spread about zero and a change is one way, so the mean counts
// by how many of its own standard errors (the samples' scatter over the root of their number) it stands from zero:
// not under UP_FINDING, in full from UP_CERTAIN. A correction that is a large share of the colour drops the history
// too, as do samples that found none (asked of the nine nearest) and one whose history is of something gone.
// (Before, the mean of the nine nearest counted less half its scatter's share of it, about one standard error, and a
// bright sample or two among the nine passed for a change: the history was corrected by noise and dropped, anew every
// frame where the light is sparse. The change of a picture's 4 x 4 block means from a frame to the next, luma of 255,
// at 960 x 540 and half resolution on an M4, 2026-11-29, before / after / the scene's own (two offline renders a frame
// apart): a night street with a crowd, the camera drifting, 1.39 / 1.01 / 0.54; a hall of moving machines 1.20 / 0.85 /
// 0.52; a still room of lamps 0.043 / 0.033 / 0. With every sample four times over the rule before read 0.91 and 0.90
// to 1.00: the excess was the samples' noise. The thresholds were first 2 and 4, the highest at which what a moving
// object leaves behind was no worse (bench-object-ghosting: of sixteen moments fifteen as before or better, one 1.5 %
// more). They are 2.5 and 5 since 2026-12-01, for what the picture does while the camera moves, which those clips,
// their cameras all but still, do not show. Two scenes recorded in lockstep at 60 frames a second (1280 x 720, half
// resolution, an M4) while the camera turns at 40 degrees a second, strafes, orbits and stops from 8 m/s; the same
// measure over the six frames after a move ends, at 2 and 4 / 2.5 and 5 / 3 and 6 / under MetalFX's upscaler given the
// same denoised frames. The street, nothing in it moving: after the turn 0.63 / 0.43 / 0.34 / 0.38, the strafe 0.92 /
// 0.63 / 0.51 / 0.48, the stop 1.00 / 0.67 / 0.49 / 0.44, and before any move 0.18 / 0.13 / 0.12 / 0.30. The hall, its
// machines moving throughout: 1.95 / 1.52 / 1.29 / 1.13, 2.78 / 2.25 / 1.94 / 1.88, 2.38 / 1.96 / 1.73 / 2.16, and 1.65
// / 1.41 / 1.28 / 1.22. Against offline renders of nine moments of the hall's moves the picture's ΔE is within 0.05 of
// what it was (mid-turn 4.81 → 4.82, as the camera stops 5.65 → 5.67) and it has 1 to 5 % less of their detail
// (mid-turn 0.462 → 0.453). The three clips read 0.75, 0.72, 0.025. The price is what a moving object leaves behind: 3
// to 12 % more over the sixteen moments (5.9 % in the mean), its trails as long to within five pixels but for a thrown
// lamp's as it stops (259 → 275). At 3 and 6 that is 6 to 22 % more (11.2 %), and the lamp's trail a tenth of a second
// after its stop 95 pixels for 64. At 1.5 and 3 the street reads 1.61. A change keeps its sign from frame to frame and
// noise does not: within one frame they are told no further apart. Over 7 x 7 samples: the same as over 5 x 5. The
// frame's time is as it was, clips alternated.)
@compute @workgroup_size(8, 8, 1)
fn reject(@builtin(global_invocation_id) gid: vec3<u32>) {
    let iw = i32(L.isz.x);
    let ih = i32(L.isz.y);
    if (i32(gid.x) >= iw || i32(gid.y) >= ih) { return; }
    let q = gid.y * L.isz.x + gid.x;
    let jq = judged_at(q);
    if (jq.gone) {
        spec_store(0u, q, vec4<f32>(0.0, 0.0, 0.0, select(1.0, 2.0, jq.moved)));
        return;
    }
    let e = exposure_scale();
    var d1 = vec3<f32>(0.0);
    var x1 = 0.0;
    var x2 = 0.0;
    var level = 0.0;
    var wsum = 0.0;
    var wsq = 0.0;
    var wall = 0.0;
    var wfound = 0.0;
    for (var k = 0; k < 25; k++) {
        let dx = k % 5 - 2;
        let dy = k / 5 - 2;
        let qx = i32(gid.x) + dx;
        let qy = i32(gid.y) + dy;
        if (qx < 0 || qy < 0 || qx >= iw || qy >= ih) { continue; }
        // (Whether a sample found a history is asked of the nine nearest.)
        let adx = abs(dx);
        let ady = abs(dy);
        var w9 = 0.0;
        if (adx <= 1 && ady <= 1) { w9 = select(0.25, 0.5, adx == 0) * select(0.25, 0.5, ady == 0); }
        wall += w9;
        var j = jq;
        if (k != 12) { j = judged_at(u32(qy * iw + qx)); }
        if (j.lum < 0.0) { continue; }
        wfound += w9;
        let wt = atrous_w1d(adx) * atrous_w1d(ady);
        let hw = 1.0 / (1.0 + j.lum * e);
        let x = lum(j.d) * hw;
        d1 += j.d * wt;
        x1 += x * wt;
        x2 += x * x * wt;
        level += j.lum * hw * wt;
        wsum += wt;
        wsq += wt * wt;
    }
    var delta = vec3<f32>(0.0);
    var drop = 1.0;
    if (wsum > 0.0) {
        let mean = x1 / wsum;
        let n = wsum * wsum / max(wsq, 1e-12);
        let se = sqrt(max(x2 / wsum - mean * mean, 0.0) / max(n - 1.0, 1.0));
        let keep = clamp((abs(mean) / max(se, 1e-12) - UP_FINDING) / (UP_CERTAIN - UP_FINDING), 0.0, 1.0);
        delta = d1 / wsum * keep;
        var found = 0.0;
        if (wall > 0.0) { found = wfound / wall; }
        drop = clamp(abs(mean) * keep / (UP_REJECT * level / wsum + 0.01 / e), 0.0, 1.0) * found + (1.0 - found);
    }
    spec_store(0u, q, vec4<f32>(clamp(delta, vec3<f32>(-6.0e4), vec3<f32>(6.0e4)), drop));
}

// Colour history (linear, w = samples) at previous-frame output position (fx, fy): Catmull-Rom over 4 x 4 pixels
// (bilinear resampling every frame blurs while the view moves), held within the range of the four pixels around the
// position (the filter's negative lobes ring at strong edges).
fn up_history(fx: f32, fy: f32) -> vec4<f32> {
    let x1 = floor(fx);
    let y1 = floor(fy);
    let t = vec2<f32>(fx - x1, fy - y1);
    let wx = catrom(t.x);
    let wy = catrom(t.y);
    var h = vec4<f32>(0.0);
    var lo = vec4<f32>(1.0e30);
    var hi = vec4<f32>(-1.0e30);
    for (var j = 0; j < 4; j++) {
        let qy = u32(clamp(i32(y1) + j - 1, 0, i32(L.size.y) - 1));
        let wy_j = vec4_lane(wy, j);
        for (var i = 0; i < 4; i++) {
            let qx = u32(clamp(i32(x1) + i - 1, 0, i32(L.size.x) - 1));
            let v = color_hist[last_half(qy * L.size.x + qx)];
            h += v * (vec4_lane(wx, i) * wy_j);
            if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
                lo = min(lo, v);
                hi = max(hi, v);
            }
        }
    }
    return clamp(h, lo, hi);
}

// The temporal upscaler: the composed frame of the traced grid (fb, `compose`) to the output grid, one colour history. Each output pixel takes this frame's traced samples around it by their distance (the frame's jitter moves
// them), reprojects its history by the motion `judge` chose there, corrects and discounts that history by `reject`'s
// verdict, and blends by how near a sample came.
@compute @workgroup_size(8, 8, 1)
fn upscale(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = L.size.x;
    let h = L.size.y;
    if (gid.x >= w || gid.y >= h) { return; }
    let i = gid.y * w + gid.x;
    let iw = i32(L.isz.x);
    let ih = i32(L.isz.y);
    let up = vec2<f32>(f32(w), f32(h)) / vec2<f32>(f32(iw), f32(ih)); // output pixels a traced pixel
    // In traced-sample units: sample (qx, qy) sits at (qx, qy), this pixel's centre at rc.
    // 相同采样网格上，权重只取决于整数相对距离和本帧抖动。先把它加到
    // 数千像素的坐标再减去工作窗原点，会因浮点尾数不同产生分块依赖。
    let native_grid = all(L.size.xy == L.isz.xy);
    let origin = vec2<f32>(L.film.xy);
    let delta = vec2<f32>(0.5) - L.jit.xy;
    let rc = (vec2<f32>(gid.xy) + 0.5) / up - L.jit.xy;
    let bc = clamp(select(vec2<i32>(round(rc)), vec2<i32>(gid.xy) + vec2<i32>(round(delta)), native_grid), vec2<i32>(0), vec2<i32>(iw - 1, ih - 1));
    var sum = vec3<f32>(0.0);
    var wsum = 0.0;
    var xlo = vec3<f32>(1.0e30);
    var xhi = vec3<f32>(-1.0e30);
    // (A lock spares the output pixels at the thing it is for: where in its traced pixel that is, `Lock`; full within
    // LOCK_REACH output pixels, none half a pixel further.)
    var lock = 0.0;
    var shaded = 0.0;
    let centre = vec2<f32>(f32(gid.x), f32(gid.y)) + 0.5;
    for (var k = 0; k < 9; k++) {
        let qx = bc.x + k % 3 - 1;
        let qy = bc.y + k / 3 - 1;
        if (qx < 0 || qy < 0 || qx >= iw || qy >= ih) { continue; }
        let distance_px = vec2<f32>(vec2<i32>(qx, qy) - vec2<i32>(gid.xy));
        let d = select((vec2<f32>(f32(qx), f32(qy)) - rc) * up, distance_px - delta, native_grid);
        let wt = exp(-UP_SHARP * dot(d, d));
        let c = fb[u32(qy * iw + qx)].rgb;
        sum += c * wt;
        wsum += wt;
        xlo = min(xlo, c);
        xhi = max(xhi, c);
        let j = u32(qy * iw + qx);
        let at = ((vec2<f32>(f32(qx), f32(qy)) + origin) + unpack2x16float(up_state[this_half(j)].w)) * up - origin;
        lock = max(lock, locked(j) * clamp(LOCK_REACH + 0.5 - length(at - centre), 0.0, 1.0));
        // (A sample whose light changed lately, `track`, near enough to count: fully the frame it changed, less as its
        // flicker's count grows back to LIGHT_SETTLE.)
        if (L.mode.z != 0u && wt > 0.02) {
            shaded = max(shaded, clamp((LIGHT_SETTLE - unpack2x16float(up_state[this_half(j)].y).y) / (LIGHT_SETTLE - 1.0), 0.0, 1.0));
        }
    }
    let cur = select(fb[u32(bc.y * iw + bc.x)].rgb, sum / wsum, wsum > 1e-9);
    let conf = min(wsum, 1.0);
    // `reject`'s verdict, bilinear over the four traced pixels around; the motion `judge` chose at the nearest.
    let f0 = select(vec2<i32>(floor(rc)), vec2<i32>(gid.xy) + vec2<i32>(floor(delta)), native_grid);
    let ft = select(fract(rc), fract(delta), native_grid);
    var verdict = vec4<f32>(0.0);
    var vsum = 0.0;
    var gone_near = false;
    for (var k = 0; k < 4; k++) {
        let qx = f0.x + (k & 1);
        let qy = f0.y + (k >> 1u);
        if (qx < 0 || qy < 0 || qx >= iw || qy >= ih) { continue; }
        let bw = select(1.0 - ft.x, ft.x, (k & 1) == 1) * select(1.0 - ft.y, ft.y, (k >> 1u) == 1);
        let v = spec_load(0u, u32(qy * iw + qx));
        // (A history of something gone, `reject`'s drop 2, goes wherever its verdict reaches: blended with its
        // neighbours' it left part of a moving object's edge where the edge had been, a dashed line a frame.)
        gone_near = gone_near || (v.w > 1.5 && bw > 0.0);
        verdict += vec4<f32>(v.xyz, min(v.w, 1.0)) * bw;
        vsum += bw;
    }
    verdict = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), verdict / vsum, vsum > 1e-4);
    if (gone_near) { verdict = vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let vel = judged_at(u32(bc.y * iw + bc.x)).vel;
    var hist = vec4<f32>(0.0);
    if (L.size.w == 0u) {
        let hp = vec2<f32>(f32(gid.x), f32(gid.y)) - vel;
        if (hp.x > -0.5 && hp.y > -0.5 && hp.x < f32(w) - 0.5 && hp.y < f32(h) - 0.5) {
            if (vel.x == 0.0 && vel.y == 0.0) { hist = color_hist[last_half(i)]; } else { hist = up_history(hp.x, hp.y); }
        }
        if (non_finite(hist.rgb) || non_finite(vec3<f32>(hist.w))) { hist = vec4<f32>(0.0); }
    }
    var outc = cur;
    var count = conf;
    // In motion the history is resampled every frame, each time a little blurrier, and what it holds of another
    // surface (the band behind a moving edge reprojects by the edge's motion) nothing else removes: so, as the pixel's
    // speed nears UP_SPEED, it holds fewer samples (UE TSR's r.TSR.Velocity.WeightClampingSampleCount / PixelSpeed) and
    // is clamped into the range of this frame's nine samples (every temporal AA's rule; FSR 2's rectification), but for
    // a thin feature (`Lock`). Holding still it keeps both its length and the detail finer than a traced pixel, which
    // the clamp would cut. The orbit of Thames at 9 pixels a frame against offline (detail / trail px): neither
    // 0.48 / 49, the clamp 0.45 / 36, 4 samples 0.57 / 37, both 0.53 / 31.
    let moving = clamp(length(vel) / UP_SPEED, 0.0, 1.0);
    // 固定传感器上抖动只改变亚像素采样点，不是物体消失。每帧 fb 已经过分量重建和
    // 直射/发光合成。原生像素内用自身的 box 足迹，不把相邻像素的灯光铺到暗边。
    // w > UP_SAMPLES 标识连续静止的帧龄，而非路径样本数；运动历史不参与静态平均。
    let stationary = native_grid && L.lt.z != 0u && L.mode.z == 0u && sample_vel[i].w == 0.0 && all(vel == vec2<f32>(0.0));
    let kept = min(hist.w, UP_SAMPLES) * (1.0 - verdict.w);
    if (stationary) {
        let n = min(max(hist.w - UP_SAMPLES, 0.0) + 1.0, max(L.misc.y, 1.0));
        // 当前帧权重与帧序号成正比：早期缓存和导向尚未稳定，不能给首帧长期等权。
        outc = mix(hist.rgb, fb[i].rgb, 2.0 / (n + 1.0));
        count = UP_SAMPLES + n;
    } else if (kept > 0.0) {
        var hc = max(hist.rgb + verdict.xyz, vec3<f32>(0.0));
        // (And where the light changed among the samples around: the history is of the light before.)
        hc = mix(hc, clamp(hc, xlo, xhi), max(moving, shaded) * (1.0 - lock));
        // (While the lighting changes it holds UP_LIVE, but for a thin feature.)
        var rest = UP_SAMPLES;
        if (L.mode.z != 0u) { rest = mix(UP_LIVE, UP_SAMPLES, lock); }
        let most = min(mix(rest, UP_MOVING, moving), mix(UP_SAMPLES, UP_REACTIVE, clamp(sample_vel[u32(bc.y * iw + bc.x)].w, 0.0, 1.0)));
        count = min(kept + conf, most);
        let a = clamp(conf / max(count, 1e-4), 0.0, 1.0);
        outc = mix(hc, cur, a);
    }
    let lin = finite_or_zero(max(outc, vec3<f32>(0.0)));
    color_hist[this_half(i)] = vec4<f32>(lin, count);
    // The image: into fa, or into sb for depth of field / motion blur to read (w: the CoC of the nearest sample's depth).
    let img = vec4<f32>(lin, dof_coc(sample_vel[u32(bc.y * iw + bc.x)].z));
    if (L.misc2.z > 0.0 || L.dof.x > 0.0) { sb[i] = img; } else { fa[i] = img; }
}

// The output's history where the output is composed from its own guides (`gcompose`; live/frame.rs `decoupled`), in
// place of `upscale`: every pixel has a composition of its own each frame, on this frame's surfaces and by the
// denoised lighting, so there are no samples to gather. What judges the history stays (`track`, `judge`, `reject`:
// a traced sample's flicker, its distance from the history, the verdict of the samples around together): measured
// without them on 2026-12-04, what a moving object leaves behind was 28 % further from its settled frame than with
// the upscaler (for 18 % nearer with them) and a lamp's bounce took four times as long to settle. A thing thinner
// than two pixels is the output grid's own to keep (`Thin`): the traced samples do not move and see such a thing
// always or never, so the upscaler's locks, which those samples' emission finds, say nothing here.
// - The motion is the one `judge` chose at the nearest traced sample, or a thin thing's own; the history is
//   corrected and discounted by `reject`'s verdict between the four around, as `upscale` takes it.
// - A frame weighs G_REST by the guide sample's distance from the pixel's centre (the upscaler's kernel) at rest,
//   where the history holds UP_SAMPLES: as many frames as the upscaler's does. A pixel that moves takes whole
//   frames (G_MOVING) into its UP_MOVING samples: the composition is this frame's surfaces at the output's
//   resolution and has nothing of a resampled history's blur, so the shorter history shows more (Bistro walking,
//   detail against offline: 0.46 for 0.41 with the weight at rest, 0.54 with whole frames, flicker after a move no
//   higher). At rest whole frames flicker as the upscaler does (Bistro held, 4 x 4 change 0.144 for 0.046).
// - While the scene's lighting changes (L.mode.z) the history's level over nine pixels follows the composition's by
//   G_FOLLOW a frame (means by 1 2 1 each way: with a plain mean, whose response is negative at some frequencies,
//   the correction fed those until the picture burst). What differs between the two at that scale is the light,
//   not the sampling, and the history is sharper than the upscaler's, so a traced sample falls outside its range
//   less often and `judge` finds a slow change later (a city at dusk read 1.12 of offline's light for the
//   upscaler's 1.09; with this 1.07). Not otherwise, and no faster: the composition's own slow noise comes through
//   by the same gain (Bistro held, a tenth a frame: 4 x 4 change 0.41 for 0.046; a jump rule on one frame's
//   difference lets a bright outlier through as a lamp switched on: 1.09).
const G_REST: f32 = 0.42;
const G_MOVING: f32 = 1.0;
const G_FOLLOW: f32 = 0.03;
@compute @workgroup_size(8, 8, 1)
fn gupscale(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = L.size.x;
    let h = L.size.y;
    if (gid.x >= w || gid.y >= h) { return; }
    let i = gid.y * w + gid.x;
    let iw = i32(L.isz.x);
    let ih = i32(L.isz.y);
    let up = vec2<f32>(f32(w), f32(h)) / vec2<f32>(f32(iw), f32(ih));
    let g = gout[i];
    let cur = g.rgb;
    var xlo = vec3<f32>(1.0e30);
    var xhi = vec3<f32>(-1.0e30);
    var coarse = vec3<f32>(0.0);
    // Thin (`Thin`): this pixel's guide is nearer than both of some pair of opposite neighbours' (`far`), and no 2 x 2
    // block of the nine is like it (`like`). (The guides' distances, the sky the farthest. Two masks and no array
    // of the nine: with one, the pass took 1.29 ms for 1.09 at 1280 x 720 on an M4 while the camera moves.)
    let own = select(1.0e29, abs(g.w), g.w != 0.0);
    var like = 0u;
    var far = 0u;
    for (var k = 0; k < 9; k++) {
        let ox = k % 3 - 1;
        let oy = k / 3 - 1;
        let x = clamp(i32(gid.x) + ox, 0, i32(w) - 1);
        let y = clamp(i32(gid.y) + oy, 0, i32(h) - 1);
        var c9 = g;
        if (k != 4) { c9 = gout[u32(y) * w + u32(x)]; }
        xlo = min(xlo, c9.rgb);
        xhi = max(xhi, c9.rgb);
        coarse += c9.rgb * f32((2 - abs(ox)) * (2 - abs(oy)));
        let d = select(1.0e29, abs(c9.w), c9.w != 0.0);
        if (max(d, own) < (1.0 + THIN_FRONT) * min(d, own)) { like |= 1u << u32(k); }
        if ((1.0 + THIN_FRONT) * own < d) { far |= 1u << u32(k); }
    }
    coarse /= 16.0;
    // (Not on a surface that moves by itself.)
    let still = g.w >= 0.0;
    let across = (far & (((far >> 8u) & 1u) | ((far >> 6u) & 2u) | ((far >> 4u) & 4u) | ((far >> 2u) & 8u))) != 0u;
    let seen = still && own < 1.0e29 && across && (like & 27u) != 27u && (like & 54u) != 54u && (like & 216u) != 216u && (like & 432u) != 432u;
    // The thin thing here: the one this pixel's guide saw, else the one that came to it (`gcarry`) if it lies in front
    // of what the pixel sees.
    // (`at`: where it is, output pixels, a pixel's centre at + 0.5. `around`: one is among the nine pixels now, in
    // front of what this pixel sees or not.)
    var thing = Thin(0.0, 0u, vec2<f32>(0.0));
    var record = 0u;
    var around = seen;
    if (seen) {
        thing = Thin(own, THIN_LIFE, vec2<f32>(gid.xy) + L.jit.zw);
        record = thin_pack(own, THIN_LIFE, L.jit.zw);
    } else if (L.size.w == 0u) {
        let near = atomicLoad(&thin[2u * w * h + i]);
        if (near != 0u) {
            around = true;
            let c = thin_unpack(near);
            if (still && c.t * (1.0 + THIN_FRONT) < own) {
                thing = Thin(c.t, c.life, vec2<f32>(gid.xy) + c.at);
                // (The record stays with the pixel the thing lies in.)
                if (all(c.at >= vec2<f32>(0.0)) && all(c.at < vec2<f32>(1.0))) { record = near; }
            }
        }
    }
    if (atomicLoad(&thin[this_half(i)]) != record) {
        atomicStore(&thin[this_half(i)], record);
    }
    // (In full for the first half of its life, fading over the second, as a lock.)
    let lock = select(0.0, clamp(2.0 * f32(thing.life) / f32(THIN_LIFE), 0.0, 1.0), thing.t > 0.0);
    // The traced sample nearest the pixel: its reactive mask, its depth for the circle of confusion, the motion
    // `judge` chose there; `reject`'s verdict between the four around (`upscale`'s reading of both).
    let rc = (vec2<f32>(gid.xy) + 0.5) / up - L.jit.xy;
    let bc = clamp(vec2<i32>(round(rc)), vec2<i32>(0), vec2<i32>(iw - 1, ih - 1));
    let bq = u32(bc.y * iw + bc.x);
    let f0 = vec2<i32>(floor(rc));
    let ft = rc - floor(rc);
    var verdict = vec4<f32>(0.0);
    var vsum = 0.0;
    var gone_near = false;
    var shaded = 0.0;
    for (var k = 0; k < 4; k++) {
        let qx = f0.x + (k & 1);
        let qy = f0.y + (k >> 1u);
        if (qx < 0 || qy < 0 || qx >= iw || qy >= ih) { continue; }
        let bw = select(1.0 - ft.x, ft.x, (k & 1) == 1) * select(1.0 - ft.y, ft.y, (k >> 1u) == 1);
        let j = u32(qy * iw + qx);
        let v = spec_load(0u, j);
        gone_near = gone_near || (v.w > 1.5 && bw > 0.0);
        verdict += vec4<f32>(v.xyz, min(v.w, 1.0)) * bw;
        vsum += bw;
        // (A sample whose light changed lately, `track`: the history is of the light before.)
        if (L.mode.z != 0u && bw > 0.02) { shaded = max(shaded, clamp((LIGHT_SETTLE - unpack2x16float(up_state[this_half(j)].y).y) / (LIGHT_SETTLE - 1.0), 0.0, 1.0)); }
    }
    verdict = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), verdict / vsum, vsum > 1e-4);
    // (A thin thing the traced samples saw a frame ago and miss now is not gone: its record says where it is.)
    if (gone_near && lock < 0.5) { verdict = vec4<f32>(0.0, 0.0, 0.0, 1.0); }
    let judged = judged_at(bq);
    var vel = judged.vel;
    if (thing.t > 0.0 && camera_moves()) {
        // (The thing's own motion, by its distance: what is behind it moves otherwise.)
        let pv = prev_pixel(L.cur.pos.xyz + ray_dir(L.cur, thing.at.x, thing.at.y) * thing.t);
        if (pv.z > 0.0) { vel = clamp(thing.at - 0.5 - pv.xy, vec2<f32>(-2048.0), vec2<f32>(2048.0)); }
    }
    var hist = vec4<f32>(0.0);
    if (L.size.w == 0u) {
        let hp = vec2<f32>(f32(gid.x), f32(gid.y)) - vel;
        if (hp.x > -0.5 && hp.y > -0.5 && hp.x < f32(w) - 0.5 && hp.y < f32(h) - 0.5) {
            if (vel.x == 0.0 && vel.y == 0.0) { hist = color_hist[last_half(i)]; } else { hist = up_history(hp.x, hp.y); }
        }
        if (non_finite(hist.rgb) || non_finite(vec3<f32>(hist.w))) { hist = vec4<f32>(0.0); }
        // A thing that has gone on: none around now, one around where the history comes from, and a colour there
        // that this frame's compositions do not explain (`judge`'s rule for what is gone, UP_STALE).
        if (hist.w > 0.0 && !around && L.state.w != 0u && lum(abs(hist.rgb - clamp(hist.rgb, xlo, xhi))) > UP_STALE * lum(hist.rgb) + judged.dark) {
            let hq = vec2<i32>(round(hp));
            var was = false;
            for (var k = 0; k < 9; k++) {
                let x = hq.x + k % 3 - 1;
                let y = hq.y + k / 3 - 1;
                if (x < 0 || y < 0 || x >= i32(w) || y >= i32(h)) { continue; }
                was = was || atomicLoad(&thin[last_half(u32(y) * w + u32(x))]) != 0u;
            }
            if (was) { verdict = vec4<f32>(0.0, 0.0, 0.0, 1.0); }
        }
        if (hist.w > 0.0 && L.mode.z != 0u) {
            let hq = vec2<i32>(round(hp));
            var hm = vec3<f32>(0.0);
            var hn = 0.0;
            for (var k = 0; k < 9; k++) {
                let x = hq.x + k % 3 - 1;
                let y = hq.y + k / 3 - 1;
                if (x < 0 || y < 0 || x >= i32(w) || y >= i32(h)) { continue; }
                let hv = color_hist[last_half(u32(y) * w + u32(x))];
                if (hv.w <= 0.0 || non_finite(hv.rgb)) { continue; }
                let b9 = f32((2 - abs(k % 3 - 1)) * (2 - abs(k / 3 - 1)));
                hm += hv.rgb * b9;
                hn += b9;
            }
            if (hn > 15.5) {
                hist = vec4<f32>(max(hist.rgb + G_FOLLOW * (coarse - hm / hn), vec3<f32>(0.0)), hist.w);
            }
        }
    }
    let moving = clamp(length(vel) / UP_SPEED, 0.0, 1.0);
    let dj = L.jit.zw - 0.5;
    let conf = mix(G_REST * exp(-UP_SHARP * dot(dj, dj)), G_MOVING, moving);
    var outc = cur;
    var count = conf;
    let kept = min(hist.w, UP_SAMPLES) * (1.0 - verdict.w);
    if (kept > 0.0) {
        var hc = max(hist.rgb + verdict.xyz, vec3<f32>(0.0));
        // (Not at a thin thing: the one no guide saw this frame is still there.)
        hc = mix(hc, clamp(hc, xlo, xhi), max(moving, shaded) * (1.0 - lock));
        var rest = UP_SAMPLES;
        if (L.mode.z != 0u) { rest = mix(UP_LIVE, UP_SAMPLES, lock); }
        let most = min(mix(rest, UP_MOVING, moving), mix(UP_SAMPLES, UP_REACTIVE, clamp(sample_vel[bq].w, 0.0, 1.0)));
        count = min(kept + conf, most);
        outc = mix(hc, cur, clamp(conf / max(count, 1e-4), 0.0, 1.0));
    }
    let lin = finite_or_zero(max(outc, vec3<f32>(0.0)));
    color_hist[this_half(i)] = vec4<f32>(lin, count);
    let img = vec4<f32>(lin, dof_coc(sample_vel[bq].z));
    if (L.misc2.z > 0.0 || L.dof.x > 0.0) { sb[i] = img; } else { fa[i] = img; }
}
