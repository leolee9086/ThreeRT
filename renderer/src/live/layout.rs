//! The live passes' layout. What live.wgsl declares is read from it when the crate is built (build.rs, with naga:
//! `BINDINGS`, each binding's name, number, kind and element stride; `ENTRY_POINTS`, the bindings each entry point
//! uses); here is only what the shader cannot say: what each binding is bound to and how many elements a buffer of
//! the passes' own holds (`RESOURCES`), and the passes' order and the grid each runs over (`PASSES`). `check` holds
//! the two to each other (a unit test, and every view as it starts). Each pass binds what its entry point uses, and
//! none more than a browser's eight storage buffers (the test below), so a page binds them as they are natively. A buffer
//! or a pass more: its declaration or entry point in live.wgsl, a line here.

/// A binding live.wgsl declares.
pub(super) struct Binding {
    pub(super) name: &'static str,
    pub(super) binding: u32,
    pub(super) kind: Kind,
}

pub(super) enum Kind {
    Uniform,
    /// An array: its element's stride, and its length if the shader fixes it (else 0).
    Storage { read_only: bool, stride: u64, len: u64 },
    Texture(wgpu::TextureViewDimension),
    Sampler,
}

include!(concat!(env!("OUT_DIR"), "/live_layout.rs"));

/// What a binding is bound to.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Res {
    /// A buffer of the passes' own, of this many elements.
    Own(Count),
    /// The frame's parameters (`LiveParams`).
    Params,
    /// The trace's samples (the scene's accumulation buffer).
    Samples,
    /// What the kernel leaves for the passes (`gpu::KernelBufs`): the specular-lobe rays, the motion, the direct light.
    KernelRefl,
    KernelMotion,
    KernelDirect,
    /// For `light_tiles`: the kernel's direct buffer again (the pixels' reports; bound as the lists are, read-write)
    /// and the light tiles' lists it writes (`gpu::KernelBufs::lists`).
    KernelReports,
    KernelLists,
    /// The tonemap LUT and its sampler.
    Lut,
    LutSampler,
    /// The procedural lens-dirt mask (`post::lens_dirt_mask`) and its repeating sampler.
    DirtTex,
    DirtSampler,
}

/// How many elements a buffer holds, for an output of w x h pixels (a traced grid is at most that).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Count {
    /// That many per output pixel (2: a lasting buffer's halves, or two slots).
    Pixels(u64),
    /// One per texel of the quarter-resolution grid.
    Quarter,
    /// One per texel of the bloom pyramid (`post::bloom_texels`).
    Bloom,
    /// The length the shader gives the array.
    Declared,
}

/// Each binding's resource, by the name live.wgsl gives it.
pub(super) const RESOURCES: &[(&str, Res)] = &[
    ("L", Res::Params),
    ("sample_px", Res::Samples),
    ("diffuse_hist", Res::Own(Count::Pixels(2))),
    ("color_hist", Res::Own(Count::Pixels(2))),
    ("gbuffer", Res::Own(Count::Pixels(2))),
    ("spec_hist", Res::Own(Count::Pixels(2))),
    ("diffuse_mom", Res::Own(Count::Pixels(2))),
    ("diffuse_fast", Res::Own(Count::Pixels(2))),
    ("up_state", Res::Own(Count::Pixels(2))),
    ("sample_vel", Res::Own(Count::Pixels(1))),
    ("out_px", Res::Own(Count::Pixels(1))),
    ("lut", Res::Lut),
    ("lut_samp", Res::LutSampler),
    ("ae_bins", Res::Own(Count::Declared)),
    ("ae_state", Res::Own(Count::Declared)),
    ("lumq", Res::Own(Count::Quarter)),
    ("lumb", Res::Own(Count::Quarter)),
    ("fa", Res::Own(Count::Pixels(1))),
    ("fb", Res::Own(Count::Pixels(1))),
    ("bloom_a", Res::Own(Count::Bloom)),
    ("spec_pp", Res::Own(Count::Pixels(2))),
    ("sb", Res::Own(Count::Pixels(1))),
    ("refl_in", Res::KernelRefl),
    ("refl_res", Res::Own(Count::Pixels(1))),
    ("motion_in", Res::KernelMotion),
    ("direct_in", Res::KernelDirect),
    ("light_rw", Res::KernelReports),
    ("light_lists", Res::KernelLists),
    ("lock_fwd", Res::Own(Count::Pixels(1))),
    ("gout", Res::Own(Count::Pixels(1))),
    ("thin", Res::Own(Count::Pixels(3))),
    ("dirt_tex", Res::DirtTex),
    ("dirt_samp", Res::DirtSampler),
];

/// The grid a pass runs over, in invocations (workgroups of 8 x 8).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Grid {
    /// The traced grid.
    Traced,
    /// The previous frame's traced grid.
    PrevTraced,
    /// The output grid.
    Output,
    /// A quarter of it each way.
    Quarter,
    /// Level j of the bloom pyramid (`post::bloom_dim`: 0 the quarter grid, each next one half of it).
    Bloom(usize),
    /// Its 16 x 16 tiles.
    Tiles16,
    /// The light tiles' entries (`light_tiles`: a workgroup a tile, of a grid one tile wider than the traced one).
    LightTiles,
    /// One workgroup.
    One,
}

/// The passes, in the order a frame runs them (live.wgsl's buffer table says which share a buffer when).
pub(super) const PASSES: &[(&str, Grid)] = &[
    ("light_tiles", Grid::LightTiles),
    ("refl", Grid::Traced),
    ("dstemporal", Grid::Traced),
    ("dtemporal", Grid::Traced),
    ("atrous0", Grid::Traced),
    ("atrous1", Grid::Traced),
    ("atrous2", Grid::Traced),
    ("atrous3", Grid::Traced),
    ("atrous4", Grid::Traced),
    ("stemporal", Grid::Traced),
    ("sfilt0", Grid::Traced),
    ("sfilt1", Grid::Traced),
    ("sfilt2", Grid::Traced),
    ("lock_carry", Grid::PrevTraced),
    ("compose_track", Grid::Traced),
    ("compose", Grid::Traced),
    ("gcompose", Grid::Output),
    ("track", Grid::Traced),
    ("judge", Grid::Traced),
    ("reject", Grid::Traced),
    ("gcarry", Grid::Output),
    ("gupscale", Grid::Output),
    ("upscale", Grid::Output),
    ("dof_tiles", Grid::Tiles16),
    ("dof", Grid::Output),
    ("mblur", Grid::Output),
    ("lum_down", Grid::Quarter),
    ("exposure", Grid::One),
    ("lum_blur", Grid::Quarter),
    ("bloom_down1", Grid::Bloom(1)),
    ("bloom_down2", Grid::Bloom(2)),
    ("bloom_down3", Grid::Bloom(3)),
    ("bloom_down4", Grid::Bloom(4)),
    ("bloom_down5", Grid::Bloom(5)),
    ("bloom_wide_rows", Grid::Bloom(5)),
    ("bloom_wide", Grid::Bloom(5)),
    ("bloom_up4", Grid::Bloom(4)),
    ("bloom_up3", Grid::Bloom(3)),
    ("bloom_up2", Grid::Bloom(2)),
    ("bloom_up1", Grid::Bloom(1)),
    ("bloom_up0", Grid::Bloom(0)),
    ("view_raw", Grid::Output),
    ("view_hdr", Grid::Output),
    ("view_sample", Grid::Output),
    ("post", Grid::Output),
];

pub(super) fn display_pass(name: &str) -> bool {
    PASSES.iter().skip_while(|p| p.0 != "lum_down").any(|p| p.0 == name)
}

/// The passes of the view modes (`LiveParams::mode`.x above 0): a frame in the lit picture does not run them (the
/// per-pass profile times an empty pass for each, to keep its timestamps in `PASSES`' order).
pub(super) const VIEW_MODE_PASSES: &[&str] = &["view_raw", "view_hdr", "view_sample"];

/// The output grid's own composition and its history (frame.rs `decoupled`): run only when the guides are traced
/// for them; and the passes they stand in for (the upscaler, and the thin features' locks, which it alone reads).
pub(super) const DECOUPLED_PASSES: &[&str] = &["gcompose", "gcarry", "gupscale"];
pub(super) const DECOUPLED_SKIPS: &[&str] = &["lock_carry", "upscale"];

/// The light tiles' pass: run only in a scene whose local lights are resampled (more than the kernel sums exactly).
pub(super) const LIGHT_TILES_PASS: &str = "light_tiles";

/// Passes compiled and dispatched only on `gpu::PipelineTier::Native`: allowed up to `merged::NATIVE_STORAGE_BUFFERS`
/// storage buffers a stage and omitted on `PipelineTier::WebCompat`.
pub(super) const NATIVE_ONLY_PASSES: &[&str] = &["dstemporal", "compose_track"];

include!("fused_table.rs");

/// Passes fused on the native tier: each runs its parts one after the other in one invocation, in their order, and
/// stands in for them where it runs. Their entry points are written when the crate is built (build.rs
/// `fused_source`), from copies of the parts' own bodies: the parts' pipelines are compiled from their entry points
/// as they are, and the fused pass does what they do. Why it pays: the passes after the trace are bound by memory,
/// not arithmetic (an M6's `gcompose` cut to one 32-byte read and a 16-byte write still took 0.80 of its 0.87 ms), and
/// the parts each stream the trace's 80-byte samples; fused, the later parts find the sample in the cache.
/// A part may read of another part's outputs its own sample's alone, through every function it calls: another
/// sample's is written by another invocation, before or after this one reads it.
/// - `dstemporal`: of `dtemporal`'s outputs `stemporal` reads only its own sample's (the drift left in `diffuse_mom`),
///   `dtemporal` reads nothing `stemporal` writes, and the previous frame's halves they read are not written this
///   frame. `stemporal` runs before the à-trous passes instead of after them, which share no buffer with it. `refl`
///   is not a part: where `stemporal` holds an animated surface's history to the frame (`spec_sample`), it reads
///   the eight samples around its own in `refl_res`, which `refl` must have written for the whole grid by then.
///   Fused with `refl` it read some of them a frame old, as the invocations fell (2026-12: a polished floor of
///   changing power, 12 runs, 6 pictures).
/// - `compose_track`: `track` reads of `compose`'s outputs only its own sample's (`fb`, `sample_vel`); it runs before
///   `gcompose` instead of after it, which shares no buffer `track` writes. It runs where every part would (a part a
/// reconstruction or the decoupled output skips runs alone, as do all parts on `WebCompat` and under
/// `THREERT_FUSE=0`). A fused pass sits in `PASSES` at its first part's place; its parts write the same as apart.
pub(super) const FUSED: &[(&str, &[&str])] = FUSED_PASSES;

/// The parts of fused pass `name` (None: not a fused pass).
pub(super) fn fused_parts(name: &str) -> Option<&'static [&'static str]> {
    FUSED.iter().find(|f| f.0 == name).map(|f| f.1)
}

/// The fused pass that pass `name` is a part of.
pub(super) fn fused_into(name: &str) -> Option<&'static str> {
    FUSED.iter().find(|f| f.1.contains(&name)).map(|f| f.0)
}

/// Whether pass `name` is dispatched, given whether each pass would run unfused (`base`) and whether this frame fuses
/// (`fuse`: the native tier, `THREERT_FUSE` not 0).
pub(super) fn runs_fused(name: &str, fuse: bool, base: impl Fn(&str) -> bool) -> bool {
    let whole = |f: &str| fuse && fused_parts(f).is_some_and(|parts| parts.iter().all(|p| base(p)));
    match fused_parts(name) {
        Some(_) => whole(name),
        None => base(name) && !fused_into(name).is_some_and(whole),
    }
}

pub(super) fn is_native_pass(name: &str) -> bool {
    NATIVE_ONLY_PASSES.contains(&name)
}

pub(super) fn pass_storage_limit(native_pass: bool) -> u32 {
    if native_pass { crate::merged::NATIVE_STORAGE_BUFFERS } else { crate::merged::STORAGE_BUFFERS }
}

impl Grid {
    /// Invocations, for an output of `out`, a traced grid of `traced` and the previous frame's `prev`.
    pub(super) fn size(self, out: (u32, u32), traced: (u32, u32), prev: (u32, u32)) -> (u32, u32) {
        match self {
            Grid::Traced => traced,
            Grid::PrevTraced => (prev.0.max(1), prev.1.max(1)),
            Grid::Output => out,
            Grid::Quarter => (out.0.div_ceil(4), out.1.div_ceil(4)),
            Grid::Bloom(j) => crate::post::bloom_dim(out.0, out.1, j),
            Grid::Tiles16 => (out.0.div_ceil(16), out.1.div_ceil(16)),
            Grid::LightTiles => (light_tiles(traced.0) * 8, light_tiles(traced.1) * 8),
            Grid::One => (8, 8),
        }
    }
}

/// Light tiles across `n` traced pixels: 8 pixels each, and one more for the grid's offset.
pub(super) fn light_tiles(n: u32) -> u32 {
    n.div_ceil(8) + 1
}

/// The vec4s of the light tiles' lists for an output of `w` x `h`: 64 a tile.
pub(super) fn light_lists(w: u32, h: u32) -> u32 {
    light_tiles(w) * light_tiles(h) * 64
}

/// The binding live.wgsl gives `name`.
pub(super) fn binding(name: &str) -> &'static Binding {
    BINDINGS.iter().find(|b| b.name == name).unwrap_or_else(|| panic!("live.wgsl binds no `{name}`"))
}

/// The resource of a binding.
pub(super) fn resource(b: &Binding) -> Res {
    RESOURCES.iter().find(|r| r.0 == b.name).unwrap_or_else(|| panic!("live.wgsl binds `{}` (binding {}): it has no line in RESOURCES", b.name, b.binding)).1
}

/// The bindings the entry point `name` uses.
pub(super) fn uses(name: &str) -> &'static [u32] {
    ENTRY_POINTS.iter().find(|e| e.0 == name).unwrap_or_else(|| panic!("live.wgsl has no entry point `{name}`")).1
}

/// The table and the shader agree: every binding has a resource that fits its kind and every resource a binding,
/// every entry point is a pass and every pass an entry point, each once.
pub(super) fn check() {
    let mut problems = vec![];
    for b in BINDINGS {
        match RESOURCES.iter().filter(|r| r.0 == b.name).count() {
            1 => {}
            0 => problems.push(format!("`{}` (binding {}) has no line in RESOURCES", b.name, b.binding)),
            _ => problems.push(format!("`{}` has several lines in RESOURCES", b.name)),
        }
    }
    for (name, res) in RESOURCES {
        let Some(b) = BINDINGS.iter().find(|b| b.name == *name) else {
            problems.push(format!("RESOURCES names `{name}`, which live.wgsl does not bind"));
            continue;
        };
        let fits = match (res, &b.kind) {
            (Res::Params, Kind::Uniform) | (Res::Lut | Res::DirtTex, Kind::Texture(_)) | (Res::LutSampler | Res::DirtSampler, Kind::Sampler) => true,
            (Res::Samples | Res::KernelRefl | Res::KernelMotion | Res::KernelDirect, Kind::Storage { read_only, .. }) => *read_only,
            (Res::KernelReports | Res::KernelLists, Kind::Storage { read_only, .. }) => !*read_only,
            (Res::Own(Count::Declared), Kind::Storage { len, .. }) => *len > 0,
            (Res::Own(_), Kind::Storage { len, .. }) => *len == 0,
            _ => false,
        };
        if !fits {
            problems.push(format!("`{name}`: {res:?} for a binding that is not one"));
        }
    }
    for (name, _) in ENTRY_POINTS {
        match PASSES.iter().filter(|p| p.0 == *name).count() {
            1 => {}
            0 => problems.push(format!("live.wgsl's entry point `{name}` is not in PASSES")),
            _ => problems.push(format!("`{name}` is in PASSES more than once")),
        }
    }
    for (name, _) in PASSES {
        if !ENTRY_POINTS.iter().any(|e| e.0 == *name) {
            problems.push(format!("PASSES names `{name}`, which live.wgsl has no entry point for"));
        }
    }
    assert!(problems.is_empty(), "the live passes' layout (live/layout.rs) and live.wgsl disagree:\n  {}", problems.join("\n  "));
}

/// The storage buffers pass `name` binds.
pub(super) fn storage_count(name: &str) -> usize {
    uses(name).iter().filter(|&&b| BINDINGS.iter().any(|x| x.binding == b && matches!(x.kind, Kind::Storage { .. }))).count()
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_table_and_the_shader_agree() {
        super::check();
    }

    /// Shared passes bind at most the storage buffers a browser gives a stage (WebGPU's default: merged.rs
    /// `STORAGE_BUFFERS`); native-only passes (`NATIVE_ONLY_PASSES`) may bind up to `NATIVE_STORAGE_BUFFERS` and are
    /// omitted on `PipelineTier::WebCompat`.
    #[test]
    fn every_pass_fits_a_browser() {
        let over: Vec<String> = super::PASSES
            .iter()
            .map(|p| (p.0, super::storage_count(p.0), super::pass_storage_limit(super::is_native_pass(p.0))))
            .filter(|p| p.1 as u32 > p.2)
            .map(|p| format!("{} {} > {}", p.0, p.1, p.2))
            .collect();
        assert!(over.is_empty(), "passes over their tier's storage-buffer limit: {over:?}");
    }

    /// A fused pass is native-only, stands where its first part does with its parts after it in order, and runs
    /// exactly when its parts would not: every pass of a frame runs once, fused or apart.
    #[test]
    fn fused_passes_stand_in_for_their_parts() {
        let at = |n: &str| super::PASSES.iter().position(|p| p.0 == n).unwrap_or_else(|| panic!("{n} not in PASSES"));
        for (f, parts) in super::FUSED {
            assert!(super::is_native_pass(f), "{f} binds more than a browser allows: native-only");
            assert!(parts.len() >= 2 && at(f) + 1 == at(parts[0]), "{f} stands just before its first part");
            assert!(parts.windows(2).all(|w| at(w[0]) < at(w[1])), "{f}'s parts are in PASSES order");
            assert!(parts.iter().all(|p| super::PASSES[at(p)].1 == super::PASSES[at(f)].1), "{f} runs over its parts' grid");
        }
        for skipped in [None, Some("refl"), Some("track"), Some("compose")] {
            let base = |n: &str| Some(n) != skipped;
            for fuse in [false, true] {
                for (f, parts) in super::FUSED {
                    let fused = super::runs_fused(f, fuse, base);
                    for p in *parts {
                        // Each part runs once (in the fused pass or alone) where it would, and not otherwise.
                        assert_eq!(fused as u32 + super::runs_fused(p, fuse, base) as u32, base(p) as u32, "{p} (fuse {fuse}, skipped {skipped:?})");
                    }
                    assert_eq!(fused, fuse && skipped.is_none_or(|s| !parts.contains(&s)));
                }
            }
        }
    }

    #[test]
    fn native_pass_budget_is_decoupled_from_browser_limit() {
        assert_eq!(super::pass_storage_limit(false), crate::merged::STORAGE_BUFFERS);
        assert_eq!(super::pass_storage_limit(true), crate::merged::NATIVE_STORAGE_BUFFERS);
        assert!(crate::merged::NATIVE_STORAGE_BUFFERS >= 16);
    }

    #[test]
    fn live_source_validates_with_and_without_subgroups() {
        use naga::valid::{Capabilities, ValidationFlags, Validator};
        let no_sg = Capabilities::all() - Capabilities::SUBGROUP - Capabilities::SUBGROUP_BARRIER;
        for (subgroups, caps) in [(false, no_sg), (true, Capabilities::all())] {
            let src = super::super::targets::live_source_for(subgroups);
            let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("subgroups={subgroups}: {}", e.emit_to_string(&src)));
            Validator::new(ValidationFlags::all(), caps)
                .validate(&m)
                .unwrap_or_else(|e| panic!("subgroups={subgroups}: {}", e.emit_to_string(&src)));
        }
    }
}
