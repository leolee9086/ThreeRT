# wgpu-hal 30.0.1, patched for ThreeRT

This is `wgpu-hal 30.0.1` from crates.io (MIT OR Apache-2.0, licenses beside this file) with two additions:
**hardware display-compositor timed presentation (`Surface::supports_timed_present` and `Queue::present_after`)**, paired
with `third_party/wgpu-core` and `third_party/wgpu` through `[patch.crates-io]` in `renderer/Cargo.toml`.

The Vulkan device also exposes `local_memory_headroom()` for native film scheduling. It only reads the
existing `VK_EXT_memory_budget` snapshot on the largest local heap. Unsupported or driver-disabled
extensions return `None`; no thresholds, allocation policy, feature flags or native handles change.

## Windows native Vulkan acquisition (ThreeRT #488 backport)

After configuring the surface, `Surface::set_acquire_budget` limits the timeout arguments for semaphore reuse, image acquisition and image readiness to one shared budget per call. Reapply after reconfiguration. With no budget set, wait arguments remain unchanged. A readiness timeout preserves the image and semaphore slot until the next call; teardown must drain an outstanding presentation-engine fence before freeing those objects. No wall-clock guarantee is made for drivers or teardown.

Adapted from [ThreeRT #488](https://github.com/meshy-dev/ThreeRT/pull/488) for 30.0.1. The tests in `src/vulkan/swapchain/acquisition.rs` run without a window or GPU (`rustc --edition=2021 --test` on that file, then run the resulting test executable).

## Why

2x frame generation (`LiveCore` `frame_gen`) produces two display frames per rendered frame: the interpolated midpoint
frame $F_{k-0.5}$ and the rendered frame $F_k$. Presenting both back-to-back with a plain `presentDrawable:` flips
$F_{k-0.5}$ for a single refresh or drops it immediately, whereas pacing the second present on a CPU sleep timer or
mid-trace submission split is subject to OS scheduler wake-up jitter and GPU workload variance.

Native display compositors provide exact hardware scanout pacing relative to the previous drawable's actual physical
presentation timestamp:

- **Metal** (`src/metal/mod.rs`, `src/metal/surface.rs`): `MTLCommandBuffer::presentDrawable:afterMinimumDuration:`
  (and `MTLDrawable::presentAfterMinimumDuration:` when `presentsWithTransaction` is enabled) defers target scanout
  calculation into WindowServer / CoreAnimation DisplaySync until the preceding drawable's physical `presentedTime` is
  known, holding it on screen for at least `min_duration` across both ProMotion VRR and fixed-refresh panels when
  `CAMetalLayer.maximumDrawableCount >= 3`.
- **Vulkan** (`src/vulkan/swapchain/mod.rs`, `src/vulkan/swapchain/native.rs`, `src/vulkan/instance.rs`,
  `src/vulkan/mod.rs`): when `VK_GOOGLE_display_timing` (`wgt::Features::VULKAN_GOOGLE_DISPLAY_TIMING`) is enabled on a
  swapchain with at least 3 images, drains `vkGetPastPresentationTimingGOOGLE` to anchor in the display engine's own
  clock domain and populates `VkPresentTimeGOOGLE::desiredPresentTime` for each queued present.
- **Other backends** (`src/lib.rs`, `src/dynamic/surface.rs`, `src/dynamic/queue.rs`): default `supports_timed_present`
  to `false` and forward `present_after` to `present`, allowing callers to fall back cleanly to queue/timer pacing.
