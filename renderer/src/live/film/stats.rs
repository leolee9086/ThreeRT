//! 只观察现有提交、文件接口与延迟收回的 GPU 时间戳；不为测量插入等待。
use super::{LiveCore, NativeWindow};
use serde::Serialize;
use std::time::Instant;

#[derive(Default, Serialize)]
pub(super) struct Stats {
    pub(super) enabled: bool,
    pub(super) cores: u32,
    pub(super) windows: u32,
    pub(super) work_pixels: u64,
    pub(super) map_count: u64,
    pub(super) staging_peak: u64,
    pub(super) map_wait_ms: f64,
    pub(super) copy_bytes: u64,
    pub(super) upload_bytes: u64,
    pub(super) read_bytes: u64,
    pub(super) history_bytes: u64,
    pub(super) device_read_bytes: u64,
    pub(super) device_write_bytes: u64,
    pub(super) device_peak: u64,
    pub(super) cache_bytes: u64,
    pub(super) cold_reads: u64,
    pub(super) cold_writes: u64,
    pub(super) linear_bytes: u64,
    pub(super) reads: u64,
    pub(super) writes: u64,
    pub(super) read_ms: f64,
    pub(super) write_ms: f64,
    pub(super) load_ms: f64,
    pub(super) submit_ms: f64,
    pub(super) save_ms: f64,
    gpu_samples: u64,
    trace_ms: f64,
    post_ms: f64,
    #[serde(skip)]
    first: u32,
    #[serde(skip)]
    last_gpu: Option<u32>,
}

pub(super) fn ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

impl Stats {
    pub(super) fn new(cores: u32, first: u32) -> Self {
        Self {
            enabled: std::env::var("THREERT_FILM_STATS").as_deref() == Ok("1"),
            cores,
            first,
            ..Self::default()
        }
    }

    pub(super) fn window(&mut self, window: NativeWindow, samples: u32) {
        self.windows += 1;
        let [w, h] = window.work.size;
        self.work_pixels += u64::from(w) * u64::from(h) * u64::from(samples);
    }

    // 时钟环只暴露最近一次已完成的样本。不重复计算，也不把前段或预热混进来。
    // 两项是采到的 pass 时间之和，不是外推总时间；post 包含原生重建和后处理。
    pub(super) fn sample(&mut self, core: &LiveCore) {
        let Some(timer) = &core.timer else { return };
        let frame = core.gpu_frame;
        if !self.enabled
            || self.last_gpu == Some(frame)
            || frame.wrapping_sub(self.first) >= core.frame.wrapping_sub(self.first)
            || core.gpu_trace_ms <= 0.0
        {
            return;
        }
        self.last_gpu = Some(frame);
        self.gpu_samples += 1;
        self.trace_ms += f64::from(core.gpu_trace_ms);
        self.post_ms += f64::from(timer.post_ms);
    }
}
