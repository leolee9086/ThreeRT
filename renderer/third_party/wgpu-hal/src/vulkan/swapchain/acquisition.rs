//! Windows 原生交换链取图事务。独立于 Vulkan，方便用可控时钟验证超时与重入。
use core::time::Duration;
use std::time::Instant;

type Image = (u32, bool);

#[derive(Default)]
pub(crate) struct Acquisition {
    pub(crate) budget: Option<Duration>,
    // 索引和 suboptimal 必须一起保留。该图仍占用当前 acquire 信号量。
    pending: Option<Image>,
}

impl Acquisition {
    pub(crate) fn is_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// 三段等待共享本次调用的预算；未启用预算时保持每次等待的原始参数。
    pub(crate) fn run<E>(
        &mut self,
        timeout_ns: u64,
        now: impl Fn() -> Instant,
        reuse: impl FnOnce(u64) -> Result<(), E>,
        acquire: impl FnOnce(u64) -> Result<Image, E>,
        ready: impl FnOnce(u64) -> Result<(), E>,
    ) -> Result<Image, E> {
        let budget = self
            .budget
            .map(|limit| (now(), limit.min(Duration::from_nanos(timeout_ns))));
        let remaining = || match budget {
            None => timeout_ns,
            // 用尽后仍允许零等待查询；已经就绪的图不必再等一帧。
            Some((start, limit)) => limit.saturating_sub(now() - start).as_nanos() as u64,
        };

        let image = match self.pending {
            Some(image) => image,
            None => {
                reuse(remaining())?;
                let image = acquire(remaining())?;
                // 从这里起，下一次调用只能继续等这张图，不能重新取图。
                self.pending = Some(image);
                image
            }
        };
        ready(remaining())?;
        self.pending = None;
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::cell::Cell;

    #[test]
    fn timed_out_image_resumes_without_second_acquire() {
        let mut state = Acquisition {
            budget: Some(Duration::from_millis(8)),
            pending: None,
        };
        let elapsed = Cell::new(0);
        let start = Instant::now();
        let now = || start + Duration::from_millis(elapsed.get());
        let first = state.run(
            1_000_000_000,
            now,
            |ns| {
                assert_eq!(ns, 8_000_000);
                elapsed.set(3);
                Ok(())
            },
            |ns| {
                assert_eq!(ns, 5_000_000);
                elapsed.set(10);
                Ok((7, true))
            },
            |ns| {
                assert_eq!(ns, 0);
                Err("timeout")
            },
        );
        assert_eq!(first, Err("timeout"));
        assert!(state.is_pending());

        // 每次调度重新计时，调用者更短的超时优先。连续超时也不能推进槽位。
        for result in [Err("timeout"), Ok(())] {
            let resumed = state.run(
                2_000_000,
                now,
                |_| panic!("重复复用信号量"),
                |_| panic!("重复取图"),
                |ns| {
                    assert_eq!(ns, 2_000_000);
                    result
                },
            );
            assert_eq!(resumed, result.map(|_| (7, true)));
            assert_eq!(state.is_pending(), result.is_err());
        }
    }

    #[test]
    fn before_acquisition_errors_leave_the_slot_free() {
        let mut state = Acquisition::default();
        let no_clock = || panic!("未启用预算不应读取时钟");
        let busy = state.run(
            42,
            no_clock,
            |_| Err("busy"),
            |_| panic!("槽位占用中"),
            |_| panic!("还没有图"),
        );
        assert_eq!(busy, Err("busy"));
        assert!(!state.is_pending());
        let lost = state.run(
            42,
            no_clock,
            |_| Ok(()),
            |_| Err("surface lost"),
            |_| panic!("取图失败不能等栅栏"),
        );
        assert_eq!(lost, Err("surface lost"));
        assert!(!state.is_pending());
        let legacy = |ns| {
            assert_eq!(ns, 42);
            Ok::<_, ()>(())
        };
        assert_eq!(
            state.run(
                42,
                no_clock,
                legacy,
                |ns| legacy(ns).map(|_| (3, false)),
                legacy,
            ),
            Ok((3, false))
        );
    }
}
