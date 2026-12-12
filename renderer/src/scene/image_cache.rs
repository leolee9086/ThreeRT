//! 内容键的缓存只在登记和发布时持有全局锁。每个键的首次加载独立进行。
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Mutex, OnceLock},
};

type Slot<T> = Arc<OnceLock<Result<Arc<T>, String>>>;
struct State<T> {
    slots: HashMap<String, Slot<T>>,
    fifo: VecDeque<(String, usize)>,
    bytes: usize,
}
pub(crate) struct Cache<T> {
    budget: usize,
    state: Mutex<State<T>>,
}
impl<T> Cache<T> {
    pub(crate) fn new(budget: usize) -> Self {
        Self {
            budget,
            state: Mutex::new(State {
                slots: HashMap::new(),
                fifo: VecDeque::new(),
                bytes: 0,
            }),
        }
    }
    /// 加载器必须是叶子操作，不得递归请求同一键。失败和 panic 都不保留负缓存。
    pub(crate) fn load(
        &self,
        key: &str,
        load: impl FnOnce() -> Result<T, String>,
        size: impl FnOnce(&T) -> usize,
    ) -> Result<Arc<T>, String> {
        let slot = {
            let mut state = self.state.lock().unwrap();
            match state.slots.get(key) {
                Some(slot) => slot.clone(),
                None => {
                    let slot = Arc::new(OnceLock::new());
                    state.slots.insert(key.to_owned(), slot.clone());
                    slot
                }
            }
        };
        let mut owner = false;
        let mut panic_payload = None;
        let result = slot.get_or_init(|| {
            owner = true;
            // 先发布失败并唤醒等待者，再在原线程恢复 panic；不能让旧 slot 被重复初始化。
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(load)) {
                Ok(value) => value.map(Arc::new),
                Err(payload) => {
                    panic_payload = Some(payload);
                    Err("texture decoder panicked".into())
                }
            }
        });
        if !owner {
            return result.clone();
        }
        let value = match result {
            Ok(value) => value.clone(),
            Err(error) => {
                self.state.lock().unwrap().slots.remove(key);
                if let Some(payload) = panic_payload {
                    std::panic::resume_unwind(payload);
                }
                return Err(error.clone());
            }
        };
        let bytes = size(&value);
        let mut released = Vec::new();
        let mut state = self.state.lock().unwrap();
        if bytes > self.budget {
            // 单张超预算仍正常返回，不清空其他条目，也不长期驻留。
            state.slots.remove(key);
        } else {
            while state.bytes > self.budget - bytes {
                let (old, cost) = state.fifo.pop_front().unwrap();
                state.bytes -= cost;
                released.push(state.slots.remove(&old));
            }
            state.bytes += bytes;
            state.fifo.push_back((key.to_owned(), bytes));
        }
        // 大块像素的析构放在解锁之后。
        drop(state);
        drop(released);
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Barrier,
    };
    #[test]
    fn one_decode_and_parallel_keys() {
        let cache = Cache::new(100);
        let calls = AtomicUsize::new(0);
        let barrier = Barrier::new(2);
        std::thread::scope(|s| {
            let workers: Vec<_> = (0..12)
                .map(|i| {
                    let key = if i % 2 == 0 { "a" } else { "b" };
                    s.spawn(|| {
                        cache
                            .load(
                                key,
                                || {
                                    calls.fetch_add(1, Ordering::Relaxed);
                                    barrier.wait();
                                    Ok(42)
                                },
                                |_| 1,
                            )
                            .unwrap()
                    })
                })
                .collect();
            let views: Vec<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
            for (i, v) in views.iter().enumerate() {
                assert!(Arc::ptr_eq(v, &views[i % 2]));
            }
        });
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
    #[test]
    fn retry_and_evict_only_required_bytes() {
        let cache = Cache::new(4);
        assert!(cache.load("a", || Err("broken".into()), |_| 1).is_err());
        assert!(std::panic::catch_unwind(|| cache.load("a", || panic!(), |_| 1)).is_err());
        let get = |key, cost| cache.load(key, || Ok(cost), |n| *n).unwrap();
        let a = get("a", 2);
        let b = get("b", 2);
        get("big", 5);
        assert!(Arc::ptr_eq(&a, &get("a", 2)));
        get("c", 2);
        assert!(Arc::ptr_eq(&b, &get("b", 2)));
        assert!(!Arc::ptr_eq(&a, &get("a", 2)));
    }
}
