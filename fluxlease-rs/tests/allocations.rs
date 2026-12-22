//! Separate integration binary so the counter never affects benchmark timings.
use fluxlease::*;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct Counter;
static CALLS: AtomicUsize = AtomicUsize::new(0);
#[global_allocator]
static ALLOCATOR: Counter = Counter;

// SAFETY: all allocation/deallocation requests are forwarded unchanged.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        CALLS.fetch_add(1, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}
#[test]
fn no_allocations_on_callbacks_eviction_or_window_wrap() {
    for mode in [Mode::ApiUsage, Mode::Ttft] {
        let mut r = Router::new(Config {
            replicas: 1,
            sessions: 8,
            shadow_per_replica: 4,
            max_in_flight: 2,
            mode,
            ..Default::default()
        });
        let start = CALLS.load(Relaxed);
        for id in 0..220 {
            let m = Request {
                id,
                key: (id / 2, 0),
                prompt: 3200,
                reusable: if id % 2 == 0 { 0 } else { 3000 },
                max_output: 64,
                arrival_ms: id as f64 * 100.,
            };
            r.route(m).unwrap();
            r.on_first_token(id, if m.reusable == 0 { 37. } else { 7. })
                .unwrap();
            r.on_request_finish(id, 32, Some(3000)).unwrap();
        }
        let end = CALLS.load(Relaxed);
        assert_eq!(r.replicas()[0].survival.updates(), 110);
        assert_eq!(end - start, 0);
    }
}
