//! Single-threaded, dependency-free benchmark. See README for workload design.
use fluxlease::{Config, Feedback, Mode, Request, Router};
use std::{fs, hint::black_box, path::Path, process::Command, time::Instant};

const ROUTES: usize = 32768;
const WARM: usize = 2048;
const PAIRS: usize = 4096;
const HOT: usize = 14;
const CASES: [(usize, usize); 8] = [
    (100, 4),
    (1000, 4),
    (10000, 4),
    (100000, 4),
    (10000, 2),
    (10000, 16),
    (10000, 64),
    (1000000, 4),
];

fn command(name: &str, args: &[&str]) -> String {
    Command::new(name)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or_else(
            || "unknown".into(),
            |o| String::from_utf8_lossy(&o.stdout).trim().to_owned(),
        )
}
#[cfg(target_os = "macos")]
fn hardware() -> String {
    let sys = |k| command("sysctl", &["-n", k]);
    format!(
        r#""model": {:?}, "cpu": {:?}, "physical_cores": {}, "logical_cpus": {}, "ram_bytes": {}, "os": "macOS {}", "rss_source": "proc_pidinfo PROC_PIDTASKINFO pti_resident_size""#,
        sys("hw.model"),
        sys("machdep.cpu.brand_string"),
        sys("hw.physicalcpu"),
        sys("hw.logicalcpu"),
        sys("hw.memsize"),
        command("sw_vers", &["-productVersion"])
    )
}
#[cfg(target_os = "macos")]
fn rss() -> Option<u64> {
    unsafe extern "C" {
        fn proc_pidinfo(
            pid: i32,
            flavor: i32,
            arg: u64,
            buffer: *mut std::ffi::c_void,
            size: i32,
        ) -> i32;
    }
    // Darwin sys/proc_info.h: proc_taskinfo has six 64-bit fields followed
    // by twelve 32-bit fields. The second field is current resident bytes.
    let mut info = [0u64; 12];
    let size = size_of_val(&info) as i32;
    // SAFETY: properly aligned writable buffer of exactly the supplied size.
    let len = unsafe {
        proc_pidinfo(
            std::process::id() as i32,
            4,
            0,
            info.as_mut_ptr().cast(),
            size,
        )
    };
    (len == size).then_some(info[1])
}
#[cfg(not(target_os = "macos"))]
fn hardware() -> String {
    let info = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let cpu = info
        .lines()
        .find(|s| s.starts_with("model name"))
        .and_then(|s| s.split_once(':'))
        .map_or("unknown", |x| x.1.trim());
    format!(
        r#""cpu": {cpu:?}, "os": {:?}, "rss_source": "/proc/self/status VmRSS""#,
        command("uname", &["-sr"])
    )
}
#[cfg(not(target_os = "macos"))]
fn rss() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    Some(
        1024 * status
            .lines()
            .find(|s| s.starts_with("VmRSS:"))?
            .split_whitespace()
            .nth(1)?
            .parse::<u64>()
            .ok()?,
    )
}

struct Stats {
    p: [u64; 4],
    mean: f64,
}
impl Stats {
    fn new(samples: &mut [u64]) -> Self {
        samples.sort_unstable();
        let p = [500, 950, 990, 999].map(|q| samples[(q * samples.len()).div_ceil(1000) - 1]);
        Self {
            p,
            mean: samples.iter().sum::<u64>() as f64 / samples.len() as f64,
        }
    }
    fn json(&self) -> String {
        let [a, b, c, d] = self.p;
        format!(
            r#"{{"p50": {a}, "p95": {b}, "p99": {c}, "p99_9": {d}, "mean": {:.3}}}"#,
            self.mean
        )
    }
}
fn req(s: usize, h: u32, t: f64) -> Request {
    Request {
        id: s as u64,
        key: (s as u64, 1),
        prompt: 2304,
        reusable: h,
        max_output: 64,
        arrival_ms: t,
    }
}
fn seed(r: &mut Router, n: usize, k: usize) -> f64 {
    // Initial stateless JSQ spreads a simultaneous group one per worker.
    let mut t = 0.;
    for base in (0..n).step_by(k) {
        let end = n.min(base + k);
        for s in base..end {
            assert_eq!(r.route(req(s, 0, t)).unwrap().worker, s % k);
        }
        for s in base..end {
            r.on_first_token(s as u64, 28.04).unwrap();
            r.on_request_finish(s as u64, 64, None).unwrap();
        }
        t += 100.;
    }
    t
}

fn callbacks(r: &mut Router, id: u64, usage: Option<i64>) -> Feedback {
    // During the routing sweep withhold API usage and censor slow TTFTs.
    let ttft = match usage {
        None => 100.,
        Some(0) => 28.04,
        Some(_) => 9.,
    };
    let first = r.on_first_token(id, ttft).unwrap();
    let finish = r.on_request_finish(id, 32, usage).unwrap();
    if first == Feedback::None {
        finish
    } else {
        first
    }
}

struct Row {
    mode: Mode,
    n: usize,
    k: usize,
    route: Stats,
    pair: Stats,
    batch_ns: f64,
    batch_cb_ns: f64,
    bytes: usize,
    rss: Option<u64>,
}
fn run(n: usize, k: usize, mode: Mode) -> Row {
    let mut r = Router::new(Config {
        replicas: k,
        sessions: n,
        shadow_per_replica: n.div_ceil(k),
        max_in_flight: 64,
        mode,
        ..Default::default()
    });
    let mut t = seed(&mut r, n, k);
    let mut lat = Vec::with_capacity(ROUTES);
    let mut pair = Vec::with_capacity(PAIRS);
    let mut requests = [Request::default(); 64];
    let mut rng = 42u64;
    let mut batched = 0u64;
    let mut batch_cb = 0u64;
    // Uniform random keys within each shard. One per replica in a wave
    // keeps the population fixed, even when inferred survival is near zero.
    for base in (0..WARM + 2 * ROUTES).step_by(k) {
        let wave = &mut requests[..k];
        for (w, m) in wave.iter_mut().enumerate() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let count = (n - w).div_ceil(k);
            *m = req(w + k * ((rng >> 32) as usize % count), 2048, t);
        }
        if base >= WARM + ROUTES {
            let start = Instant::now();
            for &m in wave.iter() {
                black_box(r.route(black_box(m)).unwrap());
            }
            batched += start.elapsed().as_nanos() as u64;
        } else {
            for (w, &m) in wave.iter().enumerate() {
                let start = Instant::now();
                let d = black_box(r.route(black_box(m)).unwrap());
                let ns = start.elapsed().as_nanos() as u64;
                assert_eq!(d.worker, w);
                assert!(d.age.unwrap().is_finite());
                if base >= WARM {
                    lat.push(ns);
                }
            }
        }
        for m in wave.iter() {
            black_box(callbacks(&mut r, m.id, None));
        }
        t += 100.;
    }
    let resident = rss();
    // Prime a recurrent set on worker zero. Every measured completion
    // refits an 80-observation window near the half-prefix boundary.
    for i in 0..HOT {
        let m = req(i * k, 2048, t);
        assert_eq!(r.route(m).unwrap().worker, 0);
        callbacks(&mut r, m.id, None);
        t += 100.;
    }
    for i in 0..128 + PAIRS {
        let m = req(i % HOT * k, 2048, t);
        let d = r.route(m).unwrap();
        assert_eq!(d.worker, 0);
        assert_eq!(d.age, Some((HOT * 2336) as f64));
        let label = if i % 2 == 0 { 2048 } else { 0 };
        let start = Instant::now();
        let f = black_box(callbacks(&mut r, m.id, Some(label)));
        let ns = start.elapsed().as_nanos() as u64;
        assert!(matches!(f, Feedback::Posterior(_)));
        if i >= 128 {
            pair.push(ns);
        }
        t += 100.;
    }
    assert_eq!(r.replicas()[0].survival.updates(), (128 + PAIRS) as u64);
    // Amortize a single timer across complete cycles to check the scale
    // of callback timings. Includes the paired hot-key route.
    for i in 0..16 {
        let start = Instant::now();
        for j in 0..16 {
            let m = req((128 + PAIRS + i * 16 + j) % HOT * k, 2048, t);
            black_box(r.route(m).unwrap());
            black_box(callbacks(
                &mut r,
                m.id,
                Some(if j % 2 == 0 { 2048 } else { 0 }),
            ));
            t += 100.;
        }
        batch_cb += start.elapsed().as_nanos() as u64;
    }
    let row = Row {
        mode,
        n,
        k,
        route: Stats::new(&mut lat),
        pair: Stats::new(&mut pair),
        batch_ns: batched as f64 / ROUTES as f64,
        batch_cb_ns: batch_cb as f64 / 256.,
        bytes: r.storage_bytes(),
        rss: resident,
    };
    eprintln!(
        "{mode:?} N={n} K={k} route {:.1} ns, MLE callback {:.1} ns",
        row.batch_ns, row.pair.mean
    );
    row
}

fn main() {
    let start = Instant::now();
    let cpu = hardware();
    let arch = std::env::consts::ARCH;
    let compiler = command("rustc", &["-V"]);
    let mut empty = [0u64; 10000];
    for x in &mut empty {
        let t = Instant::now();
        black_box(());
        *x = t.elapsed().as_nanos() as u64;
    }
    let timer = Stats::new(&mut empty);
    let mut rows: Vec<_> = CASES
        .into_iter()
        .flat_map(|(n, k)| [Mode::ApiUsage, Mode::Ttft].map(|mode| run(n, k, mode)))
        .collect();
    rows.sort_unstable_by_key(|r| (r.k != 4, r.n, r.k));
    let elapsed = start.elapsed().as_secs_f64();
    let mut md = format!(
        "# FluxLease v3 · single-threaded benchmark\n\nAll times in ns. Nearest-rank quantiles, no timer subtraction. Empty timer median {} ns. Elapsed {elapsed:.3} s.\n\n## Routing and memory (API)\n\n| Sessions | K | p50 | p95 | p99 | p99.9 | Batch ns/op | M routes/s | B/session | Router bytes | Process RSS bytes |\n|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n",
        timer.p[0]
    );
    let mut records = Vec::new();
    let mut cb = String::from(
        "\n## Callback pairs with a full MLE refit\n\n| Sessions | K | Mode | p50 | p95 | p99 | p99.9 |\n|---:|---:|:---|---:|---:|---:|---:|\n",
    );
    for row in rows {
        let Row {
            mode,
            n,
            k,
            route,
            pair,
            batch_ns,
            batch_cb_ns,
            bytes,
            rss,
        } = row;
        let label = if mode == Mode::ApiUsage {
            "api_usage"
        } else {
            "ttft"
        };
        let per = bytes as f64 / n as f64;
        let rate = 1000. / batch_ns;
        let rss = rss.map_or("null".to_string(), |x| x.to_string());
        let [a, b, c, d] = route.p;
        let [e, f, g, h] = pair.p;
        if mode == Mode::ApiUsage {
            md += &format!(
                "| {n} | {k} | {a} | {b} | {c} | {d} | {batch_ns:.2} | {rate:.3} | {per:.3} | {bytes} | {rss} |\n"
            );
        }
        cb += &format!("| {n} | {k} | {label} | {e} | {f} | {g} | {h} |\n");
        records.push(format!(r#"    {{"mode": "{label}", "sessions": {n}, "replicas": {k}, "route_ns": {}, "callback_pair_ns": {}, "batch_route_ns": {batch_ns:.6}, "route_mops": {rate:.6}, "batch_hot_cycle_ns": {batch_cb_ns:.3}, "router_bytes": {bytes}, "bytes_per_active_session": {per:.6}, "process_resident_bytes": {rss}}}"#,route.json(),pair.json()));
    }
    md += &cb;
    md += &format!(
        "\nEach row uses {ROUTES} random returns balanced by replica and {ROUTES} separately batched decisions (batch size K). Callback pairs use {PAIRS} hot returns, each with a full 80-sample MLE refit. Route throughput excludes callbacks. Both modes use the same routing code. The JSON includes routing measurements for both. K=4, N=10000 is shared by both sweeps.\n\nRouter bytes include fixed capacity and pending storage. RSS includes the entire process. See [method](../README.md) and [hardware and timer data](bench_summary.json).\n"
    );
    let json = format!(
        r#"{{
  "hardware": {{{cpu}, "arch": {arch:?}}},
  "rustc": {compiler:?}, "release": {}, "threads": 1, "elapsed_s": {elapsed:.6},
  "timer": "Instant", "empty_timer_ns": {},
  "quantiles": "nearest rank", "route_warmup": {WARM}, "route_samples": {ROUTES}, "batch_route_samples": {ROUTES}, "batch_size": "K",
  "callback_warmup": 128, "callback_pairs": {PAIRS}, "mle_updates_per_pair": 1, "window": 80, "hot_keys": {HOT}, "batch_hot_cycle_samples": 256,
  "max_in_flight": 64, "shadow_per_replica": "ceil(N/K)", "workload_seed": 42,
  "results": [
{}
  ]
}}"#,
        !cfg!(debug_assertions),
        timer.json(),
        records.join(",\n")
    );
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("results");
    fs::create_dir_all(&out).unwrap();
    fs::write(out.join("bench_summary.json"), json + "\n").unwrap();
    fs::write(out.join("bench_summary.md"), &md).unwrap();
    println!("{md}");
}
