use fluxlease::*;
use std::collections::VecDeque;

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-7, "got {a}, expected {b}");
}
fn request(id: u64, sid: u64, h: u32) -> Request {
    Request {
        id,
        key: (sid, 0),
        prompt: 3200,
        reusable: h,
        max_output: 64,
        arrival_ms: 100. * id as f64,
    }
}
fn single(mode: Mode) -> Router {
    Router::new(Config {
        replicas: 1,
        mode,
        ..Default::default()
    })
}
fn cold(r: &mut Router, id: u64) {
    r.route(request(id, id, 0)).unwrap();
    r.on_first_token(id, 37.).unwrap();
    r.on_request_finish(id, 32, None).unwrap();
}

#[test]
fn inclusive_distance_matches_deque_under_churn() {
    let mut seed = 23u64;
    let mut draw = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed >> 16
    };
    for cap in [1, 2, 17, 512, 1024] {
        let mut shadow = ShadowLru::new(cap);
        let mut q = VecDeque::new();
        for _ in 0..10000 {
            let key = (draw() % cap as u64, draw() % 2);
            let f = draw() % 100000;
            shadow.touch(key, f);
            q.retain(|&(k, _)| k != key);
            q.push_front((key, f));
            let evicted = if q.len() > cap { q.pop_back() } else { None };
            if let Some((old, _)) = evicted {
                assert_eq!(shadow.distance(old), None);
            }
            for query in [key, (draw() % cap as u64, draw() % 2), q.back().unwrap().0] {
                let mut sum = 0;
                let want = q.iter().find_map(|&(k, n)| {
                    sum += n;
                    (k == query).then_some(sum)
                });
                assert_eq!(shadow.distance(query), want);
            }
        }
    }
}

#[test]
fn three_feature_fit_and_slow_outlier() {
    let mut m = PrefillModel::default();
    for i in 0..400 {
        let t = 1000 + 137 * (i % 23);
        let a = i % 5;
        m.observe(t, 4. + 0.02 * t as f64 + 1.7 * a as f64, a);
    }
    for (a, b) in m.coef.into_iter().zip([4., 20., 1.7]) {
        assert!((a - b).abs() < 0.0001);
    }
    m.observe(3000, 1000., 0);
    assert_eq!(m.samples, 400);
}

#[test]
fn contaminated_fit_matches_python_across_window_wrap_and_shock() {
    let mut s = Survival::new(32768.);
    for i in 0..90 {
        let (d, y) = [(30000., 1.), (36000., 0.), (34678., 0.39), (24500., 1.)][i % 4];
        s.observe(d, y);
        if i == 12 {
            close(s.capacity(), 33688.60005861053);
        }
        if i == 79 {
            close(s.capacity(), 33284.19602863158);
        }
    }
    close(s.capacity(), 33241.091276800005);
    s.observe(16000., 0.);
    close(s.capacity(), 33195.61067250527);
    assert_eq!(s.shocks(), 0);
    s.observe(16000., 0.);
    assert_eq!(s.shocks(), 1);
    close(s.capacity(), 33026.076628884206);
}
#[test]
fn isolated_corruption_is_bounded() {
    for (distance, label) in [(8848., 0.), (49696., 1.)] {
        let mut s = Survival::new(32768.);
        for _ in 0..10 {
            s.observe(30000., 1.);
            s.observe(36000., 0.);
        }
        let old = s.capacity();
        s.observe(distance, label);
        assert!((s.capacity() / old - 1.).abs() <= 0.15000001);
        assert_eq!(s.shocks(), 0);
    }
}
#[test]
fn overlap_veto_is_one_sided_in_both_arrival_orders() {
    for earlier in [true, false] {
        for fast in [true, false] {
            let mut r = single(Mode::Ttft);
            cold(&mut r, 0);
            let mut other = request(2, 100, 0);
            other.arrival_ms = if earlier { 99. } else { 101. };
            if earlier {
                r.route(other).unwrap();
            }
            r.route(request(1, 0, 3000)).unwrap();
            if !earlier {
                r.route(other).unwrap();
            }
            r.on_first_token(2, 36.).unwrap();
            let f = r.on_first_token(1, if fast { 8. } else { 37. }).unwrap();
            assert_eq!(
                f,
                if fast {
                    Feedback::Posterior(1.)
                } else {
                    Feedback::Censored
                }
            );
            for i in [1, 2] {
                r.on_request_finish(i, 32, None).unwrap();
            }
            let w = &r.replicas()[0];
            assert_eq!(w.model.samples, 1);
            assert_eq!(w.survival.updates(), fast as u64);
            assert_eq!(w.in_flight, 0);
            close(w.outstanding, 0.);
        }
    }
}
#[test]
fn api_feedback_requires_usage_and_clamps_tokens() {
    let mut r = single(Mode::ApiUsage);
    cold(&mut r, 0);
    for (id, cached, want) in [
        (1, None, Feedback::Skipped),
        (2, Some(-1), Feedback::Posterior(0.)),
        (3, Some(1500), Feedback::Posterior(1.)),
        (4, Some(5000), Feedback::Posterior(1.)),
    ] {
        r.route(request(id, 0, 3000)).unwrap();
        assert_eq!(r.on_first_token(id, 100.).unwrap(), Feedback::None);
        let before = r.replicas()[0].flux;
        assert_eq!(r.on_request_finish(id, 32, cached).unwrap(), want);
        if id == 4 {
            assert!(r.replicas()[0].flux <= before);
        }
    }
    assert_eq!(r.replicas()[0].survival.updates(), 3);
}
#[test]
fn explicit_limits_and_callback_order() {
    let mut r = Router::new(Config {
        sessions: 2,
        replicas: 1,
        shadow_per_replica: 1,
        max_in_flight: 1,
        ..Default::default()
    });
    r.route(request(1, 1, 0)).unwrap();
    assert_eq!(r.route(request(2, 2, 0)).unwrap_err(), Error::Full);
    assert_eq!(r.route(request(1, 1, 0)).unwrap_err(), Error::Duplicate);
    assert_eq!(r.on_request_finish(1, 0, None), Err(Error::InvalidCallback));
    r.on_first_token(1, 30.).unwrap();
    assert_eq!(r.on_first_token(1, 30.), Err(Error::InvalidCallback));
    r.on_request_finish(1, 0, None).unwrap();
    cold(&mut r, 2);
    assert_eq!(
        r.route(request(3, 1, 2048)).unwrap().age,
        Some(f64::INFINITY)
    );
    r.on_first_token(3, 15.).unwrap();
    r.on_request_finish(3, 0, None).unwrap();
    assert_eq!(r.replicas()[0].survival.updates(), 0);
    cold(&mut r, 4);
    assert_eq!(r.route(request(5, 2, 2048)).unwrap().predicted_alive, None);
}
#[test]
fn python_differential_trace() {
    let mut router = Router::new(Config {
        replicas: 3,
        seed: 42,
        ..Default::default()
    });
    let mut api = false;
    for line in include_str!("reference.tsv").lines() {
        let v: Vec<_> = line.split_whitespace().collect();
        if !api && v[0] == "api_usage" {
            api = true;
            router = Router::new(Config {
                replicas: 3,
                seed: 42,
                mode: Mode::ApiUsage,
                ..Default::default()
            });
        }
        let n = |i: usize| v[i].parse::<u64>().unwrap();
        let f = |i: usize| v[i].parse::<f64>().unwrap();
        let id = n(2);
        match v[1] {
            "r" => {
                let d = router
                    .route(Request {
                        id,
                        key: (n(3), n(3) % 3),
                        prompt: n(4) as u32,
                        reusable: n(5) as u32,
                        max_output: 64,
                        arrival_ms: f(6),
                    })
                    .unwrap();
                assert_eq!(d.worker, n(7) as usize, "{line}");
                close(d.hit, f(8));
                assert_eq!(d.age, v[9].parse().ok());
                assert_eq!(
                    d.predicted_alive,
                    (v[10] != "None").then_some(v[10] == "True")
                );
            }
            "t" => {
                let y = router.on_first_token(id, f(3)).unwrap();
                let r = &router.replicas()[n(4) as usize];
                close(r.free_ms, f(5));
                close(r.survival.capacity(), f(6));
                if v[7] != "None" {
                    let Feedback::Posterior(p) = y else {
                        panic!("{line}")
                    };
                    close(p, f(7));
                }
                assert_eq!(y == Feedback::Censored, v[8] == "True");
            }
            "f" => {
                router.on_request_finish(id, 32, v[3].parse().ok()).unwrap();
                let r = &router.replicas()[n(4) as usize];
                close(r.survival.capacity(), f(5));
                close(r.flux, f(6));
                assert_eq!(
                    (r.survival.updates(), r.skipped, r.censored),
                    (n(7), n(8), n(9))
                );
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn constant_cold_stream_preserves_a_finite_fit() {
    let mut m = PrefillModel::default();
    for _ in 0..250_000 {
        m.observe(2304, 28.04, 0);
    }
    assert_eq!(m.samples, 250_000);
    assert!(m.covariance_resets > 0);
    assert!(m.coef.iter().all(|x| x.is_finite()));
    close(m.predict(2304., 0), 28.04);
    m.observe(4096, 45.96, 1);
    close(m.predict(4096., 1), 45.96);
}
