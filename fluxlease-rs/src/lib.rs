//! Bounded, single-owner FluxLease v3 data plane. All storage is reserved
//! by Router::new; callbacks can complete out of dispatch order.
mod index;
mod model;
mod probe;
mod shadow;
pub use index::Key;
use index::{Arena, Directory};
use model::sigmoid;
pub use model::{PrefillModel, Survival};
use probe::Probe;
pub use shadow::ShadowLru;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Ttft,
    ApiUsage,
}
#[derive(Clone, Copy)]
pub struct Config {
    pub replicas: usize,
    pub sessions: usize,
    pub shadow_per_replica: usize,
    pub max_in_flight: usize,
    pub mode: Mode,
    pub seed: u64,
    pub gamma: f64,
    pub probe: f64,
    pub h_min: u32,
    pub snr_floor: f64,
    pub initial_capacity: f64,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            replicas: 4,
            sessions: 4096,
            shadow_per_replica: 512,
            max_in_flight: 1024,
            mode: Mode::Ttft,
            seed: 0,
            gamma: 1.,
            probe: 0.08,
            h_min: 256,
            snr_floor: 3.,
            initial_capacity: 32768.,
        }
    }
}
#[derive(Default, Clone, Copy, Debug)]
pub struct Request {
    pub id: u64,
    pub key: Key,
    pub prompt: u32,
    pub reusable: u32,
    pub max_output: u32,
    pub arrival_ms: f64,
}
impl Request {
    fn size(self) -> u64 {
        self.prompt as u64 + self.max_output as u64
    }
}
#[derive(Debug, PartialEq)]
pub enum Error {
    Full,
    Duplicate,
    Unknown,
    InvalidRequest,
    InvalidCallback,
}
#[derive(Debug, Default, Clone, Copy)]
pub struct Decision {
    pub worker: usize,
    pub hit: f64,
    pub age: Option<f64>,
    pub predicted_alive: Option<bool>,
}
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub enum Feedback {
    #[default]
    None,
    Skipped,
    Censored,
    Posterior(f64),
}

#[derive(Clone, Copy, Default)]
struct Pending {
    m: Request,
    decision: Decision,
    active_at_start: u32,
    reserved: u64,
    dispatch: u64,
    overlapped: bool,
    decoding: bool,
}
pub struct Replica {
    pub model: PrefillModel,
    pub survival: Survival,
    pub shadow: ShadowLru,
    pub skipped: u64,
    pub censored: u64,
    pub active: u32,
    pub queued: u32,
    pub in_flight: u64,
    pub flux: f64,
    pub outstanding: f64,
    pub free_ms: f64,
    stateless_free: f64,
    stateless_decode: f64,
    queued_tokens: f64,
    dispatched: u64,
}
impl Replica {
    fn new(c: Config) -> Self {
        Self {
            model: PrefillModel::default(),
            survival: Survival::new(c.initial_capacity),
            shadow: ShadowLru::new(c.shadow_per_replica),
            skipped: 0,
            censored: 0,
            active: 0,
            queued: 0,
            in_flight: 0,
            flux: 0.,
            outstanding: 0.,
            free_ms: 0.,
            stateless_free: 0.,
            stateless_decode: 0.,
            queued_tokens: 0.,
            dispatched: 0,
        }
    }
    fn work(&self, t: f64) -> f64 {
        (self.free_ms - t).max(0.)
            + (self.model.coef[2].max(0.) + if self.queued == 0 { 0.5 } else { 0. })
                * self.active as f64
    }
    fn fits(&self, size: u64) -> bool {
        (self.in_flight + size) as f64 <= 0.90 * self.survival.capacity()
    }
    fn observe(&mut self, p: &mut Pending, realized: f64, posterior: Option<f64>) -> Feedback {
        let correction = p.decision.hit - realized;
        self.flux += correction;
        self.outstanding += correction;
        p.decision.hit = realized;
        if let (Some(age), Some(y)) = (p.decision.age, posterior) {
            if age.is_finite() {
                self.survival.observe(age - p.m.reusable as f64 / 2., y);
            }
            return Feedback::Posterior(y);
        }
        Feedback::None
    }
    fn classify(&mut self, p: &mut Pending, ttft: f64, c: Config) -> Feedback {
        let m = p.m;
        if c.mode == Mode::ApiUsage || m.reusable == 0 || p.decision.age.is_none() {
            return Feedback::None;
        }
        let h = m.reusable as f64;
        let gap = h * self.model.beta();
        let sigma = self.model.variance.sqrt();
        if m.reusable < c.h_min || gap < c.snr_floor * sigma {
            self.skipped += 1;
            return Feedback::Skipped;
        }
        let cold = self.model.predict(m.prompt as f64, p.active_at_start);
        let y = if ttft <= cold - gap + 2.5 * sigma {
            1.
        } else if p.overlapped
            || (self.model.samples > 0 && p.active_at_start > self.model.max_active)
            || ttft > cold + 3. * sigma
            || p.reserved.max(self.in_flight) as f64 > 0.85 * self.survival.capacity()
        {
            self.censored += 1;
            return Feedback::Censored;
        } else {
            sigmoid(gap * (cold - gap / 2. - ttft) / self.model.variance)
        };
        self.observe(p, h * y, Some(y))
    }
}

pub struct Router {
    cfg: Config,
    workers: Box<[Replica]>,
    last: Directory,
    pending: Arena<Pending>,
    rng: Probe,
    stateless: bool,
}
impl Router {
    pub fn new(cfg: Config) -> Self {
        assert!((1..=64).contains(&cfg.replicas));
        assert!((0.0..=1.0).contains(&cfg.probe) && cfg.h_min > 0);
        Self {
            cfg,
            workers: (0..cfg.replicas).map(|_| Replica::new(cfg)).collect(),
            last: Directory::new(cfg.sessions),
            pending: Arena::new(cfg.max_in_flight),
            rng: Probe::new(cfg.seed),
            stateless: true,
        }
    }
    pub fn replicas(&self) -> &[Replica] {
        &self.workers
    }
    /// Exact Rust object and owned buffer sizes, excluding allocator overhead.
    pub fn storage_bytes(&self) -> usize {
        size_of::<Self>()
            + size_of_val(&*self.workers)
            + self.pending.bytes()
            + self.last.bytes()
            + self.workers.iter().map(|r| r.shadow.bytes()).sum::<usize>()
    }
    fn choose(&mut self, m: Request) -> Decision {
        let c = self.cfg;
        // Before retirement no updates are possible: the fallback records no age.
        if m.reusable >= c.h_min {
            self.stateless = false;
        }
        let mut best = 0;
        let mut fastest = f64::INFINITY;
        let mut headroom = f64::NEG_INFINITY;
        let mut fitting = false;
        for (i, r) in self.workers.iter().enumerate() {
            if self.stateless {
                let work = (r.stateless_free - m.arrival_ms).max(0.) + r.stateless_decode;
                if work < fastest {
                    best = i;
                    fastest = work;
                }
                continue;
            }
            let fits = r.fits(m.size());
            if fitting && !fits {
                continue;
            }
            let work = r.work(m.arrival_ms);
            let space = r.survival.capacity() - r.in_flight as f64;
            if (fits && !fitting) || work < fastest || (work == fastest && space > headroom) {
                best = i;
                fastest = work;
                headroom = space;
                fitting = fits;
            }
        }
        let mut d = Decision {
            worker: best,
            ..Default::default()
        };
        if m.reusable == 0 {
            return d;
        }
        let Some(w) = self.last.worker(m.key) else {
            return d;
        };
        let r = &self.workers[w];
        let age = r.shadow.distance(m.key).map_or(f64::INFINITY, |x| x as f64);
        let s = r.survival.probability(age);
        d.predicted_alive = Some(s >= 0.5);
        if m.reusable < c.h_min || (fitting && !r.fits(m.size())) {
            return d;
        }
        let benefit = r.model.beta() * m.reusable as f64;
        let mut penalty = c.gamma * (r.work(m.arrival_ms) - fastest);
        if self.workers[best].queued > 0 {
            penalty *= 0.5;
        }
        let explore = r.survival.updates() < 30 || (s > 0.05 && s < 0.95);
        if (s > 0.05 && s * benefit > penalty)
            || (benefit > penalty && explore && self.rng.random() < c.probe)
            || w == best
        {
            d.worker = w;
            d.hit = m.reusable as f64 * s;
            d.age = Some(age);
        }
        d
    }
    pub fn route(&mut self, m: Request) -> Result<Decision, Error> {
        if !m.arrival_ms.is_finite() || m.reusable > m.prompt {
            return Err(Error::InvalidRequest);
        }
        if self.pending.find((m.id, 0)) != 0 {
            return Err(Error::Duplicate);
        }
        if self.pending.full() {
            return Err(Error::Full);
        }
        let d = self.choose(m);
        let r = &mut self.workers[d.worker];
        if self.stateless {
            r.stateless_free = r.stateless_free.max(m.arrival_ms) + 3. + 0.012 * m.prompt as f64;
            r.stateless_decode += 0.1875 * m.max_output as f64;
        }
        r.in_flight += m.size();
        r.dispatched += 1;
        self.pending.insert(
            (m.id, 0),
            Pending {
                m,
                decision: d,
                active_at_start: r.active - r.queued,
                reserved: r.in_flight,
                dispatch: r.dispatched,
                overlapped: r.queued > 0,
                decoding: false,
            },
        );
        r.active += 1;
        r.queued += 1;
        let tokens = m.prompt as f64 - d.hit;
        r.queued_tokens += tokens;
        r.outstanding += tokens + m.max_output as f64;
        r.flux += tokens + m.max_output as f64;
        r.free_ms = r.free_ms.max(m.arrival_ms) + r.model.predict(tokens, 0);
        r.shadow.touch(m.key, m.size());
        Ok(d)
    }
    pub fn on_first_token(&mut self, id: u64, ttft: f64) -> Result<Feedback, Error> {
        let i = self.pending.find((id, 0));
        if i == 0 {
            return Err(Error::Unknown);
        }
        let p = &mut self.pending[i].data;
        if p.decoding || !ttft.is_finite() || ttft < 0. {
            return Err(Error::InvalidCallback);
        }
        p.decoding = true;
        let m = p.m;
        let r = &mut self.workers[p.decision.worker];
        // Either the queue was occupied on arrival or another prefill
        // arrived before this callback. No scan even for reordered replies.
        p.overlapped |= r.dispatched != p.dispatch;
        r.queued -= 1;
        let finish = m.arrival_ms + ttft;
        if self.stateless && r.queued == 0 {
            r.stateless_free = finish;
        }
        r.shadow.touch(m.key, m.size());
        if m.reusable == 0 && !p.overlapped {
            r.model.observe(m.prompt, ttft, p.active_at_start);
        }
        r.queued_tokens -= m.prompt as f64 - p.decision.hit;
        if r.queued == 0 {
            r.queued_tokens = 0.;
        }
        // Prefill cost is affine; two sufficient statistics replace a scan.
        let remaining =
            r.model.coef[0].max(0.) * r.queued as f64 + r.model.beta() * r.queued_tokens.max(0.);
        r.free_ms = finish + remaining.min((r.free_ms - finish).max(0.));
        Ok(r.classify(p, ttft, self.cfg))
    }
    pub fn on_request_finish(
        &mut self,
        id: u64,
        output: u32,
        cached: Option<i64>,
    ) -> Result<Feedback, Error> {
        let i = self.pending.find((id, 0));
        if i == 0 {
            return Err(Error::Unknown);
        }
        let mut p = self.pending[i].data;
        if !p.decoding {
            return Err(Error::InvalidCallback);
        }
        self.pending.remove(i);
        let m = p.m;
        let w = p.decision.worker;
        let r = &mut self.workers[w];
        let mut result = Feedback::None;
        if self.cfg.mode == Mode::ApiUsage && m.reusable > 0 {
            if let Some(n) = cached {
                let h = m.reusable as i64;
                let realized = n.clamp(0, h);
                let y = (m.reusable >= self.cfg.h_min).then_some(if 2 * realized >= h {
                    1.
                } else {
                    0.
                });
                result = r.observe(&mut p, realized as f64, y);
            } else if p.decision.age.is_some() {
                r.skipped += 1;
                result = Feedback::Skipped;
            }
        }
        r.active -= 1;
        if self.stateless {
            r.stateless_decode = if r.active == 0 {
                0.
            } else {
                (r.stateless_decode - 0.1875 * m.max_output as f64).max(0.)
            };
        }
        r.shadow.touch(m.key, m.prompt as u64 + output as u64);
        r.in_flight -= m.size();
        r.flux += output as f64 - m.max_output as f64;
        r.outstanding -= m.prompt as f64 - p.decision.hit + m.max_output as f64;
        self.last.complete(m.key, w);
        Ok(result)
    }
}
