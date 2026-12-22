#[derive(Clone, Copy)]
pub struct PrefillModel {
    pub coef: [f64; 3],
    pub variance: f64,
    cov: [[f64; 3]; 3],
    pub samples: u64,
    pub max_active: u32,
    pub covariance_resets: u64,
}
impl Default for PrefillModel {
    fn default() -> Self {
        Self {
            coef: [5., 10., 0.],
            variance: 9.,
            cov: [[50., 0., 0.], [0., 50., 0.], [0., 0., 5.]],
            samples: 0,
            max_active: 0,
            covariance_resets: 0,
        }
    }
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
impl PrefillModel {
    pub fn beta(&self) -> f64 {
        (self.coef[1] / 1000.).max(0.0001)
    }
    pub fn predict(&self, tokens: f64, active: u32) -> f64 {
        self.coef[0].max(0.) + self.beta() * tokens + self.coef[2].max(0.) * active as f64
    }
    pub fn observe(&mut self, tokens: u32, service: f64, active: u32) {
        let x = [1., tokens as f64 / 1000., active as f64];
        let err = service - dot(self.coef, x);
        if self.samples >= 8 && err > 3.5 * self.variance.sqrt() {
            return;
        }
        self.samples += 1;
        self.max_active = self.max_active.max(active);
        let mut u = self.cov.map(|row| dot(row, x));
        let mut innovation = 0.97 + dot(x, u);
        // Exact RLS has x' P x >= 0. Rank-deficient traces can destroy
        // that invariant in f64. Retry with fresh uncertainty only.
        if !innovation.is_finite() || innovation < 0.97 {
            self.reset_covariance();
            u = self.cov.map(|row| dot(row, x));
            innovation = 0.97 + dot(x, u);
        }
        self.variance = (0.9 * self.variance + 0.1 * err * err * 0.97 / innovation).max(1.);
        for (i, &ui) in u.iter().enumerate() {
            let gain = ui / innovation;
            self.coef[i] += gain * err;
            for (j, &uj) in u.iter().enumerate() {
                self.cov[i][j] = (self.cov[i][j] - gain * uj) / 0.97;
            }
        }
        // An unexcited direction grows as 0.97^-n, even on perfect fits.
        if (0..3).any(|i| !self.cov[i][i].is_finite() || self.cov[i][i] <= 0.) {
            self.reset_covariance();
        }
    }
    fn reset_covariance(&mut self) {
        self.cov = Self::default().cov;
        self.covariance_resets += 1;
    }
}

pub(crate) fn sigmoid(z: f64) -> f64 {
    1. / (1. + (-z.clamp(-40., 40.)).exp())
}

#[derive(Default, Copy, Clone)]
struct Sample {
    distance: f64,
    y: f64,
    weight: f64,
}
const WINDOW: usize = 80;
const LO: f64 = 4096.;
const HI: f64 = 256000.;

pub struct Survival {
    prior: f64,
    capacity: f64,
    scale: f64,
    samples: [Sample; WINDOW],
    streak: u8,
    updates: u64,
    shocks: u64,
}
impl Survival {
    pub fn new(prior: f64) -> Self {
        assert!(prior.is_finite() && prior > 0.);
        Self {
            prior,
            capacity: prior,
            scale: (0.08 * prior).max(512.),
            samples: [Sample::default(); WINDOW],
            streak: 0,
            updates: 0,
            shocks: 0,
        }
    }
    pub fn capacity(&self) -> f64 {
        self.capacity
    }
    pub fn updates(&self) -> u64 {
        self.updates
    }
    pub fn shocks(&self) -> u64 {
        self.shocks
    }
    pub fn probability(&self, age: f64) -> f64 {
        sigmoid((self.capacity - age) / self.scale)
    }
    pub fn observe(&mut self, distance: f64, y: f64) {
        let old = self.capacity;
        self.streak = if y < 0.15 && distance < 0.75 * old {
            self.streak + 1
        } else {
            0
        };
        let shock = self.streak == 2;
        if shock {
            self.shocks += 1;
            self.streak = 0;
        }
        let decay = if shock { 0.95 * 0.30 } else { 0.95 };
        for s in &mut self.samples[..(self.updates as usize).min(WINDOW)] {
            s.weight *= decay;
        }
        self.samples[self.updates as usize % WINDOW] = Sample {
            distance,
            y,
            weight: 1.,
        };
        self.updates += 1;
        let mut c = self.fit();
        if !shock {
            c = c.clamp(0.85 * old, 1.15 * old);
        }
        self.capacity = c.clamp(LO, HI);
        self.scale = (0.08 * self.capacity).max(512.);
    }
    fn fit(&self) -> f64 {
        let samples = &self.samples[..(self.updates as usize).min(WINDOW)];
        let score = |c: f64| {
            let mut sum = 0.;
            for s in samples {
                let z = ((c - s.distance) / self.scale).clamp(-40., 40.);
                let p = 0.03 + 0.94 / (1. + (-z).exp());
                // Hard API labels and confident TTFT hits need just one log.
                let ll = if s.y == 1. {
                    p.ln()
                } else if s.y == 0. {
                    (-p).ln_1p()
                } else {
                    s.y * p.ln() + (1. - s.y) * (-p).ln_1p()
                };
                sum += s.weight * ll;
            }
            sum - 0.5 * ((c - self.prior) / (2. * self.prior)).powi(2)
        };
        // Stream the coarse grid. Keep every local maximum (including
        // endpoints) and refine independently; the mixture is non-concave.
        let n = ((HI - LO) / self.scale).ceil() as usize;
        let step = (HI - LO) / n as f64;
        let mut best = (f64::NEG_INFINITY, LO);
        let (mut left, mut mid) = (f64::NEG_INFINITY, score(LO));
        for i in 0..=n {
            let right = if i == n {
                f64::NEG_INFINITY
            } else {
                score(LO + (i + 1) as f64 * step)
            };
            if mid >= left && mid > right {
                let mut peak = LO + i as f64 * step;
                let mut width = step;
                let mut value = mid;
                while width > 0.5 {
                    width /= 5.;
                    let mut winner = (f64::NEG_INFINITY, peak);
                    for j in -5..=5 {
                        let c = (peak + width * j as f64).clamp(LO, HI);
                        let v = if c == peak { value } else { score(c) };
                        if v > winner.0 {
                            winner = (v, c);
                        }
                    }
                    (value, peak) = winner;
                }
                if value > best.0 {
                    best = (value, peak);
                }
            }
            left = mid;
            mid = right;
        }
        best.1
    }
}
