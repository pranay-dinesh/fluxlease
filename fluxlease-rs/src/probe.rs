//! NumPy default_rng for a scalar u64 seed. Only random() is needed.
pub(crate) struct Probe {
    state: u128,
    inc: u128,
}
impl Probe {
    pub fn new(seed: u64) -> Self {
        // SeedSequence: four-word pool, zero-padded little-endian entropy.
        let mut constant = 0x43b0d7e5u32;
        let mut hash = |v: u32| {
            let x = v ^ constant;
            constant = constant.wrapping_mul(0x931e8875);
            let x = x.wrapping_mul(constant);
            x ^ (x >> 16)
        };
        let mut pool = [seed as u32, (seed >> 32) as u32, 0, 0].map(&mut hash);
        for src in 0..4 {
            for dst in 0..4 {
                if src != dst {
                    let x = 0xca01f9ddu32
                        .wrapping_mul(pool[dst])
                        .wrapping_sub(0x4973f715u32.wrapping_mul(hash(pool[src])));
                    pool[dst] = x ^ (x >> 16);
                }
            }
        }
        let mut constant = 0x8b51f9ddu32;
        let words: [u32; 8] = std::array::from_fn(|i| {
            let x = pool[i % 4] ^ constant;
            constant = constant.wrapping_mul(0x58f38ded);
            let x = x.wrapping_mul(constant);
            x ^ (x >> 16)
        });
        let pair = |i: usize| {
            (words[i] as u128) << 64
                | (words[i + 1] as u128) << 96
                | words[i + 2] as u128
                | (words[i + 3] as u128) << 32
        };
        let inc = pair(4) << 1 | 1;
        let mut g = Self {
            state: inc.wrapping_add(pair(0)),
            inc,
        };
        g.step();
        g
    }
    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(0x2360ed051fc65da44385df649fccf645)
            .wrapping_add(self.inc);
    }
    pub fn random(&mut self) -> f64 {
        self.step();
        let x = ((self.state >> 64) as u64 ^ self.state as u64)
            .rotate_right((self.state >> 122) as u32);
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
}
#[test]
fn numpy_sequence() {
    let mut g = Probe::new(0);
    assert_eq!(
        [g.random(), g.random(), g.random()],
        [0.6369616873214543, 0.2697867137638703, 0.04097352393619469]
    );
    assert_eq!(Probe::new(42).random(), 0.7739560485559633);
    assert_eq!(Probe::new(1 << 40).random(), 0.3608095734199638);
}
