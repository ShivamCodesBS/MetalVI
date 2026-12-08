//! A radix-2 complex FFT for the DSP's power-of-two block sizes (512 to 4096 points).
//!
//! Unnormalized both ways: `inverse(forward(x)) == n * x`. Twiddles are computed in `f64`
//! once per size, so the error stays near single-precision rounding.

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct C {
    pub re: f32,
    pub im: f32,
}

impl C {
    pub const ZERO: C = C { re: 0.0, im: 0.0 };

    pub fn new(re: f32, im: f32) -> C {
        C { re, im }
    }

    pub fn conj(self) -> C {
        C::new(self.re, -self.im)
    }

    pub fn mul(self, o: C) -> C {
        C::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

pub struct Fft {
    n: usize,
    /// `exp(-2 pi i k / n)` for `k < n / 2`.
    twiddles: Vec<C>,
    /// Bit-reversed index of each position.
    reversed: Vec<u32>,
}

impl Fft {
    pub fn new(n: usize) -> Fft {
        assert!(n.is_power_of_two() && n >= 2, "FFT size {n}");
        let bits = n.trailing_zeros();
        let twiddles = (0..n / 2)
            .map(|k| {
                let a = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
                C::new(a.cos() as f32, a.sin() as f32)
            })
            .collect();
        let reversed = (0..n as u32)
            .map(|i| i.reverse_bits() >> (32 - bits))
            .collect();
        Fft {
            n,
            twiddles,
            reversed,
        }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn forward(&self, x: &mut [C]) {
        self.run(x, false);
    }

    /// Unnormalized: the caller divides by `n`.
    pub fn inverse(&self, x: &mut [C]) {
        self.run(x, true);
    }

    fn run(&self, x: &mut [C], inverse: bool) {
        let n = self.n;
        assert_eq!(x.len(), n);
        for i in 0..n {
            let j = self.reversed[i] as usize;
            if i < j {
                x.swap(i, j);
            }
        }
        let mut half = 1;
        while half < n {
            let stride = n / (2 * half);
            for start in (0..n).step_by(2 * half) {
                for k in 0..half {
                    let mut w = self.twiddles[k * stride];
                    if inverse {
                        w = w.conj();
                    }
                    let a = x[start + k];
                    let b = x[start + k + half].mul(w);
                    x[start + k] = C::new(a.re + b.re, a.im + b.im);
                    x[start + k + half] = C::new(a.re - b.re, a.im - b.im);
                }
            }
            half *= 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dft(x: &[C], sign: f64) -> Vec<C> {
        let n = x.len();
        (0..n)
            .map(|k| {
                let (mut re, mut im) = (0f64, 0f64);
                for (t, v) in x.iter().enumerate() {
                    let a = sign * 2.0 * std::f64::consts::PI * (k * t % n) as f64 / n as f64;
                    re += v.re as f64 * a.cos() - v.im as f64 * a.sin();
                    im += v.re as f64 * a.sin() + v.im as f64 * a.cos();
                }
                C::new(re as f32, im as f32)
            })
            .collect()
    }

    #[test]
    fn matches_a_plain_dft_both_ways() {
        for n in [2usize, 8, 64, 512] {
            let x: Vec<C> = (0..n)
                .map(|i| {
                    C::new(
                        ((i * 37 % 11) as f32 - 5.0) / 7.0,
                        ((i * 13 % 5) as f32 - 2.0) / 3.0,
                    )
                })
                .collect();
            let fft = Fft::new(n);
            let mut f = x.clone();
            fft.forward(&mut f);
            for (a, b) in f.iter().zip(dft(&x, -1.0)) {
                assert!(
                    (a.re - b.re).abs() < 1e-3 && (a.im - b.im).abs() < 1e-3,
                    "n {n}: {a:?} {b:?}"
                );
            }
            fft.inverse(&mut f);
            for (a, b) in f.iter().zip(&x) {
                assert!(
                    (a.re / n as f32 - b.re).abs() < 1e-5 && (a.im / n as f32 - b.im).abs() < 1e-5
                );
            }
        }
    }
}
