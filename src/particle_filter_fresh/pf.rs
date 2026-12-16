// Rust bootstrap particle filter (CPU, single thread), a direct port of pf.cpp.
// Plain rustc, no crates. Build flags (see src/run_particle_filter_fresh):
//   -C opt-level=0..3, -C target-cpu=native
//   --cfg f64   working precision float64 (default float32)
//   --cfg fast  arithmetic via f32/f64::algebraic_* (Rust's closest stable analogue of
//               -ffast-math: allows reassociation and FMA contraction; exp/ln stay libm)
// Reads ground truth and shared random numbers from data/*.bin (see generate.py).
use std::io::Write;
use std::time::Instant;

#[cfg(not(f64))]
type Real = f32;
#[cfg(f64)]
type Real = f64;

const A: Real = 0.9;
const Q: Real = 1.0;
const R: Real = 0.5;
const P0: Real = 1.0;
const T: usize = 100;
const N: usize = 1024;
const REPS: usize = 200;
const WARMUP: usize = 10;

#[cfg(not(fast))]
mod ops {
    use super::Real;
    #[inline(always)] pub fn add(a: Real, b: Real) -> Real { a + b }
    #[inline(always)] pub fn mul(a: Real, b: Real) -> Real { a * b }
    #[inline(always)] pub fn sub(a: Real, b: Real) -> Real { a - b }
    #[inline(always)] pub fn div(a: Real, b: Real) -> Real { a / b }
}
#[cfg(fast)]
mod ops {
    use super::Real;
    #[inline(always)] pub fn add(a: Real, b: Real) -> Real { a.algebraic_add(b) }
    #[inline(always)] pub fn mul(a: Real, b: Real) -> Real { a.algebraic_mul(b) }
    #[inline(always)] pub fn sub(a: Real, b: Real) -> Real { a.algebraic_sub(b) }
    #[inline(always)] pub fn div(a: Real, b: Real) -> Real { a.algebraic_div(b) }
}
use ops::{add, div, mul, sub};

/// data/*.bin are float32; upcast to Real on load.
fn read_bin(path: &str, n: usize) -> Vec<Real> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert_eq!(bytes.len(), 4 * n, "{path}: wrong size");
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as Real).collect()
}

fn pf(y: &[Real], e0: &[Real], eps: &[Real], u: &[Real]) -> f64 {
    let sq = Q.sqrt();
    let sp = P0.sqrt();
    let log_norm = (-0.5 * (2.0 * std::f64::consts::PI * R as f64).ln()) as Real;
    let log_n = (N as f64).ln();
    let mut x: Vec<Real> = e0.iter().map(|&e| mul(sp, e)).collect();
    let mut xn = vec![0.0 as Real; N];
    let mut logw = vec![0.0 as Real; N];
    let mut cdf = vec![0.0 as Real; N];
    let mut log_z = 0.0f64;
    for t in 0..T {
        let e = &eps[t * N..(t + 1) * N];
        let mut m = Real::NEG_INFINITY;
        for i in 0..N {
            x[i] = add(mul(A, x[i]), mul(sq, e[i]));
            let d = sub(y[t], x[i]);
            logw[i] = add(div(mul(mul(-0.5, d), d), R), log_norm);
            if m < logw[i] { m = logw[i]; }
        }
        let mut c: Real = 0.0;
        for i in 0..N {
            c = add(c, sub(logw[i], m).exp());
            cdf[i] = c;
        }
        log_z += m as f64 + (c as f64).ln() - log_n;
        let scale = div(c, N as Real);
        // targets are increasing, so one merge pass == searchsorted(side='left')
        let mut j = 0usize;
        for i in 0..N {
            let target = mul(add(i as Real, u[t]), scale);
            while j < N - 1 && cdf[j] < target { j += 1; }
            xn[i] = x[j];
        }
        std::mem::swap(&mut x, &mut xn);
    }
    log_z
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: {} data_dir out.csv", args[0]);
        std::process::exit(1);
    }
    let d = &args[1];
    let y = read_bin(&format!("{d}/y.bin"), T);
    let e0 = read_bin(&format!("{d}/e0.bin"), N);
    let eps = read_bin(&format!("{d}/eps.bin"), T * N);
    let u = read_bin(&format!("{d}/u.bin"), T);
    let mut rows = String::from("time_s,logZ\n");
    for rep in 0..WARMUP + REPS {
        let t0 = Instant::now();
        let lz = pf(std::hint::black_box(&y), &e0, &eps, &u);
        let dt = t0.elapsed().as_secs_f64();
        if rep >= WARMUP { rows.push_str(&format!("{dt:.9e},{lz:.9}\n")); }
    }
    std::fs::File::create(&args[2]).and_then(|mut f| f.write_all(rows.as_bytes()))
        .unwrap_or_else(|e| panic!("{}: {e}", args[2]));
}
