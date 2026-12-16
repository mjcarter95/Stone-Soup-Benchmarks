// Bootstrap particle filter for the bearing-range scenario (CPU, single thread, float64).
// Plain rustc, no crates:  rustc --edition 2021 -C opt-level=3 -C target-cpu=native pf_br.rs
//
// Usage: pf_br <data_dir> <results_dir> matched|optimised <N> <reps> <warmup> [fresh]
//   writes <results_dir>/rust_<mode>_N<N>.csv (time_s, logZ per timed run).
//   With "fresh", each run draws its own random numbers (splitmix64 + Box-Muller) instead of
//   reading data/; writes rust_<mode>_fresh_N<N>.csv. Used for the statistical checks; the
//   rng_s column is the time to draw one run's random numbers (not included in time_s).
//
// Modes (see common.py and README.md):
//   matched    Stone Soup's algorithm step for step: ConstantTurn.function and the noise added
//              after it; CartesianToBearingRange.logpdf through SciPy's multivariate_normal
//              (whitening by a diagonal matrix, constants read from consts.bin); weights
//              log(1/N) + loglik normalised by logsumexp; SystematicResampler: stable argsort
//              of the log weights, log of the cumulative sum of exp(w - max), offsets
//              log(u/N + j/N), searchsorted (side='left').
//   optimised  the same prediction and likelihood; resampling on the unnormalised linear-scale
//              CDF in particle order (no sort, no logs), with offsets (j + u) c_N / N.
// log Z = sum_t [logsumexp(loglik_t) - log N] in both modes.
// Output columns: time_s, logZ, predict_likelihood_s, resample_s (resample_s includes log Z and
// the normalisation).
use std::io::Write;
use std::time::Instant;

const T: usize = 100;
const N_MAX: usize = 100_000;
const NCONST: usize = 22;

struct K {
    dt: f64, l00: f64, l10: f64, l11: f64, lw: f64, sx: f64, sy: f64, pi: f64, two_pi: f64,
    u0: f64, u1: f64, mvn_const: f64, m0: [f64; 5], sp0: [f64; 5],
}

fn read_f64(path: &str) -> Vec<f64> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn read_f32(path: &str, n: usize) -> Vec<f32> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    assert_eq!(b.len(), 4 * n, "{path}: wrong size");
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn load_consts(d: &str) -> K {
    let c = read_f64(&format!("{d}/consts.bin"));
    assert_eq!(c.len(), NCONST);
    K {
        dt: c[0], l00: c[1], l10: c[2], l11: c[3], lw: c[4], sx: c[5], sy: c[6], pi: c[7],
        two_pi: c[8], u0: c[9], u1: c[10], mvn_const: c[11],
        m0: [c[12], c[13], c[14], c[15], c[16]], sp0: [c[17], c[18], c[19], c[20], c[21]],
    }
}

/// Random numbers for one run: e0 (N x 5), eps (T x N x 5), u (T).
struct Noise { e0: Vec<f64>, eps: Vec<f64>, u: Vec<f64> }

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn uniform(&mut self) -> f64 { (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64) }
    fn normals(&mut self, out: &mut [f64]) {
        let mut i = 0;
        while i < out.len() {
            let u1 = 1.0 - self.uniform();   // (0, 1]
            let u2 = self.uniform();
            let r = (-2.0 * u1.ln()).sqrt();
            let a = 2.0 * std::f64::consts::PI * u2;
            out[i] = r * a.cos();
            if i + 1 < out.len() { out[i + 1] = r * a.sin(); }
            i += 2;
        }
    }
}

impl Noise {
    fn shared(d: &str, n: usize) -> Noise {
        let e0 = read_f32(&format!("{d}/e0.bin"), N_MAX * 5);
        let eps = read_f32(&format!("{d}/eps.bin"), T * N_MAX * 5);
        let u = read_f32(&format!("{d}/u.bin"), T);
        let mut ep = Vec::with_capacity(T * n * 5);
        for t in 0..T { ep.extend(eps[t * N_MAX * 5..(t * N_MAX + n) * 5].iter().map(|&v| v as f64)); }
        Noise { e0: e0[..n * 5].iter().map(|&v| v as f64).collect(), eps: ep,
                u: u.iter().map(|&v| v as f64).collect() }
    }
    fn fresh(rng: &mut Rng, n: usize) -> Noise {
        let mut e0 = vec![0.0; n * 5];
        let mut eps = vec![0.0; T * n * 5];
        rng.normals(&mut e0);
        rng.normals(&mut eps);
        Noise { e0, eps, u: (0..T).map(|_| rng.uniform()).collect() }
    }
}

/// numpy.remainder(a, b) for b > 0 (fmod, then shift into [0, b)).
#[inline(always)]
fn np_remainder(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 { if (b < 0.0) != (m < 0.0) { m + b } else { m } } else { 0.0 }
}

/// Predict particle i in place (ConstantTurn.function + noise) and return its log-likelihood
/// (CartesianToBearingRange.logpdf via scipy.stats.multivariate_normal).
#[inline(always)]
fn predict_loglik(k: &K, s: &mut [Vec<f64>; 5], i: usize, e: &[f64], zb: f64, zr: f64) -> f64 {
    let (x, vx, y, vy, w) = (s[0][i], s[1][i], s[2][i], s[3][i], s[4][i]);
    let da = w * k.dt;
    let (sn, cs) = (da.sin(), da.cos());
    let x1 = x + sn / w * vx - vy / w * (1.0 - cs);
    let vx1 = vx * cs - vy * sn;
    let y1 = vx / w * (1.0 - cs) + y + vy * sn / w;
    let vy1 = vx * sn + vy * cs;
    let x1 = x1 + k.l00 * e[0];
    let vx1 = vx1 + (k.l10 * e[0] + k.l11 * e[1]);
    let y1 = y1 + k.l00 * e[2];
    let vy1 = vy1 + (k.l10 * e[2] + k.l11 * e[3]);
    let w1 = w + k.lw * e[4];
    s[0][i] = x1; s[1][i] = vx1; s[2][i] = y1; s[3][i] = vy1; s[4][i] = w1;
    let dx = x1 - k.sx;
    let dy = y1 - k.sy;
    let rho = (dx * dx + dy * dy).sqrt();
    let phi = dy.atan2(dx);
    let db = np_remainder((zb - phi) + k.pi, k.two_pi) - k.pi;
    let dr = zr - rho;
    let (a, b) = (db * k.u0, dr * k.u1);
    -0.5 * (k.mvn_const + (a * a + b * b))
}

fn logsumexp(v: &[f64]) -> f64 {
    let m = v.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    m + v.iter().map(|&x| (x - m).exp()).sum::<f64>().ln()
}

/// Returns log Z; adds the time spent in prediction + likelihood and in resampling to `stages`.
fn pf(k: &K, z: &[f64], nz: &Noise, n: usize, matched: bool, stages: &mut [f64; 2]) -> f64 {
    let mut s: [Vec<f64>; 5] = std::array::from_fn(|d| (0..n).map(|i| k.m0[d] + k.sp0[d] * nz.e0[i * 5 + d]).collect());
    let mut s2: [Vec<f64>; 5] = std::array::from_fn(|_| vec![0.0; n]);
    let mut ll = vec![0.0; n];
    let mut w = vec![0.0; n];
    let mut cdf = vec![0.0; n];
    let mut order: Vec<usize> = (0..n).collect();
    let inv_n = 1.0 / n as f64;
    let log_w0 = inv_n.ln();
    let log_n = (n as f64).ln();
    let mut log_z = 0.0;
    for t in 0..T {
        let (zb, zr) = (z[2 * t], z[2 * t + 1]);
        let e = &nz.eps[t * n * 5..(t + 1) * n * 5];
        let t0 = Instant::now();
        for i in 0..n { ll[i] = predict_loglik(k, &mut s, i, &e[i * 5..i * 5 + 5], zb, zr); }
        let t1 = Instant::now();
        log_z += logsumexp(&ll) - log_n;
        if matched {
            // ParticleUpdater: w = log(1/N) + loglik, normalised by logsumexp.
            for i in 0..n { w[i] = log_w0 + ll[i]; }
            let lse = logsumexp(&w);
            for i in 0..n { w[i] -= lse; }
            // SystematicResampler.
            for (i, o) in order.iter_mut().enumerate() { *o = i; }
            order.sort_by(|&a, &b| w[a].total_cmp(&w[b]));   // stable, like kind='stable'
            let maxv = w[order[n - 1]];
            let mut c = 0.0;
            for j in 0..n { c += (w[order[j]] - maxv).exp(); cdf[j] = c.ln() + maxv; }
            let u_i = 0.0 + (inv_n - 0.0) * nz.u[t];
            let mut j = 0usize;
            for i in 0..n {
                let target = (u_i + inv_n * i as f64).ln();
                while j < n - 1 && cdf[j] < target { j += 1; }
                let src = order[j];
                for d in 0..5 { s2[d][i] = s[d][src]; }
            }
        } else {
            let m = ll.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let mut c = 0.0;
            for i in 0..n { c += (ll[i] - m).exp(); cdf[i] = c; }
            let scale = c / n as f64;
            let mut j = 0usize;
            for i in 0..n {
                let target = (i as f64 + nz.u[t]) * scale;
                while j < n - 1 && cdf[j] < target { j += 1; }
                for d in 0..5 { s2[d][i] = s[d][j]; }
            }
        }
        std::mem::swap(&mut s, &mut s2);
        stages[0] += (t1 - t0).as_secs_f64();
        stages[1] += t1.elapsed().as_secs_f64();
    }
    log_z
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 7 {
        eprintln!("usage: {} data_dir results_dir matched|optimised N reps warmup [fresh]", a[0]);
        std::process::exit(1);
    }
    let (d, out, mode) = (&a[1], &a[2], a[3].as_str());
    let matched = match mode { "matched" => true, "optimised" => false, _ => panic!("mode {mode}") };
    let n: usize = a[4].parse().unwrap();
    let reps: usize = a[5].parse().unwrap();
    let warmup: usize = a[6].parse().unwrap();
    let fresh = a.len() > 7 && a[7] == "fresh";
    assert!(n <= N_MAX);
    let k = load_consts(d);
    let z = read_f64(&format!("{d}/z.bin"));
    assert_eq!(z.len(), 2 * T);
    let mut rng = Rng(0x5EED ^ n as u64 ^ if matched { 0 } else { 1 << 40 });
    let shared = if fresh { None } else { Some(Noise::shared(d, n)) };
    let mut rows = String::from("time_s,logZ,predict_likelihood_s,resample_s,rng_s\n");
    for rep in 0..warmup + reps {
        let own;
        let tr = Instant::now();
        let nz = match &shared { Some(s) => s, None => { own = Noise::fresh(&mut rng, n); &own } };
        let rng_s = if fresh { tr.elapsed().as_secs_f64() } else { 0.0 };
        let mut st = [0.0f64; 2];
        let t0 = Instant::now();
        let lz = pf(&k, std::hint::black_box(&z), nz, n, matched, &mut st);
        let dt = t0.elapsed().as_secs_f64();
        if rep >= warmup { rows.push_str(&format!("{dt:.9e},{lz:.17e},{:.9e},{:.9e},{rng_s:.9e}\n", st[0], st[1])); }
    }
    let name = format!("{out}/rust_{mode}{}_N{n}.csv", if fresh { "_fresh" } else { "" });
    std::fs::create_dir_all(out).unwrap();
    std::fs::File::create(&name).and_then(|mut f| f.write_all(rows.as_bytes()))
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    println!("{name}");
}
