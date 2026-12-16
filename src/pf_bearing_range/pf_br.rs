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
//   optimised  the same model, written for speed (same results up to rounding):
//              - prediction and likelihood fused in one loop over flat slices that LLVM
//                vectorises (AVX2: 4 particles at a time): no library calls, no bounds checks;
//              - sin/cos of the turn angle by a Taylor series (|w dt| <= 0.75; otherwise a scalar
//                fallback with the library functions), atan2 and exp by branch-free Cephes
//                polynomials (errors <= 4.5e-16 absolute and 3.2e-16 relative);
//              - 1/w computed once; the bearing residual taken directly as the angle between the
//                particle's direction and the measured bearing (one atan2, no wrap);
//              - resampling on the unnormalised linear-scale CDF in particle order (no sort, no
//                logs), offsets (j + u) c_N / N; the same exponentials also give log Z.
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

/// sin and cos for |x| <= 0.75 by Taylor series to x^21 (error <= 1.2e-16 there).
#[inline(always)]
fn sincos_small(x: f64) -> (f64, f64) {
    const SC: [f64; 10] = [1.0 / 6.0, 1.0 / 120.0, 1.0 / 5040.0, 1.0 / 362880.0, 1.0 / 39916800.0,
        1.0 / 6227020800.0, 1.0 / 1307674368000.0, 1.0 / 355687428096000.0,
        1.0 / 121645100408832000.0, 1.0 / 51090942171709440000.0];
    const CC: [f64; 10] = [0.5, 1.0 / 24.0, 1.0 / 720.0, 1.0 / 40320.0, 1.0 / 3628800.0,
        1.0 / 479001600.0, 1.0 / 87178291200.0, 1.0 / 20922789888000.0,
        1.0 / 6402373705728000.0, 1.0 / 2432902008176640000.0];
    let x2 = x * x;
    let (mut s, mut c) = (SC[9], CC[9]);
    for k in (0..9).rev() { s = SC[k] - x2 * s; c = CC[k] - x2 * c; }
    (x * (1.0 - x2 * s), 1.0 - x2 * c)
}
const SMALL_ANGLE: f64 = 0.75;

/// atan2 without branches: Cephes atan (reduction at tan(pi/8)) and quadrant selects.
#[inline(always)]
fn atan2_bf(y: f64, x: f64) -> f64 {
    const P: [f64; 5] = [-8.750608600031904122785e-1, -1.615753718733365076637e1,
        -7.500855792314704667340e1, -1.228866684490136173410e2, -6.485021904942025371773e1];
    const Q: [f64; 5] = [2.485846490142306297962e1, 1.650270098316988542046e2,
        4.328810604912902668951e2, 4.853903996359136964868e2, 1.945506571482613964425e2];
    let (ax, ay) = (x.abs(), y.abs());
    let swap = ay > ax;
    let (num, den) = if swap { (ax, ay) } else { (ay, ax) };
    let t = num / den; // in [0, 1]
    let big = t > 0.41421356237309504880; // tan(pi/8)
    let z = if big { (t - 1.0) / (t + 1.0) } else { t };
    let base = if big { std::f64::consts::FRAC_PI_4 } else { 0.0 };
    let z2 = z * z;
    let p = (((P[0] * z2 + P[1]) * z2 + P[2]) * z2 + P[3]) * z2 + P[4];
    let q = ((((z2 + Q[0]) * z2 + Q[1]) * z2 + Q[2]) * z2 + Q[3]) * z2 + Q[4];
    let mut r = base + (z + z * z2 * p / q);
    if swap { r = std::f64::consts::FRAC_PI_2 - r; }
    if x < 0.0 { r = std::f64::consts::PI - r; }
    if y < 0.0 { -r } else { r }
}

/// exp(x) for x <= 0 (Cephes exp: x = k ln2 + r, Pade approximant on r, 2^k built from bits);
/// 0 below -708.
#[inline(always)]
fn exp_bf(x: f64) -> f64 {
    const P: [f64; 3] = [1.26177193074810590878e-4, 3.02994407707441961300e-2, 9.99999999999999999910e-1];
    const Q: [f64; 4] = [3.00198505138664455042e-6, 2.52448340349684104192e-3, 2.27265548208155028766e-1, 2.0];
    let xc = x.max(-708.0);
    let k = (xc * std::f64::consts::LOG2_E).round();
    let r = xc - k * 6.93145751953125e-1 - k * 1.42860682030941723212e-6;
    let r2 = r * r;
    let px = r * ((P[0] * r2 + P[1]) * r2 + P[2]);
    let qx = ((Q[0] * r2 + Q[1]) * r2 + Q[2]) * r2 + Q[3];
    let e = 1.0 + 2.0 * px / (qx - px);
    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    if x < -708.0 { 0.0 } else { e * scale }
}

/// Optimised prediction + log-likelihood for all particles, fused in one loop. With SMALL (every
/// |w dt| <= SMALL_ANGLE) the loop has no library calls and vectorises.
#[inline(never)]
fn predict_loglik_opt<const SMALL: bool>(k: &K, s: &mut [Vec<f64>; 5], e: &[f64], ll: &mut [f64],
                                          cb: f64, sb: f64, zr: f64) {
    let n = ll.len();
    let [xs, vxs, ys, vys, ws] = s;
    let (xs, vxs, ys, vys, ws) = (&mut xs[..n], &mut vxs[..n], &mut ys[..n], &mut vys[..n], &mut ws[..n]);
    let e = &e[..5 * n];
    for i in 0..n {
        let (x, vx, y, vy, w) = (xs[i], vxs[i], ys[i], vys[i], ws[i]);
        let da = w * k.dt;
        let (sn, cs) = if SMALL { sincos_small(da) } else { da.sin_cos() };
        let iw = 1.0 / w;
        let (a, b) = (sn * iw, (1.0 - cs) * iw);
        let ei = &e[5 * i..5 * i + 5];
        let x1 = x + a * vx - b * vy + k.l00 * ei[0];
        let y1 = y + b * vx + a * vy + k.l00 * ei[2];
        let vx1 = vx * cs - vy * sn + (k.l10 * ei[0] + k.l11 * ei[1]);
        let vy1 = vx * sn + vy * cs + (k.l10 * ei[2] + k.l11 * ei[3]);
        xs[i] = x1; vxs[i] = vx1; ys[i] = y1; vys[i] = vy1; ws[i] = w + k.lw * ei[4];
        let (dx, dy) = (x1 - k.sx, y1 - k.sy);
        // Bearing residual zb - atan2(dy, dx), wrapped: the angle from (dx, dy) to (cos zb, sin zb).
        let db = atan2_bf(dx * sb - dy * cb, dx * cb + dy * sb);
        let dr = zr - (dx * dx + dy * dy).sqrt();
        let (p, q) = (db * k.u0, dr * k.u1);
        ll[i] = -0.5 * (k.mvn_const + (p * p + q * q));
    }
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
        if matched {
            for i in 0..n { ll[i] = predict_loglik(k, &mut s, i, &e[i * 5..i * 5 + 5], zb, zr); }
        } else {
            let (sb, cb) = zb.sin_cos();
            let wmax = s[4].iter().fold(0.0f64, |m, &w| m.max(w.abs()));
            if wmax * k.dt.abs() <= SMALL_ANGLE {
                predict_loglik_opt::<true>(k, &mut s, e, &mut ll, cb, sb, zr);
            } else {
                predict_loglik_opt::<false>(k, &mut s, e, &mut ll, cb, sb, zr);
            }
        }
        let t1 = Instant::now();
        if matched {
            log_z += logsumexp(&ll) - log_n;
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
            for i in 0..n { cdf[i] = exp_bf(ll[i] - m); }
            for i in 0..n { c += cdf[i]; cdf[i] = c; }
            log_z += c.ln() + m - log_n;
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
