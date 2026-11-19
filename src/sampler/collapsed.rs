// EXPERIMENTAL: collapsed (position-marginalized), linearized morphology score.
//
// With transcript positions integrated out, the transcripts observed at origin
// voxel o are Poisson with intensity
//
//     I_og = Σ_v K(o - v) λ_{cell(v), g} + λ_bg,g
//
// where K is the diffusion kernel. Flipping voxel v from cell A to cell B changes
// I_og by K(o - v) Δλ_g at every origin within the kernel's support. Each such
// change is small, so to first order the log-likelihood change is
//
//     Δℓ ≈ Σ_t K(o_t - v) Δλ_{g_t} / I_t  -  exposure
//        = (φ_B - φ_A) · S(v)             -  exposure
//
// with S_k = K ⋆ u_k, u_k(o) = Σ_{t originating at o} θ_{g_t,k} / I_t. The exposure
// term is the existing Poisson point-process normalization in evaluate_proposal.
//
// `update` recomputes S once per iteration from the current morphology and
// parameters; morphology proposals then read it (frozen within the iteration).
//
// Restrictions (exploratory): no unfactored genes, and the kernel acts only in
// x/y (each z-layer is treated independently).

use super::transcriptrepo::{VoxelDiffusionPrior, two_sided_pmf};
use super::transcripts::BACKGROUND_CELL;
use super::voxelcheckerboard::{Voxel, VoxelCheckerboard};
use super::{ModelParams, ModelPriors};
use log::info;
use ndarray::s;
use rand::{Rng, rng};
use rayon::prelude::*;
use std::time::Instant;

pub struct CollapsedField {
    // grid origin and shape, in voxel coordinates
    i0: i32,
    j0: i32,
    ni: usize,
    nj: usize,
    nk: usize,
    nh: usize,

    // 1D two-sided kernels (normalized), centered at index (len-1)/2
    kernel_near: Vec<f32>,
    kernel_far: Vec<f32>,
    p_far: f32,

    // [nk, ni, nj, nh] S field read by morphology proposals
    s: Vec<f32>,

    // scratch buffers, same shape as s
    buf_a: Vec<f32>,
    buf_tmp: Vec<f32>,

    // Transcripts bucketed by origin grid cell (CSR, row = flat grid index)
    origin_offsets: Vec<u32>,
    origin_transcripts: Vec<u32>,

    // [ntranscripts in CSR order] current marginal intensity I_t
    intensity: Vec<f32>,

    // recompute every `update_interval` calls to `maybe_update`
    update_interval: usize,
    ncalls: usize,
}

impl CollapsedField {
    pub fn new(
        voxels: &VoxelCheckerboard,
        priors: &ModelPriors,
        params: &ModelParams,
        update_interval: usize,
    ) -> Self {
        assert!(
            params.nunfactored == 0,
            "collapsed morphology requires --nunfactored 0"
        );
        let t0 = Instant::now();
        let qs = voxels.quadsize as i32;
        let umin = voxels.quads_coords.iter().map(|q| q.0).min().unwrap() as i32;
        let umax = voxels.quads_coords.iter().map(|q| q.0).max().unwrap() as i32;
        let vmin = voxels.quads_coords.iter().map(|q| q.1).min().unwrap() as i32;
        let vmax = voxels.quads_coords.iter().map(|q| q.1).max().unwrap() as i32;
        let i0 = umin * qs;
        let j0 = vmin * qs;
        let ni = ((umax - umin + 1) * qs) as usize;
        let nj = ((vmax - vmin + 1) * qs) as usize;
        let nk = (voxels.kmax + 1) as usize;
        let nh = params.nhidden();

        const EPS: f32 = 1e-5;
        let normalize = |mut v: Vec<f32>| {
            let s: f32 = v.iter().sum();
            v.iter_mut().for_each(|x| *x /= s);
            v
        };
        let kernel_near = normalize(two_sided_pmf(
            VoxelDiffusionPrior::new(voxels.voxelsize, priors.σ_xy_diffusion_near, EPS).pmf,
        ));
        let kernel_far = normalize(two_sided_pmf(
            VoxelDiffusionPrior::new(voxels.voxelsize, priors.σ_xy_diffusion_far, EPS).pmf,
        ));

        // bucket transcripts by origin voxel
        let ngrid = nk * ni * nj;
        let grid_index = |v: Voxel| -> Option<usize> {
            let [i, j, k] = v.coords();
            let (ii, jj) = (i - i0, j - j0);
            if ii < 0
                || jj < 0
                || ii as usize >= ni
                || jj as usize >= nj
                || k < 0
                || k as usize >= nk
            {
                None
            } else {
                Some((k as usize * ni + ii as usize) * nj + jj as usize)
            }
        };
        let mut counts = vec![0u32; ngrid + 1];
        let idxs: Vec<Option<usize>> = voxels
            .transcript_fixed_state
            .iter()
            .map(|st| grid_index(st.original_voxel))
            .collect();
        for g in idxs.iter().flatten() {
            counts[*g + 1] += 1;
        }
        for x in 1..=ngrid {
            counts[x] += counts[x - 1];
        }
        let origin_offsets = counts.clone();
        let mut fill = counts;
        let mut origin_transcripts = vec![0u32; origin_offsets[ngrid] as usize];
        for (t, g) in idxs.iter().enumerate() {
            if let Some(g) = g {
                origin_transcripts[fill[*g] as usize] = t as u32;
                fill[*g] += 1;
            }
        }
        let nskipped = idxs.iter().filter(|g| g.is_none()).count();

        info!(
            "collapsed field: grid {nk}x{ni}x{nj}x{nh}, kernels {}/{} taps, {} transcripts outside grid, {:?}",
            kernel_near.len(),
            kernel_far.len(),
            nskipped,
            t0.elapsed()
        );

        let n = ngrid * nh;
        CollapsedField {
            i0,
            j0,
            ni,
            nj,
            nk,
            nh,
            kernel_near,
            kernel_far,
            p_far: priors.p_diffusion,
            s: vec![0.0; n],
            buf_a: vec![0.0; n],
            buf_tmp: vec![0.0; n],
            intensity: vec![0.0; origin_transcripts.len()],
            origin_offsets,
            origin_transcripts,
            update_interval: update_interval.max(1),
            ncalls: 0,
        }
    }

    // Recompute the field on the first call and every `update_interval` calls after.
    pub fn maybe_update(&mut self, voxels: &VoxelCheckerboard, params: &ModelParams) {
        if self.ncalls % self.update_interval == 0 {
            self.update(voxels, params);
        }
        self.ncalls += 1;
    }

    #[inline]
    fn grid_index(&self, v: Voxel) -> Option<usize> {
        let [i, j, k] = v.coords();
        let (ii, jj) = (i - self.i0, j - self.j0);
        if ii < 0
            || jj < 0
            || ii as usize >= self.ni
            || jj as usize >= self.nj
            || k < 0
            || k as usize >= self.nk
        {
            None
        } else {
            Some((k as usize * self.ni + ii as usize) * self.nj + jj as usize)
        }
    }

    // S_k(v) for the given voxel, or None if outside the grid.
    #[inline]
    pub fn s_at(&self, v: Voxel) -> Option<&[f32]> {
        self.grid_index(v)
            .map(|g| &self.s[g * self.nh..(g + 1) * self.nh])
    }

    // Separable blur with the two-component kernel: dst = (1-p) Kn⋆src + p Kf⋆src.
    // Blurs buf_a into s.
    fn blur(&mut self) {
        let (ni, nj, nh) = (self.ni, self.nj, self.nh);
        let row_len = nj * nh;
        let (src, dst) = (&self.buf_a, &mut self.s);
        let tmp = &mut self.buf_tmp;
        dst.par_iter_mut().for_each(|x| *x = 0.0);

        for (kernel, w) in [
            (&self.kernel_near, 1.0 - self.p_far),
            (&self.kernel_far, self.p_far),
        ] {
            if w == 0.0 {
                continue;
            }
            let c = ((kernel.len() - 1) / 2) as isize;

            // pass along j (within rows)
            tmp.par_chunks_mut(row_len)
                .zip(src.par_chunks(row_len))
                .for_each(|(out_row, in_row)| {
                    out_row.iter_mut().for_each(|x| *x = 0.0);
                    // one contiguous shifted axpy per tap: out[j] += k_d in[j + δ]
                    for (d, &kd) in kernel.iter().enumerate() {
                        let δ = d as isize - c;
                        let lo = (-δ).max(0) as usize;
                        let hi = (nj as isize - δ).min(nj as isize);
                        if hi <= lo as isize {
                            continue;
                        }
                        let hi = hi as usize;
                        let out = &mut out_row[lo * nh..hi * nh];
                        let src_lo = (lo as isize + δ) as usize;
                        let inp = &in_row[src_lo * nh..(src_lo + hi - lo) * nh];
                        for (o, &x) in out.iter_mut().zip(inp) {
                            *o += kd * x;
                        }
                    }
                });

            // pass along i (across rows), accumulate weighted into dst.
            //
            // Tiled: each task owns a block of BI output rows and walks it in
            // column strips of BJ voxels, so the (BI + taps) input row segments
            // it touches stay in cache instead of re-streaming whole rows from
            // memory once per tap.
            const BI: usize = 32;
            const BJ: usize = 32;
            let tmp_ro: &Vec<f32> = tmp;
            dst.par_chunks_mut(row_len * BI)
                .enumerate()
                .for_each(|(blk, out_blk)| {
                    let nrows = out_blk.len() / row_len;
                    for js in (0..nj).step_by(BJ) {
                        let (a, b) = (js * nh, (js + BJ).min(nj) * nh);
                        for r in 0..nrows {
                            let row = blk * BI + r;
                            let k = row / ni;
                            let i = (row % ni) as isize;
                            let out = &mut out_blk[r * row_len + a..r * row_len + b];
                            for (d, &kd) in kernel.iter().enumerate() {
                                let ii = i + d as isize - c;
                                if ii < 0 || ii >= ni as isize {
                                    continue;
                                }
                                let src_row = (k * ni + ii as usize) * row_len;
                                let inp = &tmp_ro[src_row + a..src_row + b];
                                let wk = w * kd;
                                for (o, &x) in out.iter_mut().zip(inp) {
                                    *o += wk * x;
                                }
                            }
                        }
                    }
                });
        }
    }

    pub fn update(&mut self, voxels: &VoxelCheckerboard, params: &ModelParams) {
        let t0 = Instant::now();
        let (i0, j0, ni, nj, nh) = (self.i0, self.j0, self.ni, self.nj, self.nh);
        let row_len = nj * nh;

        // 1. rasterize Φ into buf_a
        {
            let states = voxels.states_view();
            self.buf_a
                .par_chunks_mut(row_len)
                .enumerate()
                .for_each(|(row, out_row)| {
                    let k = (row / ni) as i32;
                    let i = (row % ni) as i32 + i0;
                    for j in 0..nj {
                        let out = &mut out_row[j * nh..(j + 1) * nh];
                        let cell = states.get_voxel_cell(Voxel::new(i, j as i32 + j0, k));
                        if cell == BACKGROUND_CELL {
                            out.iter_mut().for_each(|x| *x = 0.0);
                        } else {
                            let φ_c = params.φ.row(cell as usize);
                            for (o, &x) in out.iter_mut().zip(φ_c.iter()) {
                                *o = x;
                            }
                        }
                    }
                });
        }

        let t_raster = t0.elapsed();

        // 2. B = K ⋆ Φ  (into s)
        self.blur();
        let t_blur1 = t0.elapsed();

        // 3. I_t = θ_g · B(o_t) + λ_bg;   u(o) = Σ_t θ_g / I_t  (into buf_a)
        {
            let b = &self.s;
            let offsets = &self.origin_offsets;
            let txs = &self.origin_transcripts;
            // split intensity into per-row slices matching CSR row ranges
            let mut intensity_rows: Vec<&mut [f32]> = Vec::with_capacity(self.nk * ni);
            let mut rest: &mut [f32] = &mut self.intensity;
            for row in 0..self.nk * ni {
                let lo = offsets[row * nj] as usize;
                let hi = offsets[(row + 1) * nj] as usize;
                let (a, r) = rest.split_at_mut(hi - lo);
                intensity_rows.push(a);
                rest = r;
            }

            self.buf_a
                .par_chunks_mut(row_len)
                .zip(intensity_rows.into_par_iter())
                .enumerate()
                .for_each(|(row, (u_row, int_row))| {
                    u_row.iter_mut().for_each(|x| *x = 0.0);
                    let row_lo = offsets[row * nj] as usize;
                    for j in 0..nj {
                        let g = row * nj + j;
                        let (lo, hi) = (offsets[g] as usize, offsets[g + 1] as usize);
                        if lo == hi {
                            continue;
                        }
                        let b_o = &b[g * nh..(g + 1) * nh];
                        let u_o = &mut u_row[j * nh..(j + 1) * nh];
                        for pos in lo..hi {
                            let t = txs[pos] as usize;
                            let st = voxels.transcript_fixed_state[t];
                            let gene = st.gene as usize;
                            let density = voxels.get_voxel_density(st.original_voxel);
                            let λ_bg = params.λ_bg[[gene, st.original_voxel.k() as usize, density]];
                            let θ_g = params.θ.slice(s![gene, ..]);
                            let mut it = λ_bg;
                            for (&θ, &bb) in θ_g.iter().zip(b_o) {
                                it += θ * bb;
                            }
                            int_row[pos - row_lo] = it;
                            let inv = it.recip();
                            for (u, &θ) in u_o.iter_mut().zip(θ_g.iter()) {
                                *u += θ * inv;
                            }
                        }
                    }
                });
        }

        let t_u = t0.elapsed();

        // 4. S = K ⋆ u  (into s)
        self.blur();

        info!(
            "collapsed field update: {:?} (raster {:?}, blur {:?}, intensity {:?}, blur {:?})",
            t0.elapsed(),
            t_raster,
            t_blur1 - t_raster,
            t_u - t_blur1,
            t0.elapsed() - t_u
        );

        if let Some(n) = std::env::var("PROSEG_COLLAPSED_CHECK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            self.check_linearization(voxels, params, n);
        }
    }

    // Debug: compare the linearized score against the exact change in the
    // marginal log-likelihood (data term only) for random boundary flips, and
    // against the current (sampled-position) data term.
    fn check_linearization(&self, voxels: &VoxelCheckerboard, params: &ModelParams, n: usize) {
        let states = voxels.states_view();
        let mut rng = rng();
        let (ni, nj, nh) = (self.ni, self.nj, self.nh);
        let cn = ((self.kernel_near.len() - 1) / 2) as i32;
        let cf = ((self.kernel_far.len() - 1) / 2) as i32;
        let r = cn.max(cf);
        let kern = |di: i32, dj: i32| -> f32 {
            let mut v = 0.0;
            if di.abs() <= cn && dj.abs() <= cn {
                v += (1.0 - self.p_far)
                    * self.kernel_near[(di + cn) as usize]
                    * self.kernel_near[(dj + cn) as usize];
            }
            if di.abs() <= cf && dj.abs() <= cf {
                v += self.p_far
                    * self.kernel_far[(di + cf) as usize]
                    * self.kernel_far[(dj + cf) as usize];
            }
            v
        };

        let mut rows = Vec::new();
        let mut tries = 0;
        while rows.len() < n && tries < 100 * n {
            tries += 1;
            let i = rng.random_range(0..ni) as i32 + self.i0;
            let j = rng.random_range(0..nj) as i32 + self.j0;
            let k = rng.random_range(0..self.nk) as i32;
            let v = Voxel::new(i, j, k);
            let a = states.get_voxel_cell(v);
            let nbrs = v.von_neumann_neighborhood_xy();
            let nb = nbrs[rng.random_range(0..4)];
            let b = states.get_voxel_cell(nb);
            if a == b {
                continue;
            }
            let φ_of = |c: u32| -> Vec<f32> {
                if c == BACKGROUND_CELL {
                    vec![0.0; nh]
                } else {
                    params.φ.row(c as usize).to_vec()
                }
            };
            let (φa, φb) = (φ_of(a), φ_of(b));
            let dφ: Vec<f32> = φb.iter().zip(&φa).map(|(x, y)| x - y).collect();

            let linear: f64 = self
                .s_at(v)
                .unwrap()
                .iter()
                .zip(&dφ)
                .map(|(&s, &d)| (s * d) as f64)
                .sum();

            let mut exact = 0.0f64;
            let mut lin_check = 0.0f64;
            for di in -r..=r {
                for dj in -r..=r {
                    let o = Voxel::new(i + di, j + dj, k);
                    let Some(g) = self.grid_index(o) else {
                        continue;
                    };
                    let kv = kern(di, dj);
                    if kv == 0.0 {
                        continue;
                    }
                    let (lo, hi) = (
                        self.origin_offsets[g] as usize,
                        self.origin_offsets[g + 1] as usize,
                    );
                    for pos in lo..hi {
                        let t = self.origin_transcripts[pos] as usize;
                        let gene = voxels.transcript_fixed_state[t].gene as usize;
                        let θ_g = params.θ.row(gene);
                        let dλ: f32 = θ_g.iter().zip(&dφ).map(|(x, y)| x * y).sum();
                        let x = (kv * dλ / self.intensity[pos]) as f64;
                        exact += x.ln_1p();
                        lin_check += x;
                    }
                }
            }

            // current scheme: transcripts currently located in v ride with it
            let mut current = 0.0f64;
            for t in voxels.voxel_index.voxel_transcripts(v) {
                let st = voxels.transcript_fixed_state[t as usize];
                let gene = st.gene as usize;
                let density = voxels.get_voxel_density(st.original_voxel);
                let λ_bg = params.λ_bg[[gene, st.original_voxel.k() as usize, density]];
                let θ_g = params.θ.row(gene);
                let λa: f32 = θ_g.iter().zip(&φa).map(|(x, y)| x * y).sum();
                let λb: f32 = θ_g.iter().zip(&φb).map(|(x, y)| x * y).sum();
                current += ((λb + λ_bg) / (λa + λ_bg)).ln() as f64;
            }
            rows.push((linear, lin_check, exact, current));
        }

        let m = rows.len() as f64;
        let corr = |f: &dyn Fn(&(f64, f64, f64, f64)) -> f64,
                    g: &dyn Fn(&(f64, f64, f64, f64)) -> f64| {
            let (mx, my) = (
                rows.iter().map(f).sum::<f64>() / m,
                rows.iter().map(g).sum::<f64>() / m,
            );
            let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
            for r in &rows {
                let (dx, dy) = (f(r) - mx, g(r) - my);
                sxy += dx * dy;
                sxx += dx * dx;
                syy += dy * dy;
            }
            sxy / (sxx * syy).sqrt()
        };
        let rmse = rows.iter().map(|r| (r.0 - r.2).powi(2)).sum::<f64>() / m;
        let mean_abs_exact = rows.iter().map(|r| r.2.abs()).sum::<f64>() / m;
        let max_dev = rows.iter().map(|r| (r.0 - r.2).abs()).fold(0.0, f64::max);
        let sign_agree = rows.iter().filter(|r| (r.0 > 0.0) == (r.2 > 0.0)).count() as f64 / m;
        println!(
            "COLLAPSEDCHECK\tn={}\tfield_vs_direct_linear_maxdiff={:.3e}\tcorr(lin,exact)={:.4}\trmse={:.3}\tmean|exact|={:.3}\tmax|lin-exact|={:.3}\tsign_agree={:.3}\tcorr(current,exact)={:.4}",
            rows.len(),
            rows.iter().map(|r| (r.0 - r.1).abs()).fold(0.0, f64::max),
            corr(&|r| r.0, &|r| r.2),
            rmse.sqrt(),
            mean_abs_exact,
            max_dev,
            sign_agree,
            corr(&|r| r.3, &|r| r.2),
        );
    }
}
