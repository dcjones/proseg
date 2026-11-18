use log::trace;
use ndarray::s;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::time::Instant;

use crate::sampler::voxelcheckerboard::TranscriptFixedState;

use super::math::uniformly_imprecise_normal_prob;
use super::multinomial::Multinomial;
use super::transcripts::BACKGROUND_CELL;
use super::voxelcheckerboard::{QuadStatesView, Voxel, VoxelCheckerboard};
use super::{CountMatRowKey, ModelParams, ModelPriors};

use rand::rngs::ThreadRng;
use rand::{Rng, rng};

pub struct TranscriptRepo {
    proposal_near_xy_probs: Vec<f32>,
    proposal_far_xy_probs: Vec<f32>,
    proposal_z_probs: Vec<f32>,
    proposal_near_xy: Multinomial<f32>,
    proposal_far_xy: Multinomial<f32>,
    proposal_z: Multinomial<f32>,
    // squared sums of the 1D pmfs (2D mass of each kernel component)
    near_norm2: f32,
    far_norm2: f32,
}

fn sq_sum(v: &[f32]) -> f32 {
    let s: f32 = v.iter().sum();
    s * s
}

// Turn a one-sided distance pmf (index = |distance| in voxels) into a
// symmetric two-sided pmf centered at zero, so a sampled index minus the
// center yields a signed offset.
pub(crate) fn two_sided_pmf(mut pmf: Vec<f32>) -> Vec<f32> {
    pmf.reverse();
    let n = pmf.len();
    pmf.resize(2 * n - 1, 0.0);
    for i in 1..n {
        pmf[(n - 1) + i] = pmf[(n - 1) - i];
    }
    pmf
}

impl TranscriptRepo {
    pub fn new(priors: &ModelPriors, voxelsize: f32, voxelsize_z: f32) -> Self {
        const EPS: f32 = 1e-5;

        // The proposal distribution *is* the diffusion prior. Proposing new
        // positions relative to each transcript's original voxel (an
        // independence sampler) means the prior terms cancel in the
        // Metropolis-Hastings ratio, leaving only the likelihood ratio.
        let proposal_near_xy_probs =
            two_sided_pmf(VoxelDiffusionPrior::new(voxelsize, priors.σ_xy_diffusion_near, EPS).pmf);
        let proposal_far_xy_probs =
            two_sided_pmf(VoxelDiffusionPrior::new(voxelsize, priors.σ_xy_diffusion_far, EPS).pmf);
        let proposal_z_probs =
            two_sided_pmf(VoxelDiffusionPrior::new(voxelsize_z, priors.σ_z_diffusion, EPS).pmf);

        let proposal_near_xy = Multinomial::from_probs(&proposal_near_xy_probs);
        let proposal_far_xy = Multinomial::from_probs(&proposal_far_xy_probs);
        let proposal_z = Multinomial::from_probs(&proposal_z_probs);

        TranscriptRepo {
            near_norm2: sq_sum(&proposal_near_xy_probs),
            far_norm2: sq_sum(&proposal_far_xy_probs),
            proposal_near_xy_probs,
            proposal_far_xy_probs,
            proposal_z_probs,
            proposal_near_xy,
            proposal_far_xy,
            proposal_z,
        }
    }

    pub fn set_voxel_size(&mut self, priors: &ModelPriors, voxelsize: f32, voxelsize_z: f32) {
        const EPS: f32 = 1e-5;

        self.proposal_near_xy_probs =
            two_sided_pmf(VoxelDiffusionPrior::new(voxelsize, priors.σ_xy_diffusion_near, EPS).pmf);
        self.proposal_far_xy_probs =
            two_sided_pmf(VoxelDiffusionPrior::new(voxelsize, priors.σ_xy_diffusion_far, EPS).pmf);
        self.proposal_z_probs =
            two_sided_pmf(VoxelDiffusionPrior::new(voxelsize_z, priors.σ_z_diffusion, EPS).pmf);

        self.proposal_near_xy = Multinomial::from_probs(&self.proposal_near_xy_probs);
        self.proposal_far_xy = Multinomial::from_probs(&self.proposal_far_xy_probs);
        self.proposal_z = Multinomial::from_probs(&self.proposal_z_probs);
        self.near_norm2 = sq_sum(&self.proposal_near_xy_probs);
        self.far_norm2 = sq_sum(&self.proposal_far_xy_probs);
    }

    pub fn sample(
        &self,
        voxels: &mut VoxelCheckerboard,
        priors: &ModelPriors,
        params: &mut ModelParams,
        temperature: f32,
    ) {
        self.sample_ext(voxels, priors, params, temperature, false);
    }

    // EXPERIMENTAL: as `sample`, optionally tempering the diffusion prior along
    // with the likelihood (target ∝ (K·λ)^(1/T) rather than K·λ^(1/T)).
    pub fn sample_ext(
        &self,
        voxels: &mut VoxelCheckerboard,
        priors: &ModelPriors,
        params: &mut ModelParams,
        temperature: f32,
        temper_prior: bool,
    ) {
        let t0 = Instant::now();
        // All updates go through interior mutability: the position array is
        // AtomicU64 and the count matrices are row-locked / atomic, so we only
        // need a shared borrow and can iterate every transcript in parallel
        // (no quad partition, no cross-quad routing, no delta merge).
        let voxels: &VoxelCheckerboard = voxels;
        // States are fixed during repositioning, so take one lock-free view rather
        // than locking on every per-transcript cell lookup (two per transcript).
        let states = voxels.states_view();
        let ntranscripts = voxels.transcript_voxel.len();
        (0..ntranscripts)
            .into_par_iter()
            .for_each_init(rng, |rng, idx| {
                self.repo_transcript(
                    voxels,
                    &states,
                    rng,
                    priors,
                    params,
                    idx,
                    temperature,
                    temper_prior,
                );
            });
        trace!("transcript repo: {:?}", t0.elapsed());
    }

    // Propose and (if accepted) apply a repositioning move for a single
    // transcript. Voxel→cell assignments are fixed during repositioning, so
    // every transcript's move is independent of the others: it reads its own
    // current voxel/cell, proposes from its original voxel, and on acceptance
    // updates its position and moves its count between cells.
    #[allow(clippy::too_many_arguments)]
    fn repo_transcript(
        &self,
        voxels: &VoxelCheckerboard,
        states: &QuadStatesView,
        rng: &mut ThreadRng,
        priors: &ModelPriors,
        params: &ModelParams,
        idx: usize,
        temperature: f32,
        temper_prior: bool,
    ) {
        use std::sync::atomic::Ordering::Relaxed;

        let TranscriptFixedState {
            original_voxel,
            gene,
        } = voxels.transcript_fixed_state[idx];
        let gene = gene as usize;

        let current_voxel = Voxel::from_raw(voxels.transcript_voxel[idx].load(Relaxed));
        let cell = states.get_voxel_cell(current_voxel);

        // Independence proposal: draw a displacement from the diffusion prior
        // relative to the transcript's *original* voxel. The xy prior is a
        // mixture of two isotropic components, so pick the component once and
        // draw both axes from it (rather than sampling each axis from the
        // marginal mixture, which would decouple the components).
        let (proposal_xy, proposal_xy_probs) = if rng.random::<f32>() < priors.p_diffusion {
            (&self.proposal_far_xy, &self.proposal_far_xy_probs)
        } else {
            (&self.proposal_near_xy, &self.proposal_near_xy_probs)
        };
        let xy_center = ((proposal_xy_probs.len() - 1) / 2) as i32;
        let di = proposal_xy.sample1(rng) as i32 - xy_center;
        let dj = proposal_xy.sample1(rng) as i32 - xy_center;

        let z_center = ((self.proposal_z_probs.len() - 1) / 2) as i32;
        let dk = self.proposal_z.sample1(rng) as i32 - z_center;

        if original_voxel.k() + dk < 0 || original_voxel.k() + dk > voxels.kmax {
            return;
        }

        let neighbor = original_voxel.offset_coords(di, dj, dk);
        if neighbor.is_oob() {
            return;
        }

        // don't repo into a quad that doesn't exist
        let u = neighbor.i() as u32 / voxels.quadsize as u32;
        let v = neighbor.j() as u32 / voxels.quadsize as u32;
        if !voxels.quads_coords.contains(&(u, v)) {
            return;
        }

        let neighbor_cell = states.get_voxel_cell(neighbor);

        // If the move stays within the same cell (including
        // background→background), the Poisson rates are identical — same cell,
        // gene, and original voxel — so the acceptance ratio is exactly 1 and we
        // can accept without evaluating either λ dot product.
        // Prior tempering: the proposal is the prior K, so targeting
        // (K λ)^(1/T) adds a factor (K'/K)^(1/T - 1) to the acceptance ratio.
        let prior_factor = if temper_prior && temperature < 1.0 {
            let [ci, cj, _] = current_voxel.coords();
            let [oi, oj, _] = original_voxel.coords();
            let k_cur = self.kernel2d(ci - oi, cj - oj, priors.p_diffusion);
            let k_new = self.kernel2d(di, dj, priors.p_diffusion);
            (k_new / k_cur).powf(1.0 / temperature - 1.0)
        } else {
            1.0
        };

        let accept_prob = if cell == neighbor_cell {
            prior_factor
        } else {
            let density = voxels.get_voxel_density(original_voxel);
            let λ_bg = params.λ_bg[[gene, original_voxel.k() as usize, density]];
            let θ_g_factored = if gene < params.nunfactored {
                None
            } else {
                Some(params.θ.slice(s![gene, params.nunfactored..]))
            };

            let mut λ_current = λ_bg;
            if cell != BACKGROUND_CELL {
                λ_current += if gene < params.nunfactored {
                    params.φ[[cell as usize, gene]]
                } else {
                    params
                        .φ
                        .slice(s![cell as usize, params.nunfactored..])
                        .dot(&θ_g_factored.unwrap())
                };
            }

            let mut λ_proposed = λ_bg;
            if neighbor_cell != BACKGROUND_CELL {
                λ_proposed += if gene < params.nunfactored {
                    params.φ[[neighbor_cell as usize, gene]]
                } else {
                    params
                        .φ
                        .slice(s![neighbor_cell as usize, params.nunfactored..])
                        .dot(&θ_g_factored.unwrap())
                };
            }

            let ratio = λ_proposed / λ_current;
            // Annealing toward a greedy (hill-climbing) point estimate: tempering
            // the likelihood-ratio acceptance by 1/temperature sharpens it as
            // temperature → 0 (improving moves accepted, worsening moves rejected),
            // and recovers the exact Metropolis independence sampler at
            // temperature == 1. The prior terms already cancel (independence
            // proposal from the diffusion prior), so the ratio is purely the
            // likelihood ratio and tempering it is the correct annealed kernel.
            prior_factor
                * if temperature < 1.0 {
                    ratio.powf(1.0 / temperature)
                } else {
                    ratio
                }
        };

        if rng.random::<f32>() > accept_prob {
            return;
        }

        apply_move(
            voxels,
            params,
            idx,
            original_voxel,
            gene,
            cell,
            neighbor_cell,
            neighbor,
        );
    }

    // Diffusion prior mass at xy offset (di, dj), normalized per component.
    fn kernel2d(&self, di: i32, dj: i32, p_far: f32) -> f32 {
        let at = |pmf: &[f32], d: i32| -> f32 {
            let c = ((pmf.len() - 1) / 2) as i32;
            if d.abs() > c {
                0.0
            } else {
                pmf[(d + c) as usize]
            }
        };
        let n = &self.proposal_near_xy_probs;
        let f = &self.proposal_far_xy_probs;
        (1.0 - p_far) * at(n, di) * at(n, dj) / self.near_norm2
            + p_far * at(f, di) * at(f, dj) / self.far_norm2
    }

    // EXPERIMENTAL: assign each transcript by its exact cell posterior given
    // fixed morphology and parameters, P(c | o, g) ∝ w_c(o) (λ_cg + λ_bg), where
    // w_c(o) is the diffusion-kernel mass of cell c around origin voxel o (the
    // background region gets w_bg(o) λ_bg). Takes the argmax if temperature <=
    // 0.01, otherwise samples ∝ P^(1/T). Each transcript is placed at the
    // highest-kernel voxel of its chosen cell. x/y only (z layer kept).
    pub fn assign_cell_mode(
        &self,
        voxels: &mut VoxelCheckerboard,
        priors: &ModelPriors,
        params: &mut ModelParams,
        temperature: f32,
    ) {
        use rayon::prelude::*;
        use std::sync::atomic::Ordering::Relaxed;
        let t0 = Instant::now();
        let voxels: &VoxelCheckerboard = voxels;
        let params: &ModelParams = params;
        let states = voxels.states_view();
        let p_far = priors.p_diffusion;

        // 2D kernel support
        let r = ((self
            .proposal_far_xy_probs
            .len()
            .max(self.proposal_near_xy_probs.len())
            - 1)
            / 2) as i32;
        let mut offsets: Vec<(i32, i32, f32)> = Vec::new();
        for di in -r..=r {
            for dj in -r..=r {
                let k = self.kernel2d(di, dj, p_far);
                if k > 1e-7 {
                    offsets.push((di, dj, k));
                }
            }
        }

        // group transcripts by origin voxel
        let fixed = &voxels.transcript_fixed_state;
        let n = fixed.len();
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.par_sort_unstable_by_key(|&t| fixed[t as usize].original_voxel.raw());
        let mut groups: Vec<(usize, usize)> = Vec::new();
        let mut lo = 0;
        for i in 1..=n {
            if i == n
                || fixed[order[i] as usize].original_voxel
                    != fixed[order[lo] as usize].original_voxel
            {
                groups.push((lo, i));
                lo = i;
            }
        }

        groups.par_iter().for_each_init(rng, |rng, &(lo, hi)| {
            let o = fixed[order[lo] as usize].original_voxel;
            // (cell, kernel mass w, best voxel, best kernel value)
            let mut cands: Vec<(u32, f32, Voxel, f32)> = Vec::with_capacity(16);
            for &(di, dj, k) in &offsets {
                let v = o.offset_coords(di, dj, 0);
                if v.is_oob() {
                    continue;
                }
                let q = (
                    v.i() as u32 / voxels.quadsize as u32,
                    v.j() as u32 / voxels.quadsize as u32,
                );
                if !voxels.quads_coords.contains(&q) {
                    continue;
                }
                let c = states.get_voxel_cell(v);
                match cands.iter_mut().find(|x| x.0 == c) {
                    Some(x) => {
                        x.1 += k;
                        if k > x.3 {
                            x.2 = v;
                            x.3 = k;
                        }
                    }
                    None => cands.push((c, k, v, k)),
                }
            }
            if cands.is_empty() {
                return;
            }
            let density = voxels.get_voxel_density(o);
            let mut scores = vec![0f32; cands.len()];
            let mut w = vec![0f32; cands.len()];
            for &t in &order[lo..hi] {
                let idx = t as usize;
                let gene = fixed[idx].gene as usize;
                let λ_bg = params.λ_bg[[gene, o.k() as usize, density]];
                let θ_g = params.θ.row(gene);
                for (sc, cand) in scores.iter_mut().zip(&cands) {
                    let λ = if cand.0 == BACKGROUND_CELL {
                        λ_bg
                    } else {
                        params.φ.row(cand.0 as usize).dot(&θ_g) + λ_bg
                    };
                    *sc = cand.1 * λ;
                }
                let choice = if temperature <= 0.01 {
                    let mut best = 0;
                    for i in 1..scores.len() {
                        if scores[i] > scores[best] {
                            best = i;
                        }
                    }
                    best
                } else {
                    let m = scores.iter().cloned().fold(0.0, f32::max);
                    for (wi, sc) in w.iter_mut().zip(&scores) {
                        *wi = (sc / m).powf(1.0 / temperature);
                    }
                    let mut u = rng.random::<f32>() * w.iter().sum::<f32>();
                    let mut ch = w.len() - 1;
                    for (i, wi) in w.iter().enumerate() {
                        if u < *wi {
                            ch = i;
                            break;
                        }
                        u -= wi;
                    }
                    ch
                };
                let (new_cell, _, new_voxel, _) = cands[choice];
                let new_voxel = new_voxel.setk(o.k());
                let current_voxel = Voxel::from_raw(voxels.transcript_voxel[idx].load(Relaxed));
                let cell = states.get_voxel_cell(current_voxel);
                apply_move(voxels, params, idx, o, gene, cell, new_cell, new_voxel);
            }
        });
        trace!("cell-mode assignment: {:?}", t0.elapsed());
    }
}

// Move transcript `idx` to voxel `neighbor` (in `neighbor_cell`), updating the
// count tables. Same-cell moves (including background→background) leave the
// count table unchanged — same cell, gene, and original voxel → same
// density/layer key — so we skip them.
#[allow(clippy::too_many_arguments)]
fn apply_move(
    voxels: &VoxelCheckerboard,
    params: &ModelParams,
    idx: usize,
    original_voxel: Voxel,
    gene: usize,
    cell: u32,
    neighbor_cell: u32,
    neighbor: Voxel,
) {
    use std::sync::atomic::Ordering::Relaxed;
    if cell != neighbor_cell {
        let k_origin = original_voxel.k() as usize;
        let density = voxels.get_voxel_density(original_voxel);
        let key = CountMatRowKey::new(gene as u32, k_origin as u32, density as u8);

        if cell == BACKGROUND_CELL {
            params.unassigned_counts[density][k_origin].sub(gene, 1);
        } else {
            params.counts.row(cell as usize).write().sub(key, 1);
        }

        if neighbor_cell == BACKGROUND_CELL {
            params.unassigned_counts[density][k_origin].add(gene, 1);
        } else {
            params
                .counts
                .row(neighbor_cell as usize)
                .write()
                .add(key, 1);
        }
    }

    voxels.transcript_voxel[idx].store(neighbor.raw(), Relaxed);
}

pub(crate) struct VoxelDiffusionPrior {
    pub pmf: Vec<f32>,
}

// Simple memoized discrete distance prior
impl VoxelDiffusionPrior {
    pub(crate) fn new(voxelsize: f32, σ: f32, eps: f32) -> VoxelDiffusionPrior {
        let mut pmf = Vec::new();

        let mut d = 0.0;
        loop {
            let p =
                voxelsize * uniformly_imprecise_normal_prob(0.0, voxelsize, d, d + voxelsize, σ);
            pmf.push(p);
            if p < eps {
                break;
            }
            d += voxelsize;
        }

        VoxelDiffusionPrior { pmf }
    }
}
