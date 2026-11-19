#![allow(confusable_idents)]

use clap::Parser;

mod anndata_input;
mod output;
mod sampler;
mod schemas;
mod spatialdata_input;
mod spatialdata_output;

use core::f32;
use indicatif::{ProgressBar, ProgressStyle};
use log::{info, trace, warn};
use rayon::current_num_threads;
use regex::Regex;
use sampler::collapsed::CollapsedField;
use sampler::paramoptimizer::ParamOptimizer;
use sampler::paramsampler::ParamSampler;
use sampler::transcriptrepo::TranscriptRepo;
use sampler::transcripts::{ParquetFmt, read_transcripts_csv, read_visium_data};
use sampler::voxelcheckerboard::{PixelTransform, VoxelCheckerboard};
use sampler::voxelsampler::{VOXEL_SAMPLING_BATCH_SIZE, VoxelSampler};
use sampler::{ModelParams, ModelPriors};
use std::collections::HashMap;
use std::env;
use std::path::Path;
use std::time::{Duration, Instant};

use anndata_input::read_anndata_zarr_transcripts;
use output::*;
use schemas::OutputFormat;
use spatialdata_input::{read_spatialdata_zarr_cell_polygons, read_spatialdata_zarr_transcripts};
use spatialdata_output::{
    write_dispersion_params_zarr, write_spatialdata_zarr, write_state_transitions_zarr,
    write_transcript_posteriors_zarr,
};

#[cfg(feature = "dhat-heap")]
#[global_allocator]
static ALLOC: dhat::Alloc = dhat::Alloc;

const DEFAULT_BURNIN_VOXEL_SIZE: f32 = 2.0;
const DEFAULT_VOXEL_SIZE: f32 = 1.0;
const DEFAULT_DIFFUSION_SIGMA_NEAR: f32 = 1.0;
const DEFAULT_DIFFUSION_SIGMA_FAR: f32 = 4.0;

#[derive(Parser)]
#[command(version = env!("PROSEG_VERSION"))]
#[command(name = "proseg")]
#[command(author = "Daniel C. Jones")]
#[command(
    about = "High-speed cell segmentation of transcript-resolution spatial transcriptomics data."
)]
struct Args {
    /// CSV with transcript information. How this is interpreted is determined
    /// either by using a preset (`--xenium`, `--cosmx`, `--cosmx-micron`, `--merfish`)
    /// or by manually setting column names using (`--x-column`, `--transcript-column`, etc).
    transcript_csv: String,

    /// Preset for 10X Xenium data
    #[arg(long, default_value_t = false)]
    xenium: bool,

    /// Preset for NanoString CosMx data that using pixel coordinates. Output will still be
    /// in microns.
    #[arg(long, default_value_t = false)]
    cosmx: bool,

    /// Preset for NanoString CosMx data that has been pre-scaled to microns.
    #[arg(long, default_value_t = false)]
    cosmx_micron: bool,

    /// Preset for Vizgen MERFISH/MERSCOPE.
    #[arg(long, default_value_t = false)]
    merscope: bool,

    /// Alias for preset for Vizgen MERFISH/MERSCOPE.
    #[arg(long, default_value_t = false)]
    merfish: bool,

    /// Input is a zarr encoded AnnData object
    #[arg(long, default_value_t = false)]
    anndata: bool,

    /// Input file is a zarr encoded spatialdata object
    #[arg(long, default_value_t = false)]
    zarr: bool,

    /// If specified, transcripts are read from the table, rather than from points
    #[arg(long, default_value = None)]
    spatialdata_table: Option<String>,

    /// Key in the AnnData obsm dict holding spot coordinates
    #[arg(long, default_value = "spatial")]
    anndata_coordinate_key: String,

    /// Regex pattern matching names of genes/features to be excluded
    #[arg(long, default_value = None)]
    excluded_genes: Option<String>,

    /// Initialize with cell assignments rather than nucleus assignments
    #[arg(long, default_value_t = false)]
    use_cell_initialization: bool,

    /// Preset for Visium HD
    #[arg(long, default_value_t = false)]
    visiumhd: bool,

    /// Specify if ids may be re-used in different fovs in the input data
    #[arg(long, default_value_t = false)]
    non_unique_cell_ids: bool,

    /// Name of column containing the feature/gene name
    #[arg(long, default_value = None)]
    gene_column: Option<String>,

    /// Name of column containing the transcript ID
    #[arg(long, default_value = None)]
    transcript_id_column: Option<String>,

    /// Cellpose cell masks matrix in .npy format.
    #[arg(long, default_value = None)]
    cellpose_masks: Option<String>,

    /// Cellpose cell masks matrix in .npy format which proseg will leave fixed.
    #[arg(long, default_value = None)]
    cellpose_masks_fixed: Option<String>,

    /// Exclude fixed cells from the background noise model.
    #[arg(long, default_value_t = false)]
    unmodeled_fixed_cells: bool,

    /// Spaceranger Visium HD segmentation parquet file.
    #[arg(long, default_value = None)]
    spaceranger_barcode_mappings: Option<String>,

    /// Cellpose cell probability matrix in .npy format.
    #[arg(long, default_value = None)]
    cellpose_cellprobs: Option<String>,

    // Affine x-coordinate transformation to transform mask pixels to slide microns.
    #[arg(long, value_delimiter = ' ', num_args = 3)]
    cellpose_x_transform: Option<Vec<f32>>,

    // Affine y-coordinate transformation to transform mask pixels to slide microns.
    #[arg(long, value_delimiter = ' ', num_args = 3)]
    cellpose_y_transform: Option<Vec<f32>>,

    // Scale in microns per pixel
    #[arg(long, default_value = None)]
    cellpose_scale: Option<f32>,

    #[arg(long, default_value_t = 0.85)]
    cellpose_cellprob_discount: f32,

    /// Expand initialized cells outward by this many voxels.
    #[arg(long, default_value_t = 0)]
    expand_initialized_cells: usize,

    /// Name of column containing the x coordinate
    #[arg(short, long, default_value = None)]
    x_column: Option<String>,

    /// Name of column containing the y coordinate
    #[arg(short, long, default_value = None)]
    y_column: Option<String>,

    /// Name of column containing the z coordinate
    #[arg(short, long, default_value = None)]
    z_column: Option<String>,

    /// Name of column containing the cellular compartment
    #[arg(long, default_value = None)]
    compartment_column: Option<String>,

    /// Value in the cellular compartment column indicated the nucleus
    #[arg(long, default_value = None)]
    compartment_nuclear: Option<String>,

    /// Name of column containing the field of view
    #[arg(long, default_value = None)]
    fov_column: Option<String>,

    /// Column indicating whether a transcript is assigned to a cell
    #[arg(long, default_value = None)]
    cell_assignment_column: Option<String>,

    /// Value in the cell assignment column indicating an unassigned transcript
    #[arg(long, default_value = None, allow_hyphen_values = true)]
    cell_assignment_unassigned: Option<String>,

    /// Name of column containing the cell ID
    #[arg(long, default_value = None)]
    cell_id_column: Option<String>,

    /// Value in the cell ID column indicating an unassigned transcript
    #[arg(long, default_value = None, allow_hyphen_values = true)]
    cell_id_unassigned: Option<String>,

    /// Name of column containing the quality value
    #[arg(long, default_value = None)]
    qv_column: Option<String>,

    /// Platform-specific format to use when reading parquet files
    #[arg(value_enum, default_value = "none")]
    parquet_fmt: ParquetFmt,

    /// Spatialdata cell boundary geometry to use as prior segmentation
    #[arg(long, default_value = None)]
    zarr_shape: Option<String>,

    /// Geometry column name for spatialdata cell boundaries
    #[arg(long, default_value = None)]
    zarr_shape_geometry_column: Option<String>,

    /// Cell ID column name for spatialdata cell boundaries
    #[arg(long, default_value = None)]
    zarr_shape_cell_id_column: Option<String>,

    /// Ignore the z coordinate if any, treating the data as 2D
    #[arg(long, default_value_t = false)]
    ignore_z_coord: bool,

    /// Filter out transcripts with quality values below this threshold
    #[arg(long, default_value = None)]
    min_qv: Option<f32>,

    /// Target number of cells per chunk in the parallelization scheme
    /// Smaller number enabled more parallelization, but too small a number
    /// risks inconsistent updates.
    #[arg(long, default_value_t = 100)]
    cells_per_chunk: usize,

    /// Number of components in the mixture model of cellular gene expression
    #[arg(long, default_value_t = 10)]
    ncomponents: usize,

    /// Number of factored metagenes in the latent space. The factorization is
    /// combinatorial, so a modest count is expressive; it needs to cover the number
    /// of distinct expression programs in the tissue (complex tissues may want more).
    #[arg(long, default_value_t = 50)]
    nhidden: usize,

    /// Number of layers of voxels in the z-axis used for segmentation
    #[arg(long, default_value_t = 4)]
    voxel_layers: usize,

    // /// Sampler schedule, indicating the number of iterations between doubling resolution.
    // #[arg(long, num_args=1.., value_delimiter=',', default_values_t=[150, 150, 300])]
    // schedule: Vec<usize>,

    // Number of initial burnin samples
    #[arg(long, default_value_t = 50)]
    burnin_samples: usize,

    // Number of (post-burnin) samples to run
    #[arg(long, default_value_t = 100)]
    samples: usize,

    #[arg(long, default_value_t = 100)]
    uncertainty_samples: usize,

    /// Final temperature for the annealed optimization (hill-climbing) phase.
    /// The morphology (voxel) sampler is annealed geometrically from 1.0 down
    /// to this value across the combined burn-in and point-estimate iterations,
    /// making moves increasingly greedy so the reported point estimate is a
    /// high-probability mode rather than a single random MCMC sample. Setting
    /// this to 1.0 disables annealing and recovers the previous sampling behavior.
    #[arg(long, default_value_t = 0.1)]
    min_temperature: f32,

    /// Final temperature for the transcript-repositioning (repo) sampler, annealed
    /// separately from the morphology sampler. Repo only runs in the post-burn-in
    /// point-estimate phase, so it is annealed from 1.0 down to this value across
    /// just those iterations (starting warm, unlike morphology which is already
    /// cold by the time repo activates). Repo is a powerful move that, driven too
    /// cold with deterministic parameters, over-commits transcript assignments and
    /// over-clusters dense (whole-transcriptome) panels; keeping its floor warmer
    /// than --min-temperature avoids that runaway. Set to 1.0 to disable repo
    /// annealing entirely.
    #[arg(long, default_value_t = 0.5)]
    repo_min_temperature: f32,

    /// EXPERIMENTAL: after the point-estimate iterations, run this many
    /// transcript-repositioning sweeps with all parameters and morphology frozen,
    /// at --repo-final-temperature, before reporting. Sharpens reported
    /// assignments without feeding them back into the expression model.
    #[arg(long, default_value_t = 0)]
    repo_final_sweeps: usize,

    /// Temperature for --repo-final-sweeps.
    #[arg(long, default_value_t = 0.5)]
    repo_final_temperature: f32,

    /// Mode for the frozen final assignment: "likelihood" (MH tempering λ only,
    /// as the annealed repo does), "posterior" (MH tempering prior and λ), or
    /// "cell" (exact per-transcript cell posterior; argmax at T <= 0.01, which
    /// needs only one sweep).
    #[arg(long, default_value = "likelihood")]
    repo_final_mode: String,

    /// Disable the optimization (coordinate-ascent / EM) parameter updates during
    /// the point-estimate phase and use the Gibbs sampler in every phase instead.
    /// Mainly for A/B comparison against the optimizer.
    #[arg(long, default_value_t = false)]
    no_param_optimization: bool,

    /// Number of CPU threads (by default, all cores are used)
    #[arg(short = 't', long, default_value=None)]
    nthreads: Option<usize>,

    // Exponential pior on cell jompactness. (smaller numbers induce more compact cells)
    #[arg(long, default_value_t = 0.04)]
    cell_compactness: f32,

    /// Number of sub-iterations sampling cell morphology per overall iteration
    #[arg(short, long, default_value_t = 4000)]
    morphology_steps_per_iter: usize,

    #[arg(long, default_value_t = 2e-1_f32)]
    nuclear_reassignment_prob: f32,

    #[arg(long, default_value_t = 5e-1_f32)]
    prior_seg_reassignment_prob: f32,

    /// A multiplier for the image-based prior. Setting this higher makes the prior
    /// stronger relative to the transcript likelihoods, which can be useful for very high plexity data.
    #[arg(long, default_value_t = 1.0)]
    prior_weight: f32,

    /// Scale transcript coordinates by this factor to arrive at microns
    #[arg(long, default_value=None)]
    coordinate_scale: Option<f32>,

    /// Size x/y size of voxels during initial burn-in phase.
    #[arg(long, default_value=None, help=format!("Size x/y size in microns of voxels during initial burn-in phase. [default: {DEFAULT_BURNIN_VOXEL_SIZE}, on most platforms]"))]
    burnin_voxel_size: Option<f32>,

    /// Size x/y size of voxels.
    #[arg(long, default_value=None, help=format!("Size x/y size in microns of voxels. [default: {DEFAULT_VOXEL_SIZE}, on most platforms]"))]
    voxel_size: Option<f32>,

    /// Size of quads in voxel checkerboard
    #[arg(long, default_value_t = 150.0)]
    quad_size: f32,

    /// Exclude transcripts that are more than this distance from any nucleus
    #[arg(long, default_value_t = 60_f32)]
    max_transcript_nucleus_distance: f32,

    /// Disable transcript diffusion model
    #[arg(long, default_value_t = false)]
    no_diffusion: bool,

    /// EXPERIMENTAL: score morphology proposals with the position-marginalized
    /// (collapsed) likelihood, linearized per voxel flip, instead of the
    /// transcripts currently sampled into the voxel. Post-burn-in only.
    #[arg(long, default_value_t = false)]
    collapsed_morphology: bool,

    /// EXPERIMENTAL: recompute the collapsed morphology field every N iterations
    /// (it changes slowly; morphology reads the last computed field in between).
    #[arg(long, default_value_t = 1)]
    collapsed_update_interval: usize,

    /// Probability of transcript diffusion
    #[arg(long, default_value_t = 0.2)]
    diffusion_probability: f32,

    /// Stddev parameter for repositioning of un-diffused transcripts
    #[arg(long, default_value=None, help="Stddev parameter for repositioning of un-diffused transcripts. [default: {DEFAULT_DIFFUSION_SIGMA_NEAR}]]")]
    diffusion_sigma_near: Option<f32>,

    /// Stddev parameter for repositioning of diffused transcripts
    #[arg(long, default_value=None, help="Stddev parameter for repositioning of diffused transcripts. [default: {DEFAULT_DIFFUSION_SIGMA_FAR}]]")]
    diffusion_sigma_far: Option<f32>,

    /// Stddev parameter for repositioning transcripts on the z-axis.
    #[arg(long, default_value_t = 0.1)]
    diffusion_sigma_z: f32,

    /// Deprecated and ignored. Transcript repositioning now proposes directly
    /// from the diffusion prior, so a separate proposal stddev has no effect.
    #[arg(long)]
    diffusion_proposal_sigma: Option<f32>,

    /// Deprecated and ignored. See --diffusion-proposal-sigma.
    #[arg(long)]
    diffusion_proposal_sigma_z: Option<f32>,

    /// Allow dispersion parameter to vary during burn-in
    #[arg(long, default_value_t = false)]
    variable_burnin_dispersion: bool,

    /// Fixed dispersion parameter value during burn-in
    #[arg(long, default_value_t = 1.0)]
    burnin_dispersion: f32,

    /// Fixed dispersion parameter throughout sampling
    #[arg(long, default_value = None)]
    dispersion: Option<f32>,

    /// Metagene dispersion (rφ) the optimization phase pins to. Larger values
    /// regularize toward a concentrated, better-separating factorization
    /// (freely maximizing likelihood drives rφ small and overfits). Ignored if
    /// --dispersion is set or --optimizer-free-dispersion is used.
    #[arg(long, default_value_t = 1.0)]
    optimizer_dispersion: f32,

    /// Per-cell strength of the size-calibrated rφ prior. The prior's total weight
    /// scales with each component's cell count, so this controls the
    /// (dataset-size-invariant) prior/data balance: larger shrinks rφ harder toward
    /// --optimizer-dispersion, 0 recovers the unregularized MAP.
    #[arg(long, default_value_t = 20.0)]
    optimizer_dispersion_prior_weight: f32,

    /// Estimate rφ during the optimization phase with NO regularizing prior (pure
    /// EM/expected-CRT MAP), overriding --optimizer-dispersion-prior-weight.
    /// Experimental: tends to overfit (higher likelihood, worse segmentation).
    #[arg(long, default_value_t = false)]
    optimizer_free_dispersion: bool,

    /// Probability of proposing ab nihlo bubble formation
    #[arg(long, default_value_t = 0.05)]
    ab_nihlo_bubble_prob: f32,

    /// Run time consuming checks to make sure data structures are in a consistent state
    #[arg(long, default_value_t = false)]
    check_consistency: bool,

    /// Compute the model log-likelihood and show it in the progress bar. This is
    /// purely informational and not free to compute, so it's off by default. An
    /// optional cadence recomputes it only every N iterations, e.g.
    /// `--show-log-likelihood=10`; without one it's recomputed every iteration.
    #[arg(
        long,
        value_name = "N",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "1",
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    show_log_likelihood: Option<u64>,

    /// Prepend a path name to every  output file name
    #[arg(long, default_value = None)]
    output_path: Option<String>,

    /// Write a SpatialData object to zarr format
    #[arg(long, default_value = "proseg-output.zarr")]
    output_spatialdata: Option<String>,

    /// Exclude transcript data from spatialdata output
    #[arg(long, default_value_t = false)]
    exclude_spatialdata_transcripts: bool,

    /// Overwrite existing spatialdata file (other output is always overwritten)
    #[arg(long, default_value_t = false)]
    overwrite: bool,

    /// Output a point estimate of transcript counts per cell
    #[arg(long, default_value = None)]
    output_counts: Option<String>,

    #[arg(long, value_enum, default_value_t = OutputFormat::Infer)]
    output_counts_fmt: OutputFormat,

    /// Output a matrix of expected transcript counts per cell
    #[arg(long, default_value = None)]
    output_expected_counts: Option<String>,

    /// Output a matrix of estimated Poisson expression rates per cell
    #[arg(long, default_value = None)]
    output_rates: Option<String>,

    #[arg(long, value_enum, default_value_t = OutputFormat::Infer)]
    output_rates_fmt: OutputFormat,

    /// Output cell metadata
    #[arg(long, default_value = None)]
    output_cell_metadata: Option<String>,

    #[arg(long, value_enum, default_value_t = OutputFormat::Infer)]
    output_cell_metadata_fmt: OutputFormat,

    /// Output transcript metadata
    #[arg(long, default_value = None)]
    output_transcript_metadata: Option<String>,

    #[arg(long, value_enum, default_value_t = OutputFormat::Infer)]
    output_transcript_metadata_fmt: OutputFormat,

    /// Output gene metadata
    #[arg(long, default_value = None)]
    output_gene_metadata: Option<String>,

    #[arg(long, value_enum, default_value_t = OutputFormat::Infer)]
    output_gene_metadata_fmt: OutputFormat,

    /// Output cell metagene rates
    #[arg(long, default_value=None)]
    output_metagene_rates: Option<String>,

    #[arg(long, value_enum, default_value_t = OutputFormat::Infer)]
    output_metagene_rates_fmt: OutputFormat,

    /// Output metagene loadings
    #[arg(long, default_value=None)]
    output_metagene_loadings: Option<String>,

    #[arg(long, value_enum, default_value_t = OutputFormat::Infer)]
    output_metagene_loadings_fmt: OutputFormat,

    /// Output consensus non-overlapping 2D polygons, formed by taking the
    /// dominant cell at each x/y location.
    #[arg(long, default_value = None)]
    output_cell_polygons: Option<String>,

    /// Output cell polygons flattened (unioned) to 2D
    #[arg(long, default_value = None)]
    output_union_cell_polygons: Option<String>,

    /// Output separate cell polygons for each layer of voxels along the z-axis
    #[arg(long, default_value = None)]
    output_cell_polygon_layers: Option<String>,

    /// Output a table of voxel-level counts (mainly for debugging)
    #[arg(long, default_value = None)]
    output_voxel_counts: Option<String>,

    /// Output cell polygons repeatedly during sampling
    #[arg(long, default_value = None)]
    monitor_cell_polygons: Option<String>,

    /// How frequently to output cell polygons during monitoring
    #[arg(long, default_value_t = 10)]
    monitor_cell_polygons_freq: usize,

    /// Enable output of the state transition matrix (obsp/state_transitions,
    /// plus the obs columns from_bg_trans_count and to_bg_trans_count)
    #[arg(long, default_value_t = false)]
    record_state_transitions: bool,

    /// Output per-transcript assignment posteriors to the spatialdata zarr object
    #[arg(long, default_value_t = false)]
    output_transcript_posteriors: bool,

    /// Output mixture component dispersion parameters (rφ, sφ, π) to the
    /// spatialdata object under uns/dispersion_params
    #[arg(long, default_value_t = false)]
    output_dispersion_params: bool,

    /// Use connectivity checks to prevent cells from having any disconnected voxels
    #[arg(long, default_value_t = false)]
    enforce_connectivity: bool,

    /// Number of unfactored genes: the top-N genes by expression each get a
    /// dedicated latent dimension (identity loading), modeled directly instead of
    /// through the shared metagenes. Originally introduced for large targeted panels
    /// (top genes hold most signal); benchmarking on whole-transcriptome and panel
    /// data found it inert-to-harmful, so it defaults to 0 (pure factorization).
    #[arg(long, default_value_t = 0)]
    nunfactored: usize,

    /// Disable factorization model and use genes directly
    #[arg(long, default_value_t = false)]
    no_factorization: bool,

    /// Include negative controls which are excluded by default.
    #[arg(long, default_value_t = false)]
    include_neg_ctrls: bool,

    /// Disable cell scale factors
    #[arg(long, default_value_t = false)]
    use_scaled_cells: bool,

    // Hyperparameters
    #[arg(long, default_value_t = 6.0)]
    hyperparam_e_phi: f32,

    #[arg(long, default_value_t = 0.25)]
    hyperparam_f_phi: f32,

    // Lower bound on the per-component metagene dispersion rφ. Raising this
    // toward ~1.0 keeps rφ in the unimodal-archetype regime (shape > 1) rather
    // than letting sparse metagenes collapse into the overdispersed regime.
    #[arg(long, default_value_t = 2e-4)]
    min_phi_dispersion: f32,

    // Model metagene activity as zero-inflated: each (cell, metagene) is gated
    // on/off so structural zeros are explained by the gate rather than by
    // collapsing the dispersion rφ. Off by default.
    #[arg(long, default_value_t = false)]
    zero_inflation: bool,

    // Beta(a, b) prior on the per-component metagene activation probability ξ.
    // Default weakly favors "on" so a metagene must earn being switched off.
    #[arg(long, default_value_t = 2.0)]
    hyperparam_a_xi: f32,

    #[arg(long, default_value_t = 1.0)]
    hyperparam_b_xi: f32,

    #[arg(long, default_value_t = 1.0)]
    hyperparam_neg_mu_phi: f32,

    #[arg(long, default_value_t = 0.1)]
    hyperparam_tau_phi: f32,

    #[arg(long, default_value_t = 0.5)]
    density_bandwidth: f32,

    #[arg(long, default_value_t = 5)]
    density_bins: usize,
}

fn set_xenium_presets(args: &mut Args) {
    args.gene_column.get_or_insert(String::from("feature_name"));
    args.transcript_id_column
        .get_or_insert(String::from("transcript_id"));
    args.x_column.get_or_insert(String::from("x_location"));
    args.y_column.get_or_insert(String::from("y_location"));
    args.z_column.get_or_insert(String::from("z_location"));
    args.compartment_column
        .get_or_insert(String::from("overlaps_nucleus"));
    args.compartment_nuclear.get_or_insert(String::from("1"));
    args.cell_id_column.get_or_insert(String::from("cell_id"));
    args.cell_id_unassigned
        .get_or_insert(String::from("UNASSIGNED"));
    args.qv_column.get_or_insert(String::from("qv"));
    args.min_qv.get_or_insert(20.0);
    if !args.include_neg_ctrls {
        args.excluded_genes.get_or_insert(String::from(
            "^(Deprecated|NegControl|Unassigned|Intergenic)",
        ));
    }

    // This seems pretty consistent, but seems possible it could change
    if args.cellpose_scale.is_none()
        && args.cellpose_x_transform.is_none()
        && args.cellpose_y_transform.is_none()
    {
        args.cellpose_scale = Some(0.2125);
    }

    // newer xenium data does have a fov column
    args.fov_column.get_or_insert(String::from("fov_name"));
    args.parquet_fmt = ParquetFmt::Xenium;
}

fn set_cosmx_presets(args: &mut Args) {
    args.gene_column.get_or_insert(String::from("target"));
    args.x_column.get_or_insert(String::from("x_global_px"));
    args.y_column.get_or_insert(String::from("y_global_px"));
    args.z_column.get_or_insert(String::from("z"));
    args.compartment_column
        .get_or_insert(String::from("CellComp"));
    args.compartment_nuclear
        .get_or_insert(String::from("Nuclear"));
    args.fov_column.get_or_insert(String::from("fov"));
    args.cell_id_column.get_or_insert(String::from("cell"));
    args.cell_id_unassigned.get_or_insert(String::from(""));
    args.cell_assignment_column
        .get_or_insert(String::from("cell_ID"));
    args.cell_assignment_unassigned
        .get_or_insert(String::from("0"));
    if !args.include_neg_ctrls {
        args.excluded_genes
            .get_or_insert(String::from("^(FalseCode|SystemControl|NegPrb|Negative)"));
    }
    args.non_unique_cell_ids = true;

    // CosMx reports values in pixels and pixel size appears to always be 0.12028 microns.
    args.coordinate_scale.get_or_insert(0.12028);
}

fn set_cosmx_micron_presets(args: &mut Args) {
    args.gene_column.get_or_insert(String::from("target"));
    args.x_column.get_or_insert(String::from("x"));
    args.y_column.get_or_insert(String::from("y"));
    args.z_column.get_or_insert(String::from("z"));
    args.compartment_column
        .get_or_insert(String::from("CellComp"));
    args.compartment_nuclear
        .get_or_insert(String::from("Nuclear"));
    args.fov_column.get_or_insert(String::from("fov"));
    args.cell_id_column.get_or_insert(String::from("cell_ID"));
    args.cell_id_unassigned.get_or_insert(String::from("0"));
    if !args.include_neg_ctrls {
        args.excluded_genes
            .get_or_insert(String::from("^(FalseCode|SystemControl|NegPrb|Negative)"));
    }
    args.non_unique_cell_ids = true;
}

fn set_merfish_presets(args: &mut Args) {
    args.gene_column.get_or_insert(String::from("gene"));
    args.x_column.get_or_insert(String::from("global_x"));
    args.y_column.get_or_insert(String::from("global_y"));
    args.z_column.get_or_insert(String::from("global_z"));
    args.fov_column.get_or_insert(String::from("fov"));
    args.cell_id_column.get_or_insert(String::from("cell_id"));
    args.cell_id_unassigned.get_or_insert(String::from("-1"));
    args.qv_column
        .get_or_insert(String::from("transcript_score"));
    args.parquet_fmt = ParquetFmt::Merfish2;
}

fn set_visiumhd_presets(args: &mut Args) {
    args.gene_column.get_or_insert(String::from("gene_id"));
    args.x_column.get_or_insert(String::from("x"));
    args.y_column.get_or_insert(String::from("y"));
    args.z_column.get_or_insert(String::from("z")); // ignored
    args.cell_id_column.get_or_insert(String::from("cell"));
    args.cell_id_unassigned.get_or_insert(String::from("0"));
    args.burnin_voxel_size = Some(2.0);
    args.voxel_size = Some(2.0);
    args.voxel_layers = 1;
    args.ignore_z_coord = true;
    args.diffusion_sigma_near.get_or_insert(2.0);
    args.diffusion_sigma_far.get_or_insert(8.0);
}

fn main() {
    #[cfg(feature = "dhat-heap")]
    let _profiler = dhat::Profiler::new_heap();

    env_logger::init();
    let start_time = Instant::now();

    let mut args = Args::parse();

    if args.diffusion_proposal_sigma.is_some() {
        warn!(
            "--diffusion-proposal-sigma is deprecated and ignored: transcript repositioning now proposes directly from the diffusion prior."
        );
    }
    if args.diffusion_proposal_sigma_z.is_some() {
        warn!(
            "--diffusion-proposal-sigma-z is deprecated and ignored: transcript repositioning now proposes directly from the diffusion prior."
        );
    }

    if args.voxel_layers > 256 {
        panic!(
            "Number of voxel layers ({}) exceeds maximum of 256. Please use --voxel-layers with a value <= 256.",
            args.voxel_layers
        );
    }

    if let Some(nthreads) = args.nthreads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(nthreads)
            .build_global()
            .unwrap();
    }
    let nthreads = current_num_threads();
    println!("Using {nthreads} threads");

    if let Some(ref output_path) = args.output_path {
        let path = Path::new(&output_path);
        if !path.exists() {
            panic!("Output path {} does not exist", path.display())
        }
    }

    if let Some(ref output_spatialdata) = args.output_spatialdata {
        let path = if let Some(ref output_path) = args.output_path {
            Path::new(output_path).join(output_spatialdata)
        } else {
            Path::new(output_spatialdata).to_path_buf()
        };

        if path.exists() {
            if args.overwrite {
                std::fs::remove_dir_all(&path).unwrap_or_else(|e| {
                    panic!(
                        "Failed to remove existing directory {}: {}",
                        path.display(),
                        e
                    );
                });
            } else {
                panic!(
                    "Output directory {} already exists. Use --overwrite to replace it.",
                    path.display()
                );
            }
        }
    }

    if (args.xenium as u8)
        + (args.cosmx as u8)
        + (args.cosmx_micron as u8)
        + (args.merfish as u8)
        + (args.merscope as u8)
        + (args.visiumhd as u8)
        > 1
    {
        panic!(
            "At most one of --xenium, --cosmx, --cosmx-micron, --merfish, --merscope, --visiumhd can be set"
        );
    }

    if args.xenium {
        set_xenium_presets(&mut args);
    }

    if args.cosmx {
        set_cosmx_presets(&mut args);
    }

    if args.cosmx_micron {
        set_cosmx_micron_presets(&mut args);
    }

    if args.merfish || args.merscope {
        set_merfish_presets(&mut args);
    }

    if args.visiumhd {
        set_visiumhd_presets(&mut args);
    }

    if args.visiumhd
        && args.cellpose_masks.is_none()
        && args.spaceranger_barcode_mappings.is_none()
        && !args.zarr
    {
        panic!(
            "Visium HD input must be initialized with either --cellpose-masks, --spacerange-barcode-mappings, or --spatialdata"
        );
    }

    if args.cellpose_masks.is_some() && args.spaceranger_barcode_mappings.is_some() {
        panic!("Only one of --cellpose-masks or --spaceranger-barcode-mappings can be used.");
    }

    if args.use_cell_initialization {
        args.compartment_column = None;
        args.compartment_nuclear = None;
    }

    if let Some(_output_voxel_counts) = args.output_voxel_counts {
        unimplemented!("'--output-voxel-counts' is no longer supported");
    }

    assert!(args.ncomponents > 0);

    fn expect_arg<T>(arg: Option<T>, argname: &str) -> T {
        arg.unwrap_or_else(|| panic!("Missing required argument: --{argname}"))
    }

    let burnin_voxel_size = args.burnin_voxel_size.unwrap_or(DEFAULT_BURNIN_VOXEL_SIZE);
    let voxel_size = args.voxel_size.unwrap_or(DEFAULT_VOXEL_SIZE);
    if voxel_size > burnin_voxel_size {
        panic!("Voxel size must be less than or equal to burnin voxel size");
    }

    // We arrive at voxel size by doubling resolution k times, so the ratio has to be a power of two.
    let voxel_burnin_scale = burnin_voxel_size / voxel_size;
    if voxel_burnin_scale < 1.0 || voxel_burnin_scale.fract().abs() > 1e-5 {
        panic!("Ratio between --burnin-voxel-size and --voxel-size must an integer");
    }
    let burnin_voxel_scale = voxel_burnin_scale as usize;

    let excluded_genes = args.excluded_genes.map(|pat| Regex::new(&pat).unwrap());

    let t0 = Instant::now();

    let spatialdata_zarr = args.zarr && !args.anndata;
    let anndata_zarr = args.anndata;

    let mut dataset = if spatialdata_zarr {
        read_spatialdata_zarr_transcripts(
            &args.transcript_csv,
            &args.spatialdata_table,
            &excluded_genes,
            &expect_arg(args.x_column, "x"),
            &expect_arg(args.y_column, "y"),
            &args.z_column,
            &args.gene_column,
            &args.cell_id_column,
            &args.cell_id_unassigned.unwrap_or("".to_string()),
            &args.transcript_id_column,
            &args.anndata_coordinate_key,
            args.coordinate_scale.unwrap_or(1.0),
        )
    } else if anndata_zarr {
        read_anndata_zarr_transcripts(
            &args.transcript_csv,
            &excluded_genes,
            &args.gene_column,
            &args.cell_id_column,
            &args.cell_id_unassigned.unwrap_or("0".to_string()),
            &args.transcript_id_column,
            &args.anndata_coordinate_key,
            args.coordinate_scale.unwrap_or(1.0),
        )
    } else if args.visiumhd {
        read_visium_data(&args.transcript_csv, excluded_genes)
    } else {
        read_transcripts_csv(
            &args.transcript_csv,
            args.parquet_fmt,
            excluded_genes,
            &expect_arg(args.gene_column, "gene-column"),
            args.transcript_id_column,
            args.compartment_column,
            args.compartment_nuclear,
            args.fov_column,
            args.cell_assignment_column,
            args.cell_assignment_unassigned,
            &expect_arg(args.cell_id_column, "cell-id-column"),
            &expect_arg(args.cell_id_unassigned, "cell-id-unassigned"),
            args.qv_column,
            &expect_arg(args.x_column, "x-column"),
            &expect_arg(args.y_column, "y-column"),
            &expect_arg(args.z_column, "z-column"),
            args.min_qv.unwrap_or(0.0),
            args.ignore_z_coord,
            args.coordinate_scale.unwrap_or(1.0),
            args.non_unique_cell_ids,
        )
    };
    println!("Finished reading input");

    if dataset.ncells > 0 {
        dataset.filter_cellfree_transcripts(args.max_transcript_nucleus_distance);
    }
    info!("loaded transcripts: {:?}", t0.elapsed());

    if args.nunfactored >= dataset.ngenes() {
        args.no_factorization = true;
    }

    let (zmin, zmax) = dataset.normalize_z_coordinates();

    if zmin == zmax && args.voxel_layers != 1 {
        println!("Z-coordinate span is zero. Setting voxel layers to 1.");
        args.voxel_layers = 1;
    }

    // TODO: In various sharded data structures we assume cells index proximity
    // is correlated with spatial proximity. We may want to shuffle indexes so
    // this is true.

    if !args.no_factorization {
        dataset.select_unfactored_genes(args.nunfactored);
    }

    // We are going to try to initialize at full resolution.
    let t0 = Instant::now();
    let mut voxels = if args.zarr
        && let Some(zarr_shape) = &args.zarr_shape
    {
        if args.zarr_shape_geometry_column.is_none() || args.zarr_shape_cell_id_column.is_none() {
            panic!(
                "--zarr-shape-geometry-column and --zarr-shape-cell-id-column must be specified."
            );
        }
        let cell_polygons = read_spatialdata_zarr_cell_polygons(
            &args.transcript_csv,
            zarr_shape,
            &args.zarr_shape_geometry_column.unwrap(),
            &args.zarr_shape_cell_id_column.unwrap(),
            args.coordinate_scale.unwrap_or(1.0),
        );

        let cell_polygons = cell_polygons.unwrap_or_else(|| panic!("Could not read cell polygons"));

        VoxelCheckerboard::from_cell_polygons(
            &mut dataset,
            &cell_polygons,
            burnin_voxel_size,
            args.quad_size,
            args.voxel_layers,
            1.0 - args.prior_seg_reassignment_prob,
            args.expand_initialized_cells,
            args.density_bandwidth,
            args.density_bins,
        )
    } else if let Some(cellpose_masks) = args.cellpose_masks {
        if args.cellpose_scale.is_some()
            && (args.cellpose_x_transform.is_some() || args.cellpose_y_transform.is_some())
        {
            panic!(
                "Cellpose mask transform must be supplied with either --cellpose-scale or both of --cellpose-x-transform, --cellpose-y-transform"
            );
        }

        let pixel_transform = if let Some(cellpose_scale) = args.cellpose_scale {
            PixelTransform::scale(cellpose_scale)
        } else {
            if args.cellpose_x_transform.is_none() || args.cellpose_x_transform.is_none() {
                panic!(
                    "Cellpose mask transform must be supplied with either --cellpose-scale or both of --cellpose-x-transform, --cellpose-y-transform"
                );
            }

            let cellpose_x_transform = args.cellpose_x_transform.unwrap();
            let cellpose_y_transform = args.cellpose_y_transform.unwrap();

            let tx = [
                cellpose_x_transform[0],
                cellpose_x_transform[1],
                cellpose_x_transform[2],
            ];
            let ty = [
                cellpose_y_transform[0],
                cellpose_y_transform[1],
                cellpose_y_transform[2],
            ];
            PixelTransform { tx, ty }
        };

        VoxelCheckerboard::from_seg_masks(
            &mut dataset,
            &cellpose_masks,
            &args.cellpose_cellprobs,
            args.cellpose_cellprob_discount,
            &args.cellpose_masks_fixed,
            burnin_voxel_size,
            args.quad_size,
            args.voxel_layers,
            &pixel_transform,
            1.0 - args.prior_seg_reassignment_prob,
            args.expand_initialized_cells,
            args.density_bandwidth,
            args.density_bins,
        )
    } else if let Some(spaceranger_barcode_mappings) = args.spaceranger_barcode_mappings {
        VoxelCheckerboard::from_visium_barcode_mappings(
            &mut dataset,
            &spaceranger_barcode_mappings,
            burnin_voxel_size,
            args.quad_size,
            args.voxel_layers,
            1.0 - args.nuclear_reassignment_prob,
            args.expand_initialized_cells,
            args.density_bandwidth,
            args.density_bins,
        )
    } else {
        VoxelCheckerboard::from_prior_transcript_assignments(
            &dataset,
            burnin_voxel_size,
            args.quad_size,
            args.voxel_layers,
            1.0 - args.nuclear_reassignment_prob,
            1.0 - args.prior_seg_reassignment_prob,
            args.expand_initialized_cells,
            args.density_bandwidth,
            args.density_bins,
        )
    };
    info!("initialized voxels: {:?}", t0.elapsed());

    let mean_transcripts_per_cell = dataset.transcripts.len() as f32 / voxels.ncells.max(1) as f32;
    let auto_prior_weight = args.prior_weight * (mean_transcripts_per_cell / 100.0).max(1.0);
    println!("Read dataset:");
    println!("{:>9} transcripts", dataset.transcripts.len());
    println!("{:>9} cells", voxels.ncells);
    println!("{:>9} genes", dataset.ngenes());
    println!("{:>9} fovs", dataset.fov_names.len());
    if auto_prior_weight > 1.0 {
        println!("{:>9.2} prior weight", auto_prior_weight);
    }

    // Warn if any nucleus has extremely high population, which is likely
    // an error interpreting the file. (e.g. Misinterpreting the unassigned indicator as a cell)
    dataset.prior_nuclei_populations().iter().for_each(|&p| {
        if p > 50000 {
            warn!("Nucleus with large initial population: {p}");
        }
    });

    let μ_vol0: f32 = 10.0 * 10.0 * 0.5;
    let priors = ModelPriors {
        dispersion: args.dispersion,
        burnin_dispersion: if args.variable_burnin_dispersion {
            None
        } else {
            Some(args.burnin_dispersion)
        },

        optimizer_dispersion: args.optimizer_dispersion,
        optimizer_free_dispersion: args.optimizer_free_dispersion,
        optimizer_dispersion_prior_weight: args.optimizer_dispersion_prior_weight,

        use_cell_scales: args.use_scaled_cells,
        unmodeled_fixed_cells: args.unmodeled_fixed_cells,
        prior_weight: auto_prior_weight,

        // min_cell_volume: 1e-6 * μ_vol0,
        μ_μ_volume: (μ_vol0).ln(),
        σ_μ_volume: 3.0_f32,
        α_σ_volume: 4.0,
        β_σ_volume: 1.0,

        use_factorization: !args.no_factorization,
        enforce_connectivity: args.enforce_connectivity,

        // TODO: mean/var ratio is always 1/fφ, but that doesn't seem like the whole
        // story. Seems like it needs to change as a function of the dimensionality
        // of the latent space.

        // I also don't know if this "severe prior" approach is going to work in
        // the long run because we may have far more cells. Needs more testing.
        // eφ: 1000.0,
        // fφ: 1.0,

        // μφ: -20.0,
        // τφ: 0.1,
        αθ: 1e-1,

        eφ: args.hyperparam_e_phi,
        fφ: args.hyperparam_f_phi,
        min_rφ: args.min_phi_dispersion,
        a_ξ: args.hyperparam_a_xi,
        b_ξ: args.hyperparam_b_xi,
        use_zero_inflation: args.zero_inflation,

        μφ: -args.hyperparam_neg_mu_phi,
        τφ: args.hyperparam_tau_phi,

        α_bg: 1.0,
        β_bg: 1.0,

        σ_iiq: args.cell_compactness,

        // perimeter_eta: 5.3,
        // perimeter_bound: args.perimeter_bound,

        // nuclear_reassignment_log_prob: args.nuclear_reassignment_prob.ln(),
        // nuclear_reassignment_1mlog_prob: (1.0 - args.nuclear_reassignment_prob).ln(),

        // prior_seg_reassignment_log_prob: args.prior_seg_reassignment_prob.ln(),
        // prior_seg_reassignment_1mlog_prob: (1.0 - args.prior_seg_reassignment_prob).ln(),
        record_state_transitions: args.record_state_transitions,

        use_diffusion_model: !args.no_diffusion,
        p_diffusion: args.diffusion_probability,
        σ_xy_diffusion_near: args
            .diffusion_sigma_near
            .unwrap_or(DEFAULT_DIFFUSION_SIGMA_NEAR),
        σ_xy_diffusion_far: args
            .diffusion_sigma_far
            .unwrap_or(DEFAULT_DIFFUSION_SIGMA_FAR),
        σ_z_diffusion: args.diffusion_sigma_z,
        τv: 10.0,
    };

    // let full_volume = dataset.estimate_full_volume();
    // let layer_volume = full_volume / args.voxel_layers as f32;
    // dbg!(full_volume, layer_volume);

    let mut params = ModelParams::new(
        &voxels,
        &priors,
        dataset.transcripts.len(),
        args.nhidden,
        args.nunfactored,
        args.ncomponents,
        args.density_bins,
    );

    let param_sampler = ParamSampler::new();
    let param_optimizer = ParamOptimizer::new();
    // When true (default), the point-estimate phase uses coordinate-ascent /
    // EM parameter updates instead of Gibbs sampling.
    let optimize_params = !args.no_param_optimization;
    let mut voxel_sampler =
        VoxelSampler::new(0, args.voxel_layers as i32 - 1, args.ab_nihlo_bubble_prob);

    let mut transcript_repo = TranscriptRepo::new(&priors, voxels.voxelsize, voxels.voxelsize_z);

    const INIT_ITERATIONS: usize = 20;

    let total_iterations =
        INIT_ITERATIONS + args.samples + args.burnin_samples + args.uncertainty_samples;
    let prog = ProgressBar::new(total_iterations as u64);
    let mut ll_display = LogLikelihoodDisplay::new(args.show_log_likelihood);
    prog.set_style(
        ProgressStyle::with_template("{eta_precise} {bar:60} | {msg}")
            .unwrap()
            .progress_chars("##-"),
    );

    for _ in 0..INIT_ITERATIONS {
        if optimize_params {
            param_optimizer.optimize(&priors, &mut params, &voxels, true, false, false);
        } else {
            param_sampler.sample(
                &priors,
                &mut params,
                &voxels,
                true,
                1.0,
                false,
                false,
                false,
            );
        }
        prog.inc(1);
    }

    // The optimization (hill-climbing) phase spans burn-in and the point-estimate
    // ("samples") iterations as a single geometric annealing schedule: temperature
    // starts at 1.0 and cools to `args.min_temperature` by the final sample, so the
    // morphology and repo samplers become progressively greedier and converge to a
    // high-probability mode. The uncertainty phase later runs at a fixed 1.0.
    let optimization_steps = args.burnin_samples + args.samples;
    let mut optimization_step = 0;

    for _it in 0..args.burnin_samples {
        let temperature =
            anneal_temperature(optimization_step, optimization_steps, args.min_temperature);
        run_sampler(
            &param_sampler,
            &param_optimizer,
            &mut voxel_sampler,
            &transcript_repo,
            &mut voxels,
            &priors,
            &mut params,
            dataset.transcripts.len(),
            args.morphology_steps_per_iter,
            true,
            temperature,
            1.0, // repo inactive during burn-in
            optimize_params,
            false,
            args.check_consistency,
            &prog,
            &mut ll_display,
            None,
        );
        optimization_step += 1;
    }

    let mut voxels = if burnin_voxel_scale != 1 {
        voxels.increase_resolution(
            burnin_voxel_scale,
            &mut params,
            &dataset,
            args.density_bandwidth,
            args.density_bins,
        )
    } else {
        voxels
    };

    transcript_repo.set_voxel_size(&priors, voxels.voxelsize, voxels.voxelsize_z);

    let mut collapsed = if args.collapsed_morphology {
        Some(CollapsedField::new(
            &voxels,
            &priors,
            &params,
            args.collapsed_update_interval,
        ))
    } else {
        None
    };

    // Do enough samples to arrive at a relatively high probability point estimate to report
    for it in 0..args.samples {
        let temperature =
            anneal_temperature(optimization_step, optimization_steps, args.min_temperature);
        // Repo runs only in this phase, so it gets its own schedule spanning just
        // these iterations: warm start (1.0) cooling to --repo-min-temperature,
        // rather than inheriting the already-cold shared schedule.
        let repo_temperature = anneal_temperature(it, args.samples, args.repo_min_temperature);
        run_sampler(
            &param_sampler,
            &param_optimizer,
            &mut voxel_sampler,
            &transcript_repo,
            &mut voxels,
            &priors,
            &mut params,
            dataset.transcripts.len(),
            args.morphology_steps_per_iter,
            false,
            temperature,
            repo_temperature,
            optimize_params,
            false,
            args.check_consistency,
            &prog,
            &mut ll_display,
            collapsed.as_mut(),
        );
        optimization_step += 1;
    }

    // TODO: we may want to reimplement hillclimbing to get a better point
    // estimate to report.

    // EXPERIMENTAL: frozen-parameter sharpening of reported assignments.
    if args.repo_final_sweeps > 0 && priors.use_diffusion_model {
        let t0 = Instant::now();
        for _ in 0..args.repo_final_sweeps {
            match args.repo_final_mode.as_str() {
                "likelihood" => transcript_repo.sample_ext(
                    &mut voxels,
                    &priors,
                    &mut params,
                    args.repo_final_temperature,
                    false,
                ),
                "posterior" => transcript_repo.sample_ext(
                    &mut voxels,
                    &priors,
                    &mut params,
                    args.repo_final_temperature,
                    true,
                ),
                "cell" => transcript_repo.assign_cell_mode(
                    &mut voxels,
                    &priors,
                    &mut params,
                    args.repo_final_temperature,
                ),
                m => panic!("unknown --repo-final-mode {m}"),
            }
        }
        param_optimizer.recompute_foreground(&priors, &mut params, &voxels);
        if std::env::var_os("PROSEG_DEPOP").is_some() {
            println!("DEPOPFINAL\t{}", params.depop_trace());
        }
        info!(
            "final frozen repo: {} sweeps at T={}: {:?}",
            args.repo_final_sweeps,
            args.repo_final_temperature,
            t0.elapsed()
        );
    }

    // Write point estimates

    let t0 = Instant::now();
    write_sparse_mtx(
        &args.output_path,
        &args.output_counts,
        &params.foreground_counts,
    );
    trace!("write_sparse_mtx (max post counts): {:?}", t0.elapsed());

    // Rebuild the voxel index from final transcript positions so output paths
    // that query it (e.g. consensus polygons) see the current state.
    voxels.rebuild_voxel_index();

    let cell_centroids = voxels.cell_centroids(&params);
    let transcript_metadata = voxels.transcript_metadata(&params, &dataset.transcripts);

    let original_cell_ids: Vec<_> = voxels
        .used_cells_map
        .iter()
        .map(|old_cell_id| dataset.original_cell_ids[*old_cell_id as usize].clone())
        .collect();

    let t0 = Instant::now();
    write_cell_metadata(
        &args.output_path,
        &args.output_cell_metadata,
        args.output_cell_metadata_fmt,
        &params,
        &cell_centroids,
        &original_cell_ids,
        // &dataset.fov_names,
    );
    trace!("write_cell_metadata: {:?}", t0.elapsed());

    let t0 = Instant::now();
    write_gene_metadata(
        &args.output_path,
        &args.output_gene_metadata,
        args.output_gene_metadata_fmt,
        &params,
        &dataset.gene_names,
        &dataset.transcripts,
    );
    trace!("write_gene_metadata: {:?}", t0.elapsed());

    let t0 = Instant::now();
    write_metagene_rates(
        &args.output_path,
        &args.output_metagene_rates,
        args.output_metagene_rates_fmt,
        &params.φ,
    );
    trace!("write_metagene_rates: {:?}", t0.elapsed());

    let t0 = Instant::now();
    write_transcript_metadata(
        &args.output_path,
        &args.output_transcript_metadata,
        args.output_transcript_metadata_fmt,
        &voxels,
        &dataset.transcripts,
        &dataset.transcript_ids,
        &transcript_metadata,
        &dataset.gene_names,
    );
    info!("write_transcript_metadata: {:?}", t0.elapsed());

    let t0 = Instant::now();
    write_metagene_loadings(
        &args.output_path,
        &args.output_metagene_loadings,
        args.output_metagene_loadings_fmt,
        &dataset.gene_names,
        &params.θ,
    );
    trace!("write_metagene_loadings: {:?}", t0.elapsed());

    let t0 = Instant::now();
    let (cell_polygons, cell_flattened_polygons) = voxels.cell_polygons();
    info!("generating polygon layers: {:?}", t0.elapsed());

    if args.output_cell_polygon_layers.is_some() || args.output_union_cell_polygons.is_some() {
        let t0 = Instant::now();
        write_cell_multipolygons(
            &args.output_path,
            &args.output_union_cell_polygons,
            &cell_flattened_polygons,
        );
        info!("write union polygons: {:?}", t0.elapsed());

        let t0 = Instant::now();
        write_cell_layered_multipolygons(
            &args.output_path,
            &args.output_cell_polygon_layers,
            &cell_polygons,
        );
        info!("write polygon layers: {:?}", t0.elapsed());
    }

    let consensus_cell_polygons = voxels.consensus_cell_polygons();
    if args.output_cell_polygons.is_some() {
        let t0 = Instant::now();
        info!("generate consensus polygons: {:?}", t0.elapsed());

        let t0 = Instant::now();
        write_cell_multipolygons(
            &args.output_path,
            &args.output_cell_polygons,
            &consensus_cell_polygons,
        );
        info!("write consensus polygons: {:?}", t0.elapsed());
    }

    let mut run_metadata: HashMap<String, String> = HashMap::new();
    run_metadata.insert(
        String::from("version"),
        String::from(env!("PROSEG_VERSION")),
    );
    run_metadata.insert(
        String::from("args"),
        env::args().collect::<Vec<String>>().join(" "),
    );
    run_metadata.insert(
        String::from("duration"),
        format!("{:?}", start_time.elapsed()),
    );

    if let Some(ref output_spatialdata) = args.output_spatialdata {
        let t0 = Instant::now();
        write_spatialdata_zarr(
            &args.output_path,
            output_spatialdata,
            &params.foreground_counts,
            &params,
            &voxels,
            &cell_centroids,
            &original_cell_ids,
            &dataset.gene_names,
            &dataset.transcripts,
            &dataset.transcript_ids,
            &transcript_metadata,
            &consensus_cell_polygons,
            &run_metadata,
            args.exclude_spatialdata_transcripts,
        );
        info!("write SpatialData: {:?}", t0.elapsed());
    }

    params.set_point_estimate();

    if args.output_transcript_posteriors {
        params.enable_transcript_assignment_tracking(dataset.transcripts.len());
    }

    // Do additional sampling to estimate transcript assignment uncertainties.
    // Phase B always uses the Gibbs sampler (optimize = false), seeded at the mode.
    for _it in 0..args.uncertainty_samples {
        run_sampler(
            &param_sampler,
            &param_optimizer,
            &mut voxel_sampler,
            &transcript_repo,
            &mut voxels,
            &priors,
            &mut params,
            dataset.transcripts.len(),
            args.morphology_steps_per_iter,
            false,
            1.0,
            1.0,
            false,
            true,
            args.check_consistency,
            &prog,
            &mut ll_display,
            collapsed.as_mut(),
        );
    }

    // Write uncertainty matrix.
    if let Some(ref output_spatialdata) = args.output_spatialdata {
        if args.record_state_transitions {
            let t0 = Instant::now();
            write_state_transitions_zarr(&args.output_path, output_spatialdata, &params);
            info!("write state transitions: {:?}", t0.elapsed());
        }

        if args.output_dispersion_params {
            let t0 = Instant::now();
            write_dispersion_params_zarr(&args.output_path, output_spatialdata, &params);
            info!("write dispersion params: {:?}", t0.elapsed());
        }

        if args.output_transcript_posteriors {
            let t0 = Instant::now();
            write_transcript_posteriors_zarr(
                &args.output_path,
                output_spatialdata,
                &params,
                &dataset.transcripts,
                args.uncertainty_samples,
            );
            info!("write transcript posteriors: {:?}", t0.elapsed());
        }
    }

    prog.finish();

    let t0 = Instant::now();
    write_sparse_mtx(
        &args.output_path,
        &args.output_expected_counts,
        &params.foreground_counts_mean.estimates,
    );
    trace!("write_sparse_mtx (expected counts): {:?}", t0.elapsed());
}

// Geometric annealing schedule for the optimization phase: returns 1.0 at
// `step == 0` and `min_temperature` at `step == total_steps - 1`, interpolating
// geometrically in between (t = min_temperature^(step/(total-1))). A
// `min_temperature` of 1.0 yields a constant 1.0 (annealing disabled).
fn anneal_temperature(step: usize, total_steps: usize, min_temperature: f32) -> f32 {
    if total_steps <= 1 {
        return min_temperature;
    }
    let frac = step as f32 / (total_steps - 1) as f32;
    min_temperature.powf(frac)
}

// Tracks when to recompute the (informational) log-likelihood shown in the
// progress bar, and the most recently computed value to show in between.
struct LogLikelihoodDisplay {
    // Recompute every this many iterations, or never if None.
    every: Option<u64>,
    last: Option<f32>,
}

impl LogLikelihoodDisplay {
    fn new(every: Option<u64>) -> Self {
        LogLikelihoodDisplay { every, last: None }
    }

    // Whether to recompute at the given (1-based) iteration.
    fn due(&self, iteration: u64) -> bool {
        self.every
            .is_some_and(|every| iteration.is_multiple_of(every))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_sampler(
    param_sampler: &ParamSampler,
    param_optimizer: &ParamOptimizer,
    voxel_sampler: &mut VoxelSampler,
    transcript_repo: &TranscriptRepo,
    voxels: &mut VoxelCheckerboard,
    priors: &ModelPriors,
    params: &mut ModelParams,
    ntranscripts: usize,
    morphology_steps_per_iter: usize,
    burnin: bool,
    temperature: f32,
    repo_temperature: f32,
    optimize: bool,
    record_samples: bool,
    check_consistency: bool,
    prog: &ProgressBar,
    ll_display: &mut LogLikelihoodDisplay,
    mut collapsed: Option<&mut CollapsedField>,
) {
    // Rebuild the voxel→transcript index from current positions before morphology
    // reads it. Positions are static across the morphology sub-iterations (only
    // repositioning moves transcripts), so one rebuild per iteration suffices.
    voxels.rebuild_voxel_index();

    if let Some(collapsed) = collapsed.as_mut() {
        collapsed.maybe_update(voxels, params);
    }
    let collapsed = collapsed.as_deref();

    let t_morph = Instant::now();
    for _morph_step in 0..(morphology_steps_per_iter / VOXEL_SAMPLING_BATCH_SIZE).max(1) {
        voxel_sampler.sample(voxels, priors, params, temperature, collapsed);
    }
    let d_morph = t_morph.elapsed();

    let mut d_repo = Duration::from_secs(0);
    if !burnin && priors.use_diffusion_model {
        let t_repo = Instant::now();
        transcript_repo.sample(voxels, priors, params, repo_temperature);
        d_repo = t_repo.elapsed();
    }

    let t_param = Instant::now();
    if optimize {
        // Coordinate-ascent / EM parameter updates (Phase A point estimate).
        param_optimizer.optimize(priors, params, voxels, burnin, true, true);
    } else {
        // Gibbs parameter sampling (uncertainty phase, or --no-param-optimization).
        param_sampler.sample(
            priors,
            params,
            voxels,
            burnin,
            temperature,
            record_samples,
            true,
            true,
        );
    }
    let d_param = t_param.elapsed();

    info!("sampling times: morphology: {d_morph:?}, repo: {d_repo:?}, params: {d_param:?}");

    prog.inc(1);

    let nassigned = params.nassigned();
    let nforeground = params.nforeground();

    // Env-gated per-iteration log-likelihood trace (like PROSEG_VOLTRACE), emitted
    // to stdout as a parseable TSV row so convergence can be compared between the
    // optimizer and the sampler without the progress bar overwriting it.
    let ll_trace = std::env::var_os("PROSEG_LLTRACE").is_some();

    let ll = if ll_trace || ll_display.due(prog.position()) {
        let ll = params.log_likelihood(priors);
        ll_display.last = Some(ll);
        Some(ll)
    } else {
        None
    };

    let ll_message = match (ll_display.every, ll_display.last) {
        (Some(_), Some(ll)) => format!(" | log-likelihood: {ll}"),
        _ => String::new(),
    };
    prog.set_message(format!(
        "T: {temperature:.3}{ll_message} | assigned: {nassigned} / {ntranscripts} ({perc_assigned:.2}%) | non-background: ({perc_foreground:.2}%)",
        nassigned = nassigned,
        perc_assigned = 100.0 * (nassigned as f32) / (ntranscripts as f32),
        perc_foreground = 100.0 * (nforeground as f32) / (ntranscripts as f32),
    ));

    // DEBUG(depop): per-iteration cell population trace.
    if std::env::var_os("PROSEG_DEPOP").is_some() {
        prog.suspend(|| {
            println!(
                "DEPOP\t{phase}\t{temperature:.4}\t{repo_temperature:.4}\t{nassigned}\t{nforeground}\t{trace}",
                phase = if burnin { "burnin" } else { "post" },
                trace = params.depop_trace(),
            );
        });
    }

    if ll_trace {
        let ll = ll.unwrap();
        let (top_metagene, n_active_metagenes) = params.metagene_concentration();
        let (rphi_mean, rphi_median) = params.rφ_summary();
        println!(
            "LLTRACE\t{t}\t{phase}\t{optimize}\t{temperature:.4}\t{ll}\t{nassigned}\t{nforeground}\t{top_metagene:.4}\t{n_active_metagenes}\t{rphi_mean:.4}\t{rphi_median:.4}",
            t = params.iteration(),
            phase = if burnin { "burnin" } else { "post" },
        );
    }

    if check_consistency {
        voxels.check_mirrored_quad_edges();
        voxels.check_mismatch_edges();
        params.check_consistency(voxels);
    }
}
