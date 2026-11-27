module CorrelatedBPDecoderWithCER

#===============================================================================
                                    IMPORTS
===============================================================================#

# Core Julia packages
using LinearAlgebra     # Matrix operations, decompositions, linear algebra functions
using SparseArrays      # Sparse matrix representations for efficiency
using Base.Threads      # Multi-threading for parallel computations
using Random            # Random number generation for error sampling and initialization
using JSON              # Reading/writing JSON configuration and data files
using TOML              # TOML file parsing for configuration management
using DelimitedFiles    # File I/O for CSV-like data formats
using CSV               # CSV file reading and writing
using ProgressMeter     # Progress bars for training and other long operations
using ArgParse          # Command-line argument parsing for flexible execution
using Printf            # Formatted printing for error model parameters

# Set BLAS to use the same number of threads as Julia
BLAS.set_num_threads(Threads.nthreads())

# GPU acceleration.
#
# Two concerns are deliberately SEPARATED:
#
#   1. Which backend PACKAGE is loaded — decided by PLATFORM (Metal on Apple,
#      CUDA on Linux). The platform is identical at precompile time and at run
#      time, so a precompiled image is valid no matter what the environment was
#      when it was built. The backend package always loads (CUDA.jl / Metal.jl
#      load fine even with no usable device — `functional()` just returns false);
#      `CUDA_LOADED` / `METAL_LOADED` record which one is present.
#
#   2. Whether the GPU is actually USED — a RUNTIME switch, `use_gpu()`, read
#      from the `USE_GPU` env var on every call. `export USE_GPU=1` (or 0) takes
#      effect WITHOUT recompiling.
#
# This split fixes a silent CPU-fallback bug: the old design baked
# `const USE_GPU = get(ENV, ...)` at PRECOMPILE time, so a CPU-only train build
# (USE_GPU=0) sharing the depot could poison a GPU test job's precompile cache
# and force it onto the CPU. USE_GPU is now never compiled into the image.
#
#   export USE_GPU=1     # use the GPU (CUDA on Linux HPC, Metal on Apple Silicon)
#   export USE_GPU=0     # CPU only; falls back to forward_pass_with_weights
@static if Sys.isapple()
    import Metal
    const GPU_BACKEND  = "metal"
    const METAL_LOADED = true
    const CUDA_LOADED  = false
elseif Sys.islinux()
    import CUDA
    const GPU_BACKEND  = "cuda"
    const METAL_LOADED = false
    const CUDA_LOADED  = true
else
    const GPU_BACKEND  = "none"
    const METAL_LOADED = false
    const CUDA_LOADED  = false
end

# Runtime GPU on/off switch — read fresh from the environment on each call, never
# baked into the precompiled image.
use_gpu()::Bool = get(ENV, "USE_GPU", "0") == "1"

# The GPU is actually engaged only when the user asked for it (USE_GPU=1) AND a
# backend is compiled in for this platform.
gpu_active()::Bool = use_gpu() && (CUDA_LOADED || METAL_LOADED)

# Data manipulation and analysis
using DataFrames        # Tabular data structures for decoder statistics
using Statistics        # Statistical functions for analyzing decoder performance

# Visualization
# NOTE: Plots.jl / StatsPlots.jl are intentionally NOT dependencies of this
# module. They're heavyweight (~1 GB of precompile) and only used by the
# analysis-only helpers in src/plot.jl, which the cluster path never touches.
# When you want to plot on your Mac: `include(joinpath(pkgdir(
# CorrelatedBPDecoderWithCER), "src", "plot.jl"))` from a session that has
# Plots + StatsPlots available (install them in your @v1.12 global env).

# Machine learning framework
# NOTE: we intentionally do NOT depend on Flux or Zygote. Enzyme is the sole
# autodiff engine, and Optimisers.jl + Functors.jl together provide everything
# we need for parameter iteration/updates. Removing Flux+Zygote cuts precompile
# time significantly and shrinks the loaded-module RAM footprint per worker
# (which was OOM-killing MIG jobs at 15 GB).
using Functors          # @functor, for making struct fields trainable
using Optimisers        # OptimiserChain(ClipGrad, Adam/AdamW) etc.
using Enzyme            # Reverse-mode AD

# Base method extensions
import Base: eltype, length, sort!

#===============================================================================
                               MODULE INCLUDES
===============================================================================#

# Core data structures and graph representations
include("tanner_graph.jl")
export TannerGraph, print_tanner_graph

# Configuration constants
export use_gpu, gpu_active, GPU_BACKEND, METAL_LOADED, CUDA_LOADED

# Quantum error correction codes
include("hypergraph_product_code.jl")
export get_hypergraph_product_code_H

# Error models and sampling; the ballistic model as a seed vector V and a flip
# matrix A, kept in error_model.json, with its CER marginals in closed form
include("error_model.jl")
export ErrorModel, BallisticErrorModel, sample_error, sample_errors,
       print_error_model_info, separate_error_components,
       UNIFORM_PAULI_COMPONENT_PROBABILITY,
       BallisticNoise, generate_ballistic_noise, read_ballistic_error_model,
       BALLISTIC_ERROR_MODEL_FILENAME,
       single_qubit_error_probability, single_qubit_error_probabilities,
       pair_error_free_probability, two_qubit_joint_probabilities,
       get_cer_single_qubit_marginals, get_cer_two_qubit_marginals

# CER marginals estimated from a sample of binary error patterns
include("empirical_cer.jl")
export coupling_from_joint_probabilities, DEFAULT_COUPLING_EPSILON,
       empirical_single_qubit_error_rate, empirical_single_qubit_error_rates,
       empirical_two_qubit_joint_probabilities, empirical_two_qubit_coupling,
       empirical_two_qubit_couplings

# Data collection and postprocessing
include("postprocessing.jl")
export NeuralBPDecoderStatistics, collect_decoder_statistics, collect_standard_decoder_statistics,
       save_decoder_dataframe, record_decoder_statistics, write_failure_diagnostics

# Visualization and plotting are intentionally NOT part of this module — see
# the note under "Visualization" above and the header of src/plot.jl.

# Classical error correction codes
include("hamming.jl")
export generate_Hamming_Parity_Check_Matrix

# Belief propagation algorithms
include("bp_algo.jl")
export BPSettings, save_bp_settings, load_bp_settings, is_decoder_failure,
       trim_constraints, run_bp

# Command line interface
include("command_line.jl")
export parse_command_line_args_NN, print_arguments, parse_hyper_parameters, disable_retrain_in_hyperparams,
       hyperparameter_seed, seed_tag_for, apply_training_seed!

# Correlation-adapted check node. BEFORE neuralbase.jl, whose `NeuralBPBase`
# carries a `SoftCheckTables` field; the kernels themselves only need `softplus`
# from utils.jl, which is resolved at call time.
include("soft_constraints.jl")
export CHECK_NODE_TANH, CHECK_NODE_ENRICHED, check_node_code, check_node_name, SoftCheckTables,
       empty_soft_check_tables, build_soft_check_tables, describe_soft_check_tables,
       apply_enriched_checks!, GPUSoftCheckState, build_gpu_soft_check_state,
       apply_enriched_checks_gpu, ENRICHED_MESSAGE_CAP, enriched_kernel_bytes_per_sample,
       cap_batch_size_for_enriched_kernel, release_device_array!, release_gpu_soft_check_state!,
       ENRICHED_KERNEL_MEMORY_BUDGET_BYTES,
       coupling_scale_from_logit, logit_from_coupling_scale, COUPLING_SCALE_LINK_MARGIN,
       ENRICHED_TABLE_PAIRWISE, ENRICHED_TABLE_BETHE, enriched_table_kind, bethe_table_path,
       read_bethe_log_weights, EnrichedKernelWorkspace, enriched_kernel_workspace,
       enriched_class_sums!, message_check_to_vertex_enriched!,
       backward_message_check_to_vertex_enriched!, backward_enriched_checks!,
       GPUEnrichedBackwardState, build_gpu_enriched_backward_state,
       release_gpu_enriched_backward_state!, backward_enriched_checks_gpu

# Neural belief propagation
include("neuralbase.jl")
export NeuralBPBase, NeuralBP, add_soft_constraints_to_neuralbpbase, parse_cer_data,
       rescale_single_qubit_error_rates,
       COUPLING_SCALE_TRANSFER_NONE, COUPLING_SCALE_TRANSFER_ALPHA_STAR, COUPLING_SCALE_TRANSFER_TAG,
       coupling_scale_transfer_mode, prior_softening_factor, CouplingScaleTransfer,
       transfer_coupling_scale, training_key_cer_data_file

# Nachmani Neural BP model
include("nachmani.jl")
export NachmaniNeuralBP, effective_coupling_scale

# Explicit-weight forward pass helpers
include("forward_pass_weights.jl")
export forward_pass_with_weights, c2v_to_v2c_with_weights!, readout_with_weights!, v2c_to_c2v!

# GPU-accelerated forward pass
include("forward_gpu.jl")
export forward_pass_gpu, release_gpu_state!, predict_recoveries_gpu, build_gpu_state,
       update_gpu_state_syndromes!, GPUState

# Hand-written backward pass, one forward rule at a time: CPU, then its GPU
# mirror (which needs `ArrayT` and `_to_dense_gpu` from forward_gpu.jl).
include("backward_pass_with_weights.jl")
export backward_v2c_to_c2v!, backward_c2v_to_v2c!, weight_gradients_c2v_to_v2c!,
       backward_log_tanh_split!, backward_atanh_exp_signed!, log_tanh_split_adjoint,
       atanh_exp_signed_adjoint, backward_readout!, weight_gradients_readout!
include("backward_pass_gpu.jl")
export GPUBackwardState, build_gpu_backward_state, release_gpu_backward_state!,
       backward_v2c_to_c2v_gpu, backward_c2v_to_v2c_gpu, weight_gradients_c2v_to_v2c_gpu,
       backward_readout_gpu, weight_gradients_readout_gpu, backward_atanh_exp_signed_gpu,
       backward_log_tanh_split_gpu

include("legacy.jl") # these are solely for debugging and testing, not intended for external use.
export forward_pass, c2v_to_v2c, v2c_to_c2v, readout,
       collect_decoder_statistics_correlated

# Console output. `print_info` is the one to use: a plain print, safe alongside
# Enzyme. `BracketedConsoleLogger` is defined but NOT installed — installing a
# custom global logger breaks `Enzyme.autodiff` (world age); see the file header.
include("logging.jl")
export print_info, print_bracketed_record, log_level_label, log_level_color,
       BracketedConsoleLogger, install_bracketed_logger!

# Print functions for Neural BP models
include("printfuns.jl")
export print_neuralbp_info, print_neuralbp_summary, print_simulation_results_to_console, print_console_rule

# Load and save Neural BP models
include("log_model.jl")
export load_trained_neuralbp_model, save_trained_neuralbp_model, load_base_BP_model

# Reading a weights file
include("nbp_weights.jl")
export load_trained_weights

# The base loss: the per-check residue options with their derivatives, the
# batch base loss and its gradient. BEFORE loss.jl, which combines it over layers.
include("base_loss.jl")
export compute_base_loss, compute_base_loss_gradient, smooth_loss, sine_residue_loss,
       smooth_loss_derivative, sine_residue_derivative, sigmoid_derivative,
       base_loss_code, base_loss_name, BASE_LOSS_SIN_RESIDUE, BASE_LOSS_SMOOTH

# Loss functions
include("loss.jl")
export compute_loss, base_loss_per_layer, softmin_loss,
       combine_layer_losses, combine_layer_losses_gradient, loss_layer_selection_code,
       loss_layer_selection_name, ramp_layer_weight, ramp_loss,
       LOSS_LAYERS_SOFTMIN, LOSS_LAYERS_LAST, LOSS_LAYERS_MEAN, LOSS_LAYERS_RAMP,
       DEFAULT_LOSS_LAYER_RAMP_SHARPNESS

# The gradient of the training loss by the hand-written backward pass (Enzyme is
# the oracle in tests/test_gradient.jl). AFTER loss.jl and the backward pass.
include("gradient.jl")
export ForwardTape, forward_pass_with_tape, LossAndGradients, compute_loss_and_gradients

# The same gradient with the message passing on the GPU (ArrayT: Metal, CUDA, or
# plain Arrays). AFTER gradient.jl, whose LossAndGradients it returns.
include("gradient_gpu.jl")
export GPUForwardTape, forward_pass_gpu_with_tape, release_gpu_forward_tape!,
       compute_loss_and_gradients_gpu

# Which samples of the training pool to train on. BEFORE train.jl, which calls it.
include("sample_selection.jl")
export filter_training_samples, error_weights, log_poisson_probability,
       poisson_over_present_weights, describe_training_selection, write_training_selection,
       FAILURE_BAND_MINIMUM_WEIGHT

# Training routines
include("train.jl")
export train_neuralbp!, train_neuralbp_enzyme!, train_Nachmani_neuralbp, manual_backprop_setting

# Predictions with trained models
include("predict.jl")
export predict_neuralbp, check_bp_solutions, predict_and_check_neuralbp, neuralbp_test_predictions,
       resolve_prediction_batch_size, reusable_gpu_state,
       count_syndrome_satisfactions, predict_and_diagnose_neuralbp, concatenate_diagnoses,
       commit_layer_rule_code, commit_layer_rule_name, COMMIT_LAYER_FIRST, COMMIT_LAYER_LAST,
       mean_committed_layer

# Standard BP as the unit-weight case of the neural forward pass. AFTER predict.jl,
# which provides the `neuralbp_test_predictions` it wraps.
include("standard_bp.jl")
export unit_weight_neuralbp, standard_bp_test_predictions

# Utility functions
include("utils.jl")
export safe_atanh_exp_signed, safe_atanh_exp_signed!, safe_log_tanh_split, safe_log_tanh_split!, random_values_around_one, compute_std_assuming_bernoulli,
       debug_log_tanh_split, xor_affine!, sparse_multiply!, sigmoid, softplus, fmt_probs,
       parse_memory, compute_optimal_batch_size_for

#===============================================================================
                               END OF MODULE
===============================================================================#

end # module CorrelatedBPDecoderWithCER