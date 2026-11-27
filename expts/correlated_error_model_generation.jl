using DelimitedFiles
using CorrelatedBPDecoderWithCER

# =============================================================================
# Training data drawn from the ballistic error model (src/error_model.jl).
#
# Every (seed mean, flip mean) pair of the grid is ONE model: its seed vector V and
# flip matrix A are drawn once and kept in
#     <error_models_directory>/ballistic_p_<seed mean>_q_<flip mean>_std_p_<seed sd>_q_<flip sd>/error_model.json
# by `BallisticErrorModel(directory; ...)`, so a later call with the same
# parameters — for a testing set, say — samples the same V and A. The directory
# name carries all four parameters, so a new parameter set gets a new directory;
# changing the edges under an existing one is refused.
# =============================================================================

function generate_ballistic_training_data(
    prefix::String,
    ballistic_per_qubit_error_probs::AbstractVector{Float64},
    ballistic_neighbour_error_probs::AbstractVector{Float64},
    samples_per_error_rate::Int;
    per_qubit_error_prob_std::Float64 = 0.0,
    neighbour_error_prob_std::Float64 = 0.0,
    error_models_directory::String = joinpath(prefix, "error_models"),
    output_errors_file::String = "./../data/hamming/ballistic_training_data.txt"
)::String
    """
    Training data for the ballistic error model: `samples_per_error_rate` draws for
    every (per-qubit, neighbour) pair of means, stacked into one file of the
    decoded (Z) component, one error pattern per COLUMN (the layout of the training
    and testing files).

    `prefix` holds HX.txt (it gives the number of qubits) and connectivity_matrix.txt
    (the edges, one (u, v) per row). Each pair's model is
    `BallisticErrorModel(<error_models_directory>/ballistic_…; …)`, with V drawn per
    qubit around the per-qubit mean and A per edge around the neighbour mean, using
    the two standard deviations given here (0, the default, gives the constant
    model: V = p on every qubit, A = q on every edge).
    """
    parity_check_matrix::Matrix{Int} = readdlm(joinpath(prefix, "HX.txt"), Int)
    connectivity_matrix::Matrix{Int} = readdlm(joinpath(prefix, "connectivity_matrix.txt"), Int)
    n_qubits::Int = size(parity_check_matrix, 2)
    error_rates::Vector{Tuple{Float64, Float64}} = [
        (per_qubit_error_prob, neighbour_error_prob)
        for per_qubit_error_prob in ballistic_per_qubit_error_probs
        for neighbour_error_prob in ballistic_neighbour_error_probs
    ]
    n_samples::Int = length(error_rates) * samples_per_error_rate
    standard_deviations_tag::String = fmt_probs(per_qubit_error_prob_std, neighbour_error_prob_std)

    z_errors::Matrix{Int} = zeros(Int, n_qubits, n_samples)
    for (rate_index, (per_qubit_error_prob, neighbour_error_prob)) in enumerate(error_rates)
        model_directory::String = joinpath(
            error_models_directory,
            "ballistic_" * fmt_probs(per_qubit_error_prob, neighbour_error_prob) * "_std_" * standard_deviations_tag)
        error_model::BallisticErrorModel = BallisticErrorModel(
            model_directory;
            correlations = connectivity_matrix,
            nqubits = n_qubits,
            per_qubit_error_prob_mean = per_qubit_error_prob,
            per_qubit_error_prob_std = per_qubit_error_prob_std,
            neighbour_error_prob_mean = neighbour_error_prob,
            neighbour_error_prob_std = neighbour_error_prob_std
        )
        print_error_model_info(error_model)

        pauli_errors::Matrix{Int} = sample_errors(error_model, n_qubits, samples_per_error_rate)
        first_column::Int = (rate_index - 1) * samples_per_error_rate
        for sample in 1:samples_per_error_rate
            # (X component, Z component) of the Pauli vector: the Z decoder sees the
            # second, 1 for Y and Z, 0 for I and X.
            z_component::Vector{Int} = last(separate_error_components(pauli_errors[sample, :]))
            z_errors[:, first_column + sample] = z_component
        end
    end

    writedlm(output_errors_file, z_errors, ' ')
    return output_errors_file
end
