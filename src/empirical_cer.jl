# =============================================================================
# Empirical CER marginals
#
# The single-qubit error rates and the two-qubit couplings J_ij of a CER file,
# estimated from a sample of binary error patterns — the Julia counterpart of the
# notebook generate_cer_data_bb (section "Computing the CER marginals"):
#
#     P(z_i = 1)       = #{samples with z_i = 1} / N
#     P(z_i = a, z_j = b) = #{samples with z_i = a and z_j = b} / N
#     J_ij = ln[(P11 + ε)(P00 + ε) / ((P10 + ε)(P01 + ε))],  ε = 1e-16 added to every cell,
#
# which is the convention `parse_cer_data` documents for the "(i, j) : J" lines
# (signed log odds ratio: 0 = independent, > 0 = correlated, < 0 = anti-correlated).
#
# `errors` is an (nqubits × nsamples) matrix of 0/1 entries, one error pattern per
# COLUMN — the layout of the training and testing files, so `readdlm(file, Int)`
# gives it directly. Qubits are 1-based. `sample_errors` of an error model returns
# the transpose (one pattern per row); `permutedims` it first.
#
# `coupling_from_joint_probabilities` is the J of any 2×2 table, so the analytic
# tables of an error model (`two_qubit_joint_probabilities` in error_model.jl) and
# the empirical ones below go through the same formula.
# =============================================================================

const DEFAULT_COUPLING_EPSILON = 1e-16

function coupling_from_joint_probabilities(
    p00::Float64,
    p01::Float64,
    p10::Float64,
    p11::Float64;
    epsilon::Float64 = 0.0
)::Float64
    """
    J = ln[(p11 + ε)(p00 + ε) / ((p10 + ε)(p01 + ε))], the log odds ratio of a
    2×2 table (p_ab = P(z_i = a, z_j = b)). ε regularises empty cells of an
    EMPIRICAL table (the notebook's 1e-16; a cell at 0 then pulls J to about
    ±37 instead of ±Inf). With ε = 0, the default for an exact table, a cell at 0
    is refused: the ratio is undefined there.
    """
    if epsilon < 0.0
        throw(ArgumentError("coupling_from_joint_probabilities: epsilon = $(epsilon) must be non-negative."))
    end
    if epsilon == 0.0 && (p00 <= 0.0 || p01 <= 0.0 || p10 <= 0.0 || p11 <= 0.0)
        throw(ArgumentError(
            "coupling_from_joint_probabilities: a cell of the table is zero " *
            "(p00=$(p00), p01=$(p01), p10=$(p10), p11=$(p11)), so J is undefined; pass epsilon > 0 for an empirical table."))
    end
    coupling::Float64 = log(((p11 + epsilon) * (p00 + epsilon)) / ((p10 + epsilon) * (p01 + epsilon)))
    return coupling
end

function check_binary_error_matrix(errors::AbstractMatrix{<:Integer})::Nothing
    """
    Refuse anything but 0/1 entries: a Pauli-coded matrix (entries up to 3) or a
    transposed file would silently give wrong rates.
    """
    if size(errors, 2) == 0
        throw(ArgumentError("check_binary_error_matrix: the matrix has no samples (no columns)."))
    end
    if any(entry -> entry != 0 && entry != 1, errors)
        throw(ArgumentError(
            "check_binary_error_matrix: entries must be 0 or 1 (one error type, one pattern per column); " *
            "use separate_error_components on Pauli-coded errors first."))
    end
    return nothing
end

function check_qubit_index(errors::AbstractMatrix{<:Integer}, qubit::Int, name::String)::Nothing
    n_qubits::Int = size(errors, 1)
    if qubit < 1 || qubit > n_qubits
        throw(ArgumentError("$(name): qubit $(qubit) is outside 1:$(n_qubits) (one row per qubit)."))
    end
    return nothing
end

function empirical_single_qubit_error_rate(errors::AbstractMatrix{<:Integer}, qubit::Int)::Float64
    """
    P(z_qubit = 1): the fraction of samples (columns) in which the qubit's entry is 1.
    """
    check_qubit_index(errors, qubit, "empirical_single_qubit_error_rate")
    n_samples::Int = size(errors, 2)
    n_errors::Int = count(==(1), view(errors, qubit, :))
    rate::Float64 = n_errors / n_samples
    return rate
end

function empirical_single_qubit_error_rates(errors::AbstractMatrix{<:Integer})::Vector{Float64}
    """
    P(z_k = 1) for every qubit k (row) of the sample — the "k : rate" lines of a CER file.
    """
    check_binary_error_matrix(errors)
    rates::Vector{Float64} = [empirical_single_qubit_error_rate(errors, qubit) for qubit in 1:size(errors, 1)]
    return rates
end

function empirical_two_qubit_joint_probabilities(
    errors::AbstractMatrix{<:Integer},
    qubit_i::Int,
    qubit_j::Int
)::NamedTuple{(:p00, :p01, :p10, :p11), NTuple{4, Float64}}
    """
    The 2×2 table P(z_i = a, z_j = b): the fraction of samples with z_i = a and
    z_j = b, for the four (a, b). Counted through the 0/1 arithmetic — n11 is the
    number of samples with both entries 1, n1· and n·1 the single counts — which
    gives the same four numbers as the notebook's `logical_and` count per cell.
    """
    check_qubit_index(errors, qubit_i, "empirical_two_qubit_joint_probabilities")
    check_qubit_index(errors, qubit_j, "empirical_two_qubit_joint_probabilities")
    n_samples::Int = size(errors, 2)
    row_i::AbstractVector{<:Integer} = view(errors, qubit_i, :)
    row_j::AbstractVector{<:Integer} = view(errors, qubit_j, :)
    n_i::Int = count(==(1), row_i)
    n_j::Int = count(==(1), row_j)
    n_both::Int = 0
    if qubit_i == qubit_j
        n_both = n_i
    else
        n_both = mapreduce((entry_i, entry_j) -> Int(entry_i == 1 && entry_j == 1), +, row_i, row_j)
    end
    p11::Float64 = n_both / n_samples
    p10::Float64 = (n_i - n_both) / n_samples
    p01::Float64 = (n_j - n_both) / n_samples
    p00::Float64 = (n_samples - n_i - n_j + n_both) / n_samples
    table::NamedTuple{(:p00, :p01, :p10, :p11), NTuple{4, Float64}} = (p00 = p00, p01 = p01, p10 = p10, p11 = p11)
    return table
end

function empirical_two_qubit_coupling(
    errors::AbstractMatrix{<:Integer},
    qubit_i::Int,
    qubit_j::Int;
    epsilon::Float64 = DEFAULT_COUPLING_EPSILON
)::Float64
    """
    J_ij of the sample: `coupling_from_joint_probabilities` of the empirical table,
    with ε added to every cell as the notebook does.
    """
    if qubit_i == qubit_j
        throw(ArgumentError("empirical_two_qubit_coupling: the two qubits must differ, got $(qubit_i) twice."))
    end
    table::NamedTuple{(:p00, :p01, :p10, :p11), NTuple{4, Float64}} =
        empirical_two_qubit_joint_probabilities(errors, qubit_i, qubit_j)
    coupling::Float64 = coupling_from_joint_probabilities(table.p00, table.p01, table.p10, table.p11; epsilon = epsilon)
    return coupling
end

function empirical_two_qubit_couplings(
    errors::AbstractMatrix{<:Integer},
    pairs::AbstractMatrix{<:Integer};
    epsilon::Float64 = DEFAULT_COUPLING_EPSILON
)::Vector{Float64}
    """
    J_ij for every row (i, j) of `pairs` — the "(i, j) : J" lines of a CER file,
    in the order of the rows (a code's within-check pairs, an error model's edges, ...).
    """
    check_binary_error_matrix(errors)
    if size(pairs, 2) != 2
        throw(ArgumentError("empirical_two_qubit_couplings: pairs must have two columns, got $(size(pairs, 2))."))
    end
    n_pairs::Int = size(pairs, 1)
    couplings::Vector{Float64} = Vector{Float64}(undef, n_pairs)
    for pair in 1:n_pairs
        couplings[pair] = empirical_two_qubit_coupling(errors, Int(pairs[pair, 1]), Int(pairs[pair, 2]); epsilon = epsilon)
    end
    return couplings
end
