using CorrelatedBPDecoderWithCER
using Test
using Random
using JSON

# =============================================================================
# Tests for the ballistic error model (src/error_model.jl) — the seed vector V,
# the flip matrix A, generate_ballistic_noise, error_model.json, the closed-form
# CER marginals — and for the estimators of src/empirical_cer.jl.
#
# The closed forms are compared with a Monte Carlo sample at a fixed seed, every
# cell within 5 standard errors. A numpy mirror of the sampler and the formulas
# (outputs/ballistic_cer/ballistic_va_mirror.py, 2026-11-03) put the largest
# deviation over the 128 cells at 1.9–3.3 standard errors in 6 seeds of the same
# size, and gave the J values the sign tests below rely on: 0 for (1, 5) and
# (1, 8), 1.84 for (6, 7), 0.83 for (1, 4), 2.72 for (1, 2).
#
# Run from `tests/`:  julia --project="./../" -e 'include("test_error_model.jl")'
# =============================================================================

function ballistic_test_edges()::Matrix{Int}
    """
    Eight qubits: the triangle 1-2-3, the path 3-4-5, the siblings 6 and 7 of
    qubit 5, and qubit 8 on no edge.
    """
    edges::Matrix{Int} = [1 2; 2 3; 1 3; 3 4; 4 5; 5 6; 5 7]
    return edges
end

function ballistic_test_model()::BallisticErrorModel
    """
    Per-qubit seeds and an asymmetric A on the test edges, so that every term of the
    closed forms appears: one-sided neighbours, common neighbours (3 for the pairs
    (1, 2) and (1, 4); 5 for (6, 7)), and a direction that never spreads (4 → 3).
    """
    seed_probabilities::Vector{Float64} = [0.05, 0.08, 0.03, 0.06, 0.04, 0.07, 0.02, 0.05]
    flip_probabilities::Matrix{Float64} = zeros(Float64, 8, 8)
    directed_flips::Vector{Tuple{Int, Int, Float64}} = [
        (1, 2, 0.6), (2, 1, 0.3),
        (2, 3, 0.5), (3, 2, 0.5),
        (1, 3, 0.2), (3, 1, 0.7),
        (3, 4, 0.4), (4, 3, 0.0),
        (4, 5, 0.9), (5, 4, 0.1),
        (5, 6, 0.8), (6, 5, 0.35),
        (5, 7, 0.45), (7, 5, 0.25),
    ]
    for (source, target, probability) in directed_flips
        flip_probabilities[source, target] = probability
    end
    model::BallisticErrorModel = BallisticErrorModel(seed_probabilities, flip_probabilities)
    return model
end

@testset "generate_ballistic_noise: standard deviations of 0 give the constant model" begin
    edges::Matrix{Int} = ballistic_test_edges()
    noise::BallisticNoise = generate_ballistic_noise(
        edges; nqubits = 8,
        per_qubit_error_prob_mean = 0.01, per_qubit_error_prob_std = 0.0,
        neighbour_error_prob_mean = 0.3, neighbour_error_prob_std = 0.0,
        rng = Xoshiro(1))
    @test noise.seed_probabilities == fill(0.01, 8)
    for edge in 1:size(edges, 1)
        qubit_u::Int = edges[edge, 1]
        qubit_v::Int = edges[edge, 2]
        @test noise.flip_probabilities[qubit_u, qubit_v] == 0.3
        @test noise.flip_probabilities[qubit_v, qubit_u] == 0.3
    end
    @test count(>(0.0), noise.flip_probabilities) == 2 * size(edges, 1)
    # nqubits = 0 takes the largest index on an edge: 7 here, qubit 8 being on none.
    inferred::BallisticNoise = generate_ballistic_noise(
        edges;
        per_qubit_error_prob_mean = 0.01, per_qubit_error_prob_std = 0.0,
        neighbour_error_prob_mean = 0.3, neighbour_error_prob_std = 0.0)
    @test length(inferred.seed_probabilities) == 7
end

@testset "generate_ballistic_noise: one draw per edge, clipped to [0, 1], reproducible" begin
    edges::Matrix{Int} = ballistic_test_edges()
    # 72 qubits, 64 of them on no edge; a seed mean of 0.01 with sd 0.05 puts 42% of
    # the seed draws below 0, so some are clipped.
    arguments::NamedTuple = (
        nqubits = 72,
        per_qubit_error_prob_mean = 0.01, per_qubit_error_prob_std = 0.05,
        neighbour_error_prob_mean = 0.3, neighbour_error_prob_std = 0.4)
    first_draw::BallisticNoise = generate_ballistic_noise(edges; arguments..., rng = Xoshiro(7))
    second_draw::BallisticNoise = generate_ballistic_noise(edges; arguments..., rng = Xoshiro(7))
    @test first_draw.seed_probabilities == second_draw.seed_probabilities
    @test first_draw.flip_probabilities == second_draw.flip_probabilities
    @test first_draw.flip_probabilities == permutedims(first_draw.flip_probabilities)
    @test all(probability -> 0.0 <= probability <= 1.0, first_draw.seed_probabilities)
    @test all(probability -> 0.0 <= probability <= 1.0, first_draw.flip_probabilities)
    @test count(==(0.0), first_draw.seed_probabilities) > 0
    on_an_edge::Matrix{Bool} = zeros(Bool, 72, 72)
    for edge in 1:size(edges, 1)
        on_an_edge[edges[edge, 1], edges[edge, 2]] = true
        on_an_edge[edges[edge, 2], edges[edge, 1]] = true
    end
    @test all(==(0.0), first_draw.flip_probabilities[.!on_an_edge])
    # Refused: a mean outside [0, 1], a negative sd, an edge off the qubits, a
    # self-loop, an edge given twice (in either orientation), three columns.
    @test_throws ArgumentError generate_ballistic_noise(edges; merge(arguments, (per_qubit_error_prob_mean = 1.5,))...)
    @test_throws ArgumentError generate_ballistic_noise(edges; merge(arguments, (neighbour_error_prob_std = -0.1,))...)
    @test_throws ArgumentError generate_ballistic_noise([1 80]; arguments...)
    @test_throws ArgumentError generate_ballistic_noise([3 3]; arguments...)
    @test_throws ArgumentError generate_ballistic_noise([1 2; 2 1]; arguments...)
    @test_throws ArgumentError generate_ballistic_noise([1 2 3]; arguments...)
end

@testset "BallisticErrorModel(V, A): validation and the edges it derives" begin
    model::BallisticErrorModel = ballistic_test_model()
    @test model.nqubits == 8
    # (3, 4) is an edge although A[4, 3] = 0: one direction is enough.
    @test model.correlations == [1 2; 1 3; 2 3; 3 4; 4 5; 5 6; 5 7]
    @test print_error_model_info(model; io = devnull) === nothing
    @test_throws ArgumentError BallisticErrorModel(Float64[], zeros(0, 0))
    @test_throws DimensionMismatch BallisticErrorModel(zeros(3), zeros(3, 4))
    @test_throws ArgumentError BallisticErrorModel([0.1, 1.5], zeros(2, 2))
    @test_throws ArgumentError BallisticErrorModel([0.1, NaN], zeros(2, 2))
    @test_throws ArgumentError BallisticErrorModel([0.1, 0.1], [0.0 -0.1; 0.0 0.0])
    @test_throws ArgumentError BallisticErrorModel([0.1, 0.1], [0.5 0.0; 0.0 0.0])
    # The arrays are copied: changing the caller's V afterwards does not change the model.
    seeds::Vector{Float64} = [0.1, 0.2]
    copied::BallisticErrorModel = BallisticErrorModel(seeds, [0.0 0.5; 0.5 0.0])
    seeds[1] = 0.9
    @test copied.seed_probabilities == [0.1, 0.2]
end

@testset "sample_error: one step, spreading from the seeds only" begin
    # Qubit 1 is always seeded and nothing else is; 1 always errs 2, and 2 would
    # always err 3 — but 2's error is induced, and induced errors do not spread.
    chain::BallisticErrorModel = BallisticErrorModel([1.0, 0.0, 0.0], [0.0 1.0 0.0; 0.0 0.0 1.0; 0.0 0.0 0.0])
    Random.seed!(3)
    errors::Matrix{Int} = sample_errors(chain, 3, 500)
    @test all(in(1:3), errors[:, 1])
    @test all(in(1:3), errors[:, 2])
    @test all(==(0), errors[:, 3])
    @test sort(unique(errors[:, 1])) == [1, 2, 3]
    @test_throws ArgumentError sample_error(chain, 4)
end

@testset "closed-form marginals against a Monte Carlo sample" begin
    model::BallisticErrorModel = ballistic_test_model()
    n_samples::Int = 400_000
    Random.seed!(20261103)
    pauli_errors::Matrix{Int} = sample_errors(model, 8, n_samples)
    # Binary matrices in the file layout (one pattern per column): any error, and
    # the Z component (Y or Z).
    pauli_y::Int = CorrelatedBPDecoderWithCER.PAULI_Y
    pauli_z::Int = CorrelatedBPDecoderWithCER.PAULI_Z
    any_errors::Matrix{Int} = permutedims(Int.(pauli_errors .!= 0))
    z_errors::Matrix{Int} = permutedims(Int.((pauli_errors .== pauli_y) .| (pauli_errors .== pauli_z)))

    analytic_any::Vector{Float64} = single_qubit_error_probabilities(model)
    empirical_any::Vector{Float64} = empirical_single_qubit_error_rates(any_errors)
    analytic_z::Vector{Float64} = get_cer_single_qubit_marginals(model)
    empirical_z::Vector{Float64} = empirical_single_qubit_error_rates(z_errors)
    @test analytic_z ≈ (2 / 3) .* analytic_any
    for qubit in 1:8
        any_standard_error::Float64 = sqrt(analytic_any[qubit] * (1 - analytic_any[qubit]) / n_samples)
        @test abs(empirical_any[qubit] - analytic_any[qubit]) < 5 * any_standard_error
        z_standard_error::Float64 = sqrt(analytic_z[qubit] * (1 - analytic_z[qubit]) / n_samples)
        @test abs(empirical_z[qubit] - analytic_z[qubit]) < 5 * z_standard_error
    end

    for qubit_i in 1:8, qubit_j in (qubit_i + 1):8
        analytic_table::NamedTuple = two_qubit_joint_probabilities(model, qubit_i, qubit_j)
        empirical_table::NamedTuple = empirical_two_qubit_joint_probabilities(z_errors, qubit_i, qubit_j)
        @test sum(analytic_table) ≈ 1.0
        for cell in (:p00, :p01, :p10, :p11)
            cell_probability::Float64 = analytic_table[cell]
            cell_standard_error::Float64 = sqrt(cell_probability * (1 - cell_probability) / n_samples)
            @test abs(empirical_table[cell] - cell_probability) < 5 * cell_standard_error
        end
    end

    # J on the edges, with the delta-method standard error sqrt(Σ 1/n_ab) of the counts.
    analytic_couplings::Vector{Float64} = get_cer_two_qubit_marginals(model)
    empirical_couplings::Vector{Float64} = empirical_two_qubit_couplings(z_errors, model.correlations)
    for edge in 1:size(model.correlations, 1)
        counts_table::NamedTuple = empirical_two_qubit_joint_probabilities(
            z_errors, model.correlations[edge, 1], model.correlations[edge, 2])
        coupling_standard_error::Float64 = sqrt(sum(1 ./ (n_samples .* collect(values(counts_table)))))
        @test abs(empirical_couplings[edge] - analytic_couplings[edge]) < 5 * coupling_standard_error
    end
end

@testset "J: independent pairs, siblings, shared neighbours" begin
    model::BallisticErrorModel = ballistic_test_model()
    couplings::Vector{Float64} = get_cer_two_qubit_marginals(model; pairs = [1 5; 1 8; 6 7; 1 4; 1 2])
    @test abs(couplings[1]) < 1e-9          # no edge, no common neighbour
    @test abs(couplings[2]) < 1e-9          # qubit 8 is on no edge
    @test couplings[3] > 0.0                # siblings: both reached from 5
    @test couplings[4] > 0.0                # common neighbour 3
    @test couplings[5] > couplings[4]       # an edge (and neighbour 3) beats neighbour 3 alone
    @test_throws ArgumentError pair_error_free_probability(model, 2, 2)
    @test_throws ArgumentError single_qubit_error_probability(model, 9)
end

@testset "the closed forms on one edge, by hand" begin
    seed_probability::Float64 = 0.1
    flip_probability::Float64 = 0.4
    two_qubits::BallisticErrorModel = BallisticErrorModel(
        [seed_probability, seed_probability], [0.0 flip_probability; flip_probability 0.0])
    # Qubit 1 is clean when unseeded and not reached from 2; both are clean exactly
    # when neither is seeded (an unseeded qubit spreads nothing).
    one_error_free::Float64 = (1 - seed_probability) * (1 - seed_probability * flip_probability)
    both_error_free::Float64 = (1 - seed_probability)^2
    both_errors::Float64 = 1 - 2 * one_error_free + both_error_free
    @test single_qubit_error_probability(two_qubits, 1) ≈ 1 - one_error_free
    @test pair_error_free_probability(two_qubits, 1, 2) ≈ both_error_free
    table::NamedTuple = two_qubit_joint_probabilities(two_qubits, 1, 2; component_probability = 1.0)
    @test table.p11 ≈ both_errors
    @test table.p10 ≈ (1 - one_error_free) - both_errors
    @test table.p00 ≈ both_error_free
end

@testset "error_model.json: drawn once, read back, checked against the arguments" begin
    edges::Matrix{Int} = ballistic_test_edges()
    directory::String = joinpath(mktempdir(), "ballistic")
    arguments::NamedTuple = (
        correlations = edges, nqubits = 8,
        per_qubit_error_prob_mean = 0.02, per_qubit_error_prob_std = 0.01,
        neighbour_error_prob_mean = 0.3, neighbour_error_prob_std = 0.1)
    created::BallisticErrorModel = BallisticErrorModel(directory; arguments..., rng = Xoshiro(11))
    path::String = joinpath(directory, BALLISTIC_ERROR_MODEL_FILENAME)
    @test isfile(path)

    # The file holds exactly the draw of generate_ballistic_noise with the same RNG.
    noise::BallisticNoise = generate_ballistic_noise(
        edges; nqubits = 8,
        per_qubit_error_prob_mean = 0.02, per_qubit_error_prob_std = 0.01,
        neighbour_error_prob_mean = 0.3, neighbour_error_prob_std = 0.1,
        rng = Xoshiro(11))
    @test created.seed_probabilities == noise.seed_probabilities
    @test created.flip_probabilities == noise.flip_probabilities

    # Reopened with another RNG, the edges reordered and flipped: the file wins.
    reordered::NamedTuple = merge(arguments, (correlations = edges[end:-1:1, [2, 1]],))
    reopened::BallisticErrorModel = BallisticErrorModel(directory; reordered..., rng = Xoshiro(12))
    @test reopened.seed_probabilities == created.seed_probabilities
    @test reopened.flip_probabilities == created.flip_probabilities
    loaded::BallisticErrorModel = read_ballistic_error_model(directory)
    @test loaded.flip_probabilities == created.flip_probabilities

    # The layout: 9 lines around one line per row of A, row u = the seeded qubit.
    @test length(readlines(path)) == 8 + 9
    contents::AbstractDict = open(JSON.parse, path, "r")
    @test contents["model"] == "ballistic"
    @test contents["nqubits"] == 8
    @test length(contents["flip_probabilities"]) == 8
    @test Float64(contents["flip_probabilities"][1][2]) == created.flip_probabilities[1, 2]
    @test Float64(contents["generation"]["neighbour_error_prob_mean"]) == 0.3

    # Refused: any parameter, the edges or the qubit count other than the file's;
    # a directory with no file to read; the file itself in place of its directory.
    @test_throws ArgumentError BallisticErrorModel(directory; merge(arguments, (neighbour_error_prob_mean = 0.31,))...)
    @test_throws ArgumentError BallisticErrorModel(directory; merge(arguments, (per_qubit_error_prob_std = 0.0,))...)
    @test_throws ArgumentError BallisticErrorModel(directory; merge(arguments, (correlations = edges[1:(end - 1), :],))...)
    @test_throws ArgumentError BallisticErrorModel(directory; merge(arguments, (nqubits = 9,))...)
    @test_throws ArgumentError read_ballistic_error_model(joinpath(directory, "no_model_here"))
    @test_throws ArgumentError BallisticErrorModel(path; arguments...)
    @test read_ballistic_error_model(directory).seed_probabilities == created.seed_probabilities
end

@testset "empirical CER estimators on a hand-counted sample" begin
    # Two qubits, five samples (one per column): both in samples 1 and 5, qubit 1
    # alone in 2, qubit 2 alone in 4, neither in 3.
    errors::Matrix{Int} = [1 1 0 0 1; 1 0 0 1 1]
    @test empirical_single_qubit_error_rates(errors) == [3 / 5, 3 / 5]
    table::NamedTuple = empirical_two_qubit_joint_probabilities(errors, 1, 2)
    @test table == (p00 = 1 / 5, p01 = 1 / 5, p10 = 1 / 5, p11 = 2 / 5)
    @test empirical_two_qubit_coupling(errors, 1, 2) ≈ log(2)
    @test empirical_two_qubit_couplings(errors, [1 2]) ≈ [log(2)]
    @test_throws ArgumentError empirical_single_qubit_error_rates([1 2; 0 1])
    @test_throws ArgumentError empirical_two_qubit_coupling(errors, 1, 1)
    @test_throws ArgumentError coupling_from_joint_probabilities(0.5, 0.5, 0.0, 0.0)
end
