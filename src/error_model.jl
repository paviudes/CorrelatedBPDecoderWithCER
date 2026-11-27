using JSON
using Printf
using Random

# =============================================================================
# Error models
#
# An error model samples Pauli error vectors, one entry per qubit:
#     0 = I, 1 = X, 2 = Y, 3 = Z
# (the convention `separate_error_components` reads). The decoders in this package
# work on ONE error type at a time — the Z decoder sees the binary vector
# 1[Pauli ∈ {Y, Z}], the X decoder 1[Pauli ∈ {X, Y}] — so a uniformly random
# non-identity Pauli has the decoded component with probability 2/3. That factor
# is what turns the "any error" probabilities of a model into the single-type
# marginals a CER file lists (`UNIFORM_PAULI_COMPONENT_PROBABILITY` below).
#
# The one model, `BallisticErrorModel`, is a vector and a matrix: V, the seed
# probability of every qubit, and A, the probability that a seeded qubit puts an
# error on another.
# `generate_ballistic_noise` draws them from Gaussians, and a directory keeps them
# in error_model.json, so that the training and the testing set of one experiment
# are sampled from the same V and A.
# =============================================================================

const PAULI_IDENTITY = 0
const PAULI_X = 1
const PAULI_Y = 2
const PAULI_Z = 3
const N_NONTRIVIAL_PAULIS = 3
# A uniformly random non-identity Pauli carries a Z component for Y and Z, an X
# component for X and Y: 2 of the 3 choices either way.
const UNIFORM_PAULI_COMPONENT_PROBABILITY = 2 / 3

abstract type ErrorModel end

# Every error model implements `sample_error(model, nqubits)::Vector{Int}`.
function sample_error(model::ErrorModel, nqubits::Int)::Vector{Int}
    throw(ArgumentError("sample_error is not implemented for the error model $(typeof(model))."))
end

function sample_errors(model::ErrorModel, nqubits::Int, nsamples::Int)::Matrix{Int}
    """
    `nsamples` independent draws of the model, one error vector per ROW
    (nsamples × nqubits). The training and testing files hold one error per
    COLUMN, so `permutedims` before writing one.
    """
    errors::Matrix{Int} = zeros(Int, nsamples, nqubits)
    for sample in 1:nsamples
        errors[sample, :] = sample_error(model, nqubits)
    end
    return errors
end

function print_error_model_info(model::ErrorModel; io::IO = stdout)::Nothing
    """
    Print the error model information in a readable format.
    """
    println(io, "** Error Model Information **")
    println(io, "Error Model: ", model.name)
    println(io, "Parameters: ", model.parameters_description)
    println(io, "----------------------------------------")
    return nothing
end

# -----------------------------------------------------------------------------
# The ballistic error model
# -----------------------------------------------------------------------------

# The file a ballistic model is kept in, inside the directory given to the constructor.
const BALLISTIC_ERROR_MODEL_FILENAME = "error_model.json"
# The "model" entry of that file.
const BALLISTIC_ERROR_MODEL_TAG = "ballistic"
# Its "convention" entry: how to read the file without this code (from Python, say,
# where the lists are 0-based: flip_probabilities[u - 1][v - 1]).
const BALLISTIC_ERROR_MODEL_CONVENTION =
    "seed_probabilities[k] = P(qubit k is seeded); flip_probabilities[u][v] = P(a seeded qubit u " *
    "puts an error on qubit v): row u is the seeded qubit, column v the target, qubits 1-based; " *
    "one step: an induced error does not spread; every error is a uniform non-identity Pauli " *
    "and the last one written stands"
# The Gaussian parameters an existing file is checked against.
const BALLISTIC_GENERATION_NUMBER_KEYS = (
    "per_qubit_error_prob_mean",
    "per_qubit_error_prob_std",
    "neighbour_error_prob_mean",
    "neighbour_error_prob_std",
)

# What `generate_ballistic_noise` returns: the seed vector V and the flip matrix A.
const BallisticNoise = NamedTuple{(:seed_probabilities, :flip_probabilities), Tuple{Vector{Float64}, Matrix{Float64}}}

struct BallisticErrorModel <: ErrorModel
    """
    Correlated errors that spread from seeds along the edges of a graph, defined by
    a vector and a matrix:
      V = `seed_probabilities`, V[k] the probability that qubit k is SEEDED;
      A = `flip_probabilities`, A[u, v] the probability that a seeded qubit u puts
          an error on qubit v (0 on the diagonal and between qubits with no edge).

    One draw has two stages, the second reading only the first's result:
      1. SEEDS: qubit k gets an error with probability V[k], independently.
      2. SPREAD: every SEEDED qubit u puts an error on each qubit v with probability
         A[u, v], independently. Induced errors do not spread further (one step),
         so a draw does not depend on how the qubits are numbered.

    Every error written is a fresh uniformly random non-identity Pauli and a later
    write replaces an earlier one: a qubit hit by several mechanisms carries ONE
    error (OR, not XOR), of a Pauli type that is uniform whatever hit it.

    `correlations` lists the edges, the pairs u < v with A[u, v] > 0 or A[v, u] > 0,
    one per row.

    Three ways to build one: from (V, A); from `generate_ballistic_noise`, which
    draws V and A from Gaussians; or from a directory, which keeps V and A in
    error_model.json (drawn and written on first use, read afterwards). The CER
    marginals have closed forms: `single_qubit_error_probabilities`,
    `two_qubit_joint_probabilities`, and the file-ready
    `get_cer_single_qubit_marginals` / `get_cer_two_qubit_marginals`.
    """
    name::String
    nqubits::Int
    seed_probabilities::Vector{Float64}
    flip_probabilities::Matrix{Float64}
    correlations::Matrix{Int}
    parameters_description::String
end

function is_probability(value::Float64)::Bool
    """
    True for a number in [0, 1]; false for anything else, NaN included.
    """
    in_unit_interval::Bool = 0.0 <= value <= 1.0
    return in_unit_interval
end

function spreading_edges(flip_probabilities::Matrix{Float64})::Matrix{Int}
    """
    The pairs u < v with A[u, v] > 0 or A[v, u] > 0, one per row, ordered by u and
    then v: the edges along which an error can spread.
    """
    n_qubits::Int = size(flip_probabilities, 1)
    first_qubits::Vector{Int} = Int[]
    second_qubits::Vector{Int} = Int[]
    for first_qubit in 1:n_qubits
        for second_qubit in (first_qubit + 1):n_qubits
            if flip_probabilities[first_qubit, second_qubit] > 0.0 || flip_probabilities[second_qubit, first_qubit] > 0.0
                push!(first_qubits, first_qubit)
                push!(second_qubits, second_qubit)
            end
        end
    end
    edges::Matrix{Int} = hcat(first_qubits, second_qubits)
    return edges
end

function ballistic_parameters_description(
    seed_probabilities::Vector{Float64},
    flip_probabilities::Matrix{Float64},
    correlations::Matrix{Int}
)::String
    """
    One line for `print_error_model_info`: the range and mean of V, and of A over
    both directions of every edge.
    """
    n_qubits::Int = length(seed_probabilities)
    n_edges::Int = size(correlations, 1)
    seed_mean::Float64 = sum(seed_probabilities) / n_qubits
    seed_summary::String = @sprintf(
        "seed_prob(min=%.4g,mean=%.4g,max=%.4g)", minimum(seed_probabilities), seed_mean, maximum(seed_probabilities))
    flip_summary::String = "flip_prob(none)"
    if n_edges > 0
        edge_flip_probabilities::Vector{Float64} = Vector{Float64}(undef, 2 * n_edges)
        for edge in 1:n_edges
            qubit_u::Int = correlations[edge, 1]
            qubit_v::Int = correlations[edge, 2]
            edge_flip_probabilities[2 * edge - 1] = flip_probabilities[qubit_u, qubit_v]
            edge_flip_probabilities[2 * edge] = flip_probabilities[qubit_v, qubit_u]
        end
        flip_mean::Float64 = sum(edge_flip_probabilities) / length(edge_flip_probabilities)
        flip_summary = @sprintf(
            "flip_prob(min=%.4g,mean=%.4g,max=%.4g)",
            minimum(edge_flip_probabilities), flip_mean, maximum(edge_flip_probabilities))
    end
    description::String = "$(seed_summary),$(flip_summary),n_edges=$(n_edges)"
    return description
end

function BallisticErrorModel(
    seed_probabilities::AbstractVector{<:Real},
    flip_probabilities::AbstractMatrix{<:Real};
    name::String = "Ballistic Error Model"
)::BallisticErrorModel
    """
    The model of the seed vector V = `seed_probabilities` and the flip matrix
    A = `flip_probabilities` (see the struct). A need not be symmetric. Refuses an
    entry outside [0, 1], an A of the wrong size, and a non-zero diagonal (a
    qubit's own error is its seed, V[k]). Both arrays are copied.
    """
    n_qubits::Int = length(seed_probabilities)
    if n_qubits < 1
        throw(ArgumentError("BallisticErrorModel: seed_probabilities is empty; it needs one entry per qubit."))
    end
    if size(flip_probabilities) != (n_qubits, n_qubits)
        throw(DimensionMismatch(
            "BallisticErrorModel: flip_probabilities is $(size(flip_probabilities, 1))×$(size(flip_probabilities, 2)), " *
            "but there are $(n_qubits) seed probabilities, so it must be $(n_qubits)×$(n_qubits)."))
    end
    seeds::Vector{Float64} = Vector{Float64}(seed_probabilities)
    flips::Matrix{Float64} = Matrix{Float64}(flip_probabilities)
    for qubit in 1:n_qubits
        if !is_probability(seeds[qubit])
            throw(ArgumentError("BallisticErrorModel: seed_probabilities[$(qubit)] = $(seeds[qubit]) is not in [0, 1]."))
        end
    end
    for source in 1:n_qubits
        for target in 1:n_qubits
            if !is_probability(flips[source, target])
                throw(ArgumentError(
                    "BallisticErrorModel: flip_probabilities[$(source), $(target)] = $(flips[source, target]) is not in [0, 1]."))
            end
        end
        if flips[source, source] != 0.0
            throw(ArgumentError(
                "BallisticErrorModel: flip_probabilities[$(source), $(source)] = $(flips[source, source]); the diagonal " *
                "must be 0 (a qubit's own error is its seed probability)."))
        end
    end
    correlations::Matrix{Int} = spreading_edges(flips)
    parameters_description::String = ballistic_parameters_description(seeds, flips, correlations)
    model::BallisticErrorModel = BallisticErrorModel(name, n_qubits, seeds, flips, correlations, parameters_description)
    return model
end

function sample_error(model::BallisticErrorModel, nqubits::Int)::Vector{Int}
    """
    One draw of the ballistic model as a Pauli vector (0 = I, 1 = X, 2 = Y, 3 = Z):
    seeds first, then one step of spreading from the seeds only.
    """
    if nqubits != model.nqubits
        throw(ArgumentError("sample_error: the model has $(model.nqubits) qubits but $(nqubits) were requested."))
    end
    error_vector::Vector{Int} = fill(PAULI_IDENTITY, nqubits)
    seeded::Vector{Bool} = Vector{Bool}(rand(nqubits) .< model.seed_probabilities)
    for qubit in 1:nqubits
        if seeded[qubit]
            error_vector[qubit] = rand(1:N_NONTRIVIAL_PAULIS)
        end
    end
    for source in 1:nqubits
        if seeded[source]
            for target in 1:nqubits
                if rand() < model.flip_probabilities[source, target]
                    error_vector[target] = rand(1:N_NONTRIVIAL_PAULIS)
                end
            end
        end
    end
    return error_vector
end

# ---- Drawing V and A -----------------------------------------------------------

function resolve_ballistic_nqubits(correlations::AbstractMatrix{<:Integer}, nqubits::Int)::Int
    """
    The number of qubits of a model on the edges `correlations` (one (u, v) per
    row): `nqubits`, or with `nqubits = 0` the largest index in `correlations`.
    """
    if size(correlations, 2) != 2
        throw(ArgumentError(
            "ballistic noise: correlations must have two columns (one edge per row), got $(size(correlations, 2))."))
    end
    n_qubits::Int = nqubits
    if n_qubits == 0
        if size(correlations, 1) == 0
            throw(ArgumentError("ballistic noise: with no edges the number of qubits cannot be inferred; pass nqubits."))
        end
        n_qubits = Int(maximum(correlations))
    end
    if n_qubits < 1
        throw(ArgumentError("ballistic noise: nqubits = $(n_qubits) must be positive."))
    end
    return n_qubits
end

function check_ballistic_edges(correlations::AbstractMatrix{<:Integer}, n_qubits::Int)::Nothing
    """
    Refuse an edge naming a qubit outside 1:n_qubits, a self-loop, and an edge
    given twice (in either orientation): the last two would double-count a mechanism.
    """
    seen_edges::Set{Tuple{Int, Int}} = Set{Tuple{Int, Int}}()
    for edge in 1:size(correlations, 1)
        qubit_u::Int = Int(correlations[edge, 1])
        qubit_v::Int = Int(correlations[edge, 2])
        if qubit_u < 1 || qubit_u > n_qubits || qubit_v < 1 || qubit_v > n_qubits
            throw(ArgumentError("ballistic noise: edge ($(qubit_u), $(qubit_v)) names a qubit outside 1:$(n_qubits)."))
        end
        if qubit_u == qubit_v
            throw(ArgumentError("ballistic noise: edge $(edge) is a self-loop on qubit $(qubit_u)."))
        end
        undirected_edge::Tuple{Int, Int} = (min(qubit_u, qubit_v), max(qubit_u, qubit_v))
        if undirected_edge in seen_edges
            throw(ArgumentError("ballistic noise: edge ($(qubit_u), $(qubit_v)) appears more than once."))
        end
        push!(seen_edges, undirected_edge)
    end
    return nothing
end

function check_ballistic_generation_parameters(
    per_qubit_error_prob_mean::Float64,
    per_qubit_error_prob_std::Float64,
    neighbour_error_prob_mean::Float64,
    neighbour_error_prob_std::Float64
)::Nothing
    """
    Both means must be probabilities, both standard deviations finite and ≥ 0.
    """
    for (label, mean_value) in (("per_qubit_error_prob_mean", per_qubit_error_prob_mean),
                                ("neighbour_error_prob_mean", neighbour_error_prob_mean))
        if !is_probability(mean_value)
            throw(ArgumentError("ballistic noise: $(label) = $(mean_value) is not in [0, 1]."))
        end
    end
    for (label, std_value) in (("per_qubit_error_prob_std", per_qubit_error_prob_std),
                               ("neighbour_error_prob_std", neighbour_error_prob_std))
        if !(isfinite(std_value) && std_value >= 0.0)
            throw(ArgumentError("ballistic noise: $(label) = $(std_value) must be finite and non-negative."))
        end
    end
    return nothing
end

function generate_ballistic_noise(
    correlations::AbstractMatrix{<:Integer};
    nqubits::Int = 0,
    per_qubit_error_prob_mean::Float64,
    per_qubit_error_prob_std::Float64,
    neighbour_error_prob_mean::Float64,
    neighbour_error_prob_std::Float64,
    rng::AbstractRNG = Random.default_rng()
)::BallisticNoise
    """
    Draw the seed vector V and the flip matrix A of a ballistic model on the edges
    `correlations` (one (u, v) per row):
        V[k]              ~ N(per_qubit_error_prob_mean, per_qubit_error_prob_std²), one draw per qubit;
        A[u, v] = A[v, u] ~ N(neighbour_error_prob_mean, neighbour_error_prob_std²), one draw per edge;
    every draw clipped to [0, 1], and A = 0 between qubits with no edge. Clipping
    puts probability mass at exactly 0 (or 1) and so moves the realised means; how
    many draws were clipped is printed. Standard deviations of 0 give the constant
    model (V = p on every qubit, A = q on every edge).

    `nqubits = 0` takes the number of qubits from the largest index in
    `correlations`; pass it when the code has qubits in no edge. V is drawn first,
    then the edges in row order, all from `rng`.
    """
    check_ballistic_generation_parameters(
        per_qubit_error_prob_mean, per_qubit_error_prob_std, neighbour_error_prob_mean, neighbour_error_prob_std)
    n_qubits::Int = resolve_ballistic_nqubits(correlations, nqubits)
    check_ballistic_edges(correlations, n_qubits)

    seed_probabilities::Vector{Float64} = Vector{Float64}(undef, n_qubits)
    n_seeds_clipped::Int = 0
    for qubit in 1:n_qubits
        seed_draw::Float64 = per_qubit_error_prob_mean + per_qubit_error_prob_std * randn(rng)
        seed_probabilities[qubit] = clamp(seed_draw, 0.0, 1.0)
        if seed_probabilities[qubit] != seed_draw
            n_seeds_clipped += 1
        end
    end

    n_edges::Int = size(correlations, 1)
    flip_probabilities::Matrix{Float64} = zeros(Float64, n_qubits, n_qubits)
    n_flips_clipped::Int = 0
    total_edge_flip_probability::Float64 = 0.0
    for edge in 1:n_edges
        qubit_u::Int = Int(correlations[edge, 1])
        qubit_v::Int = Int(correlations[edge, 2])
        flip_draw::Float64 = neighbour_error_prob_mean + neighbour_error_prob_std * randn(rng)
        flip_probability::Float64 = clamp(flip_draw, 0.0, 1.0)
        if flip_probability != flip_draw
            n_flips_clipped += 1
        end
        flip_probabilities[qubit_u, qubit_v] = flip_probability
        flip_probabilities[qubit_v, qubit_u] = flip_probability
        total_edge_flip_probability += flip_probability
    end

    if n_seeds_clipped > 0 || n_flips_clipped > 0
        realised_seed_mean::Float64 = sum(seed_probabilities) / n_qubits
        realised_flip_mean::Float64 = total_edge_flip_probability / max(n_edges, 1)
        @info @sprintf(
            "generate_ballistic_noise: clipped to [0, 1]: %d of %d seed probabilities (mean %.4g, asked %.4g), %d of %d edge flip probabilities (mean %.4g, asked %.4g).",
            n_seeds_clipped, n_qubits, realised_seed_mean, per_qubit_error_prob_mean,
            n_flips_clipped, n_edges, realised_flip_mean, neighbour_error_prob_mean)
    end

    noise::BallisticNoise = (seed_probabilities = seed_probabilities, flip_probabilities = flip_probabilities)
    return noise
end

# ---- Keeping a ballistic model in a directory: error_model.json ----------------
#
# The file holds "nqubits", the vector "seed_probabilities", the matrix
# "flip_probabilities" as a list of rows (row u = the seeded qubit), and a
# "generation" record: the four Gaussian parameters and the edges they were drawn
# on. It is written once, by the directory constructor, and read every time after.

function ballistic_error_model_path(directory::AbstractString)::String
    """
    `<directory>/error_model.json`. Refuses a path that is a file: the argument is
    the directory that holds error_model.json, not the file itself.
    """
    if isfile(directory)
        throw(ArgumentError(
            "ballistic error model: $(directory) is a file; pass the directory that holds (or will hold) " *
            "$(BALLISTIC_ERROR_MODEL_FILENAME)."))
    end
    path::String = joinpath(String(directory), BALLISTIC_ERROR_MODEL_FILENAME)
    return path
end

function ballistic_generation_record(
    correlations::AbstractMatrix{<:Integer},
    per_qubit_error_prob_mean::Float64,
    per_qubit_error_prob_std::Float64,
    neighbour_error_prob_mean::Float64,
    neighbour_error_prob_std::Float64
)::Dict{String, Any}
    """
    The "generation" entry of error_model.json: the four Gaussian parameters, the
    edges as given (one [u, v] per edge), and how the draws were made.
    """
    edges::Vector{Vector{Int}} = [[Int(correlations[edge, 1]), Int(correlations[edge, 2])] for edge in 1:size(correlations, 1)]
    record::Dict{String, Any} = Dict{String, Any}(
        "per_qubit_error_prob_mean" => per_qubit_error_prob_mean,
        "per_qubit_error_prob_std" => per_qubit_error_prob_std,
        "neighbour_error_prob_mean" => neighbour_error_prob_mean,
        "neighbour_error_prob_std" => neighbour_error_prob_std,
        "edges" => edges,
        "draws" => "V[k] ~ N(per_qubit_error_prob_mean, per_qubit_error_prob_std^2) per qubit and " *
                   "A[u][v] = A[v][u] ~ N(neighbour_error_prob_mean, neighbour_error_prob_std^2) per edge, " *
                   "each clipped to [0, 1]; A = 0 off the edges (generate_ballistic_noise)"
    )
    return record
end

function write_ballistic_error_model(path::String, noise::BallisticNoise, generation::Dict{String, Any})::Nothing
    """
    Write V, A and the generation record to `path` as JSON, one row of A per line
    so that the file can be read by eye. Every value goes through `JSON.json`.
    Refuses to replace an existing file.
    """
    if ispath(path)
        throw(ArgumentError("write_ballistic_error_model: $(path) already exists; refusing to replace it."))
    end
    n_qubits::Int = length(noise.seed_probabilities)
    lines::Vector{String} = String[]
    push!(lines, "{")
    push!(lines, "  \"model\": $(JSON.json(BALLISTIC_ERROR_MODEL_TAG)),")
    push!(lines, "  \"convention\": $(JSON.json(BALLISTIC_ERROR_MODEL_CONVENTION)),")
    push!(lines, "  \"nqubits\": $(n_qubits),")
    push!(lines, "  \"generation\": $(JSON.json(generation)),")
    push!(lines, "  \"seed_probabilities\": $(JSON.json(noise.seed_probabilities)),")
    push!(lines, "  \"flip_probabilities\": [")
    for source in 1:n_qubits
        row_text::String = "    " * JSON.json(noise.flip_probabilities[source, :])
        if source < n_qubits
            row_text *= ","
        end
        push!(lines, row_text)
    end
    push!(lines, "  ]")
    push!(lines, "}")
    file_text::String = join(lines, "\n") * "\n"
    write(path, file_text)
    return nothing
end

function parse_ballistic_error_model_file(path::String)::AbstractDict{String, Any}
    """
    The JSON object in `path`, after checking that it is one and, when it says
    which model it holds, that the model is the ballistic one.
    """
    parsed_file::Any = open(JSON.parse, path, "r")
    if !(parsed_file isa AbstractDict)
        throw(ArgumentError("ballistic error model: $(path) does not hold a JSON object."))
    end
    contents::AbstractDict{String, Any} = parsed_file
    if haskey(contents, "model") && contents["model"] != BALLISTIC_ERROR_MODEL_TAG
        throw(ArgumentError(
            "ballistic error model: $(path) holds the model \"$(contents["model"])\", not \"$(BALLISTIC_ERROR_MODEL_TAG)\"."))
    end
    return contents
end

function ballistic_model_from_file_contents(
    contents::AbstractDict{String, Any},
    path::String;
    name::String = "Ballistic Error Model"
)::BallisticErrorModel
    """
    The model of the "seed_probabilities" vector and the "flip_probabilities"
    matrix (a list of rows) of a parsed error_model.json, their sizes checked
    against its "nqubits". The values are checked by the (V, A) constructor.
    """
    for key in ("nqubits", "seed_probabilities", "flip_probabilities")
        if !haskey(contents, key)
            throw(ArgumentError("ballistic error model: $(path) has no \"$(key)\" entry."))
        end
    end
    n_qubits::Int = Int(contents["nqubits"])
    seed_entries::AbstractVector = contents["seed_probabilities"]
    flip_rows::AbstractVector = contents["flip_probabilities"]
    if length(seed_entries) != n_qubits || length(flip_rows) != n_qubits
        throw(DimensionMismatch(
            "ballistic error model: $(path) says nqubits = $(n_qubits) but holds $(length(seed_entries)) seed " *
            "probabilities and $(length(flip_rows)) rows of flip probabilities."))
    end
    seed_probabilities::Vector{Float64} = Float64.(seed_entries)
    flip_probabilities::Matrix{Float64} = zeros(Float64, n_qubits, n_qubits)
    for source in 1:n_qubits
        flip_row::AbstractVector = flip_rows[source]
        if length(flip_row) != n_qubits
            throw(DimensionMismatch(
                "ballistic error model: row $(source) of flip_probabilities in $(path) has $(length(flip_row)) " *
                "entries, not $(n_qubits)."))
        end
        for target in 1:n_qubits
            flip_probabilities[source, target] = Float64(flip_row[target])
        end
    end
    model::BallisticErrorModel = BallisticErrorModel(seed_probabilities, flip_probabilities; name = name)
    return model
end

function undirected_edge_set(edges::AbstractVector)::Set{Tuple{Int, Int}}
    """
    A list of [u, v] pairs as a set of (min, max) tuples, so that neither the order
    of the list nor the orientation of an edge matters.
    """
    edge_set::Set{Tuple{Int, Int}} = Set{Tuple{Int, Int}}()
    for edge in edges
        qubit_u::Int = Int(edge[1])
        qubit_v::Int = Int(edge[2])
        push!(edge_set, (min(qubit_u, qubit_v), max(qubit_u, qubit_v)))
    end
    return edge_set
end

function check_ballistic_generation_matches(
    contents::AbstractDict{String, Any},
    requested_generation::Dict{String, Any},
    requested_nqubits::Int,
    path::String
)::Nothing
    """
    Refuse an error_model.json whose number of qubits, edges or Gaussian
    parameters differ from the ones asked for, listing every difference. The
    numbers are compared exactly: `JSON.json` writes the shortest decimal that
    reads back as the same Float64.
    """
    if !haskey(contents, "generation")
        throw(ArgumentError(
            "BallisticErrorModel: $(path) has no \"generation\" entry, so it cannot be checked against the " *
            "parameters given; open it with read_ballistic_error_model(directory)."))
    end
    stored_generation::AbstractDict{String, Any} = contents["generation"]
    differences::Vector{String} = String[]
    stored_nqubits::Int = Int(contents["nqubits"])
    if stored_nqubits != requested_nqubits
        push!(differences, "nqubits: $(stored_nqubits) in the file, $(requested_nqubits) asked for")
    end
    for key in BALLISTIC_GENERATION_NUMBER_KEYS
        requested_value::Float64 = requested_generation[key]
        if haskey(stored_generation, key)
            stored_value::Float64 = Float64(stored_generation[key])
            if stored_value != requested_value
                push!(differences, "$(key): $(stored_value) in the file, $(requested_value) asked for")
            end
        else
            push!(differences, "$(key): not in the file, $(requested_value) asked for")
        end
    end
    stored_edges::Set{Tuple{Int, Int}} = undirected_edge_set(get(stored_generation, "edges", Any[]))
    requested_edges::Set{Tuple{Int, Int}} = undirected_edge_set(requested_generation["edges"])
    if stored_edges != requested_edges
        n_only_stored::Int = length(setdiff(stored_edges, requested_edges))
        n_only_requested::Int = length(setdiff(requested_edges, stored_edges))
        push!(differences,
            "edges: $(length(stored_edges)) in the file, $(length(requested_edges)) asked for " *
            "($(n_only_stored) only in the file, $(n_only_requested) only asked for)")
    end
    if !isempty(differences)
        throw(ArgumentError(
            "BallisticErrorModel: $(path) was generated with other parameters:\n  " * join(differences, "\n  ") *
            "\nUse another directory, or delete the file to draw a new model there."))
    end
    return nothing
end

function BallisticErrorModel(
    directory::AbstractString;
    correlations::AbstractMatrix{<:Integer},
    nqubits::Int = 0,
    per_qubit_error_prob_mean::Float64,
    per_qubit_error_prob_std::Float64,
    neighbour_error_prob_mean::Float64,
    neighbour_error_prob_std::Float64,
    rng::AbstractRNG = Random.default_rng(),
    name::String = "Ballistic Error Model"
)::BallisticErrorModel
    """
    The ballistic model kept in `<directory>/error_model.json`.

    If the file is not there, V and A are drawn by `generate_ballistic_noise` (same
    arguments) and written to it, creating the directory. If it is there, V and A
    are read from it, and the arguments must be the ones it was generated with —
    the same number of qubits, the same edges (in any order and orientation) and
    the same four Gaussian parameters — or the call is refused: a file drawn for
    other parameters would otherwise stand in for the noise asked for without a
    word. Either way the model is read from the file, so a new model and a
    reopened one are the same.

    `rng` is used only for a new draw. The file, not the RNG, is the record of V
    and A: every set sampled from one directory, training and testing alike, sees
    the same V and A. `read_ballistic_error_model(directory)` opens a file without
    the parameters.
    """
    path::String = ballistic_error_model_path(directory)
    n_qubits::Int = resolve_ballistic_nqubits(correlations, nqubits)
    check_ballistic_edges(correlations, n_qubits)
    check_ballistic_generation_parameters(
        per_qubit_error_prob_mean, per_qubit_error_prob_std, neighbour_error_prob_mean, neighbour_error_prob_std)
    requested_generation::Dict{String, Any} = ballistic_generation_record(
        correlations, per_qubit_error_prob_mean, per_qubit_error_prob_std, neighbour_error_prob_mean, neighbour_error_prob_std)

    file_existed::Bool = isfile(path)
    if !file_existed
        noise::BallisticNoise = generate_ballistic_noise(
            correlations;
            nqubits = n_qubits,
            per_qubit_error_prob_mean = per_qubit_error_prob_mean,
            per_qubit_error_prob_std = per_qubit_error_prob_std,
            neighbour_error_prob_mean = neighbour_error_prob_mean,
            neighbour_error_prob_std = neighbour_error_prob_std,
            rng = rng
        )
        mkpath(String(directory))
        write_ballistic_error_model(path, noise, requested_generation)
    end

    contents::AbstractDict{String, Any} = parse_ballistic_error_model_file(path)
    model::BallisticErrorModel = ballistic_model_from_file_contents(contents, path; name = name)
    check_ballistic_generation_matches(contents, requested_generation, n_qubits, path)
    if file_existed
        @info "BallisticErrorModel: read V and A from the existing $(path)."
    else
        @info "BallisticErrorModel: drew V and A and wrote them to $(path)."
    end
    return model
end

function read_ballistic_error_model(directory::AbstractString; name::String = "Ballistic Error Model")::BallisticErrorModel
    """
    The ballistic model in `<directory>/error_model.json`, with no parameters to
    check it against: for a file made elsewhere, or to analyse a model afterwards.
    Refuses a directory without the file.
    """
    path::String = ballistic_error_model_path(directory)
    if !isfile(path)
        throw(ArgumentError(
            "read_ballistic_error_model: there is no $(BALLISTIC_ERROR_MODEL_FILENAME) in $(directory); " *
            "BallisticErrorModel(directory; correlations, ...) draws and writes one."))
    end
    contents::AbstractDict{String, Any} = parse_ballistic_error_model_file(path)
    model::BallisticErrorModel = ballistic_model_from_file_contents(contents, path; name = name)
    return model
end

# ---- CER marginals of the ballistic model, in closed form ----------------------
#
# Notation: E_k is the indicator that qubit k carries an error of ANY type and
# z_k = E_k · c_k its component of the decoded type. Every write of an error draws
# a fresh uniform Pauli and the last write stands, so given E_k = 1 the Pauli is
# uniform and independent of which mechanisms fired and of every other qubit:
# the c_k are i.i.d. Bernoulli(f), f = `component_probability` (2/3 for Z or X),
# independent of the E's. Hence
#     P(z_k = 1)          = f · P(E_k = 1),
#     P(z_i = 1, z_j = 1) = f² · P(E_i = 1, E_j = 1),
# and the rest of the 2×2 table follows from these two marginals.

function check_ballistic_qubit(model::BallisticErrorModel, qubit::Int, function_name::String)::Nothing
    if qubit < 1 || qubit > model.nqubits
        throw(ArgumentError("$(function_name): qubit $(qubit) is outside 1:$(model.nqubits)."))
    end
    return nothing
end

function single_qubit_error_probability(model::BallisticErrorModel, qubit::Int)::Float64
    """
    P(E_k = 1): the probability that qubit k carries an error of any type.

    Qubit k is error-free when its own seed is absent AND no seeded qubit spreads
    to it. Each of these involves a different seed, so they are independent:
        P(E_k = 0) = (1 − V[k]) ∏_{a ≠ k} (1 − V[a] A[a, k]),
    where a qubit with no edge to k contributes 1.
    """
    check_ballistic_qubit(model, qubit, "single_qubit_error_probability")
    seed_probabilities::Vector{Float64} = model.seed_probabilities
    flip_probabilities::Matrix{Float64} = model.flip_probabilities
    error_free::Float64 = 1.0 - seed_probabilities[qubit]
    for source in 1:model.nqubits
        if source != qubit
            error_free *= 1.0 - seed_probabilities[source] * flip_probabilities[source, qubit]
        end
    end
    error_probability::Float64 = 1.0 - error_free
    return error_probability
end

function single_qubit_error_probabilities(model::BallisticErrorModel)::Vector{Float64}
    """
    P(E_k = 1) for every qubit k (see `single_qubit_error_probability`).
    """
    probabilities::Vector{Float64} = [single_qubit_error_probability(model, qubit) for qubit in 1:model.nqubits]
    return probabilities
end

function pair_error_free_probability(model::BallisticErrorModel, qubit_i::Int, qubit_j::Int)::Float64
    """
    P(E_i = 0, E_j = 0): neither qubit carries an error of any type.

    Both are error-free when neither is seeded and no seeded third qubit spreads to
    either. With both seeds absent nothing spreads between i and j, so only the
    third qubits c matter, each through its own seed:
        P(c hits neither) = (1 − V[c]) + V[c] (1 − A[c, i]) (1 − A[c, j]),
    which is 1 − V[c] A[c, i] when c spreads to i only, and 1 when it spreads to
    neither. Every factor involves a different seed, so they multiply:
        P(E_i = 0, E_j = 0) = (1 − V[i]) (1 − V[j]) ∏_{c ≠ i, j} [(1 − V[c]) + V[c] (1 − A[c, i]) (1 − A[c, j])].
    Two qubits with no edge and no common neighbour are independent (J = 0, up
    to rounding).
    """
    check_ballistic_qubit(model, qubit_i, "pair_error_free_probability")
    check_ballistic_qubit(model, qubit_j, "pair_error_free_probability")
    if qubit_i == qubit_j
        throw(ArgumentError("pair_error_free_probability: the two qubits must differ, got $(qubit_i) twice."))
    end
    seed_probabilities::Vector{Float64} = model.seed_probabilities
    flip_probabilities::Matrix{Float64} = model.flip_probabilities
    probability::Float64 = (1.0 - seed_probabilities[qubit_i]) * (1.0 - seed_probabilities[qubit_j])
    for source in 1:model.nqubits
        if source != qubit_i && source != qubit_j
            flip_to_i::Float64 = flip_probabilities[source, qubit_i]
            flip_to_j::Float64 = flip_probabilities[source, qubit_j]
            # The one-sided forms are the general one at a zero, written out so
            # that a qubit reaching neither contributes exactly 1.
            if flip_to_j == 0.0
                probability *= 1.0 - seed_probabilities[source] * flip_to_i
            elseif flip_to_i == 0.0
                probability *= 1.0 - seed_probabilities[source] * flip_to_j
            else
                probability *= (1.0 - seed_probabilities[source]) +
                               seed_probabilities[source] * (1.0 - flip_to_i) * (1.0 - flip_to_j)
            end
        end
    end
    return probability
end

function two_qubit_joint_probabilities(
    model::BallisticErrorModel,
    qubit_i::Int,
    qubit_j::Int;
    component_probability::Float64 = UNIFORM_PAULI_COMPONENT_PROBABILITY
)::NamedTuple{(:p00, :p01, :p10, :p11), NTuple{4, Float64}}
    """
    The 2×2 table P(z_i = a, z_j = b) of the binary errors of one type on qubits
    i and j, `component_probability` = f being the probability that an error has
    that type's component (2/3 for a uniformly random Pauli; 1 for a model that
    only produces one type).

        P(E_i = 1, E_j = 1) = 1 − P(E_i = 0) − P(E_j = 0) + P(E_i = 0, E_j = 0)
        p11 = f² P(E_i = 1, E_j = 1),   p1· = f P(E_i = 1),   p·1 = f P(E_j = 1),
        p10 = p1· − p11,   p01 = p·1 − p11,   p00 = 1 − p1· − p·1 + p11.
    """
    if component_probability < 0.0 || component_probability > 1.0
        throw(ArgumentError("two_qubit_joint_probabilities: component_probability = $(component_probability) is not in [0, 1]."))
    end
    error_i::Float64 = single_qubit_error_probability(model, qubit_i)
    error_j::Float64 = single_qubit_error_probability(model, qubit_j)
    both_error_free::Float64 = pair_error_free_probability(model, qubit_i, qubit_j)
    both_errors::Float64 = error_i + error_j - 1.0 + both_error_free
    p1_i::Float64 = component_probability * error_i
    p1_j::Float64 = component_probability * error_j
    p11::Float64 = component_probability^2 * both_errors
    p10::Float64 = p1_i - p11
    p01::Float64 = p1_j - p11
    p00::Float64 = 1.0 - p1_i - p1_j + p11
    table::NamedTuple{(:p00, :p01, :p10, :p11), NTuple{4, Float64}} = (p00 = p00, p01 = p01, p10 = p10, p11 = p11)
    return table
end

function get_cer_single_qubit_marginals(
    model::BallisticErrorModel;
    component_probability::Float64 = UNIFORM_PAULI_COMPONENT_PROBABILITY
)::Vector{Float64}
    """
    The single-qubit CER marginals P(z_k = 1), k = 1..nqubits, of the decoded
    error type: `component_probability` × P(E_k = 1). These are the "k : rate"
    lines of a CER file.
    """
    if component_probability < 0.0 || component_probability > 1.0
        throw(ArgumentError("get_cer_single_qubit_marginals: component_probability = $(component_probability) is not in [0, 1]."))
    end
    marginals::Vector{Float64} = component_probability .* single_qubit_error_probabilities(model)
    return marginals
end

function get_cer_two_qubit_marginals(
    model::BallisticErrorModel;
    pairs::AbstractMatrix{<:Integer} = model.correlations,
    component_probability::Float64 = UNIFORM_PAULI_COMPONENT_PROBABILITY
)::Vector{Float64}
    """
    The two-qubit CER couplings J_ij = ln[p11 p00 / (p10 p01)] of the decoded error
    type, one per row (i, j) of `pairs` — the "(i, j) : J" lines of a CER file.
    `pairs` defaults to the model's own edges; any pair list works (a code's
    within-check pairs, say), since the table has a closed form for every pair:
    J is 0 (up to rounding) for two qubits with no edge and no common neighbour.
    """
    if size(pairs, 2) != 2
        throw(ArgumentError("get_cer_two_qubit_marginals: pairs must have two columns, got $(size(pairs, 2))."))
    end
    n_pairs::Int = size(pairs, 1)
    couplings::Vector{Float64} = Vector{Float64}(undef, n_pairs)
    for pair in 1:n_pairs
        qubit_i::Int = Int(pairs[pair, 1])
        qubit_j::Int = Int(pairs[pair, 2])
        table::NamedTuple{(:p00, :p01, :p10, :p11), NTuple{4, Float64}} =
            two_qubit_joint_probabilities(model, qubit_i, qubit_j; component_probability = component_probability)
        couplings[pair] = coupling_from_joint_probabilities(table.p00, table.p01, table.p10, table.p11)
    end
    return couplings
end

# -----------------------------------------------------------------------------
# Pauli vector → binary components (the training files hold the Z component)
# -----------------------------------------------------------------------------

function separate_error_components(error::Vector{Int})::Tuple{Vector{Int}, Vector{Int}}
    """
    Separate a combined Pauli error vector into its X and Z components.
    """
    error_X::Vector{Int} = [(pauli == PAULI_Y || pauli == PAULI_X) ? 1 : 0 for pauli in error]
    error_Z::Vector{Int} = [(pauli == PAULI_Y || pauli == PAULI_Z) ? 1 : 0 for pauli in error]
    return (error_X, error_Z)
end
