using JSON
using LinearAlgebra

mutable struct BPSettings
    """
    Settings for the Belief Propagation algorithm.
    """
    algo::String # "SumProduct" or "MinSum"
    n_iterations_of_BP::Int
    rounds_per_BP::Int
    llr_convergence_threshold::Float64
    llr_confidence_threshold::Float64
    weight_soft_constraint::Float64
    current_iteration::Int
    converged::Bool
    error::Vector{Int}
    syndrome::Vector{Int}
    initial_probabilities::Vector{Float64}
    final_probabilities::Vector{Float64}
    recovery_hard_decision::Vector{Int}
    verbose::Bool
    runtime::Float64
    is_decoder_failure::Bool
    function BPSettings(algo::String, n_iterations_of_BP::Int, rounds_per_BP::Int, llr_convergence_threshold::Float64=1e-6, llr_confidence_threshold::Float64=2.0, weight_soft_constraint::Float64=0.5, current_iteration::Int=0, converged::Bool=false, error::Vector{Int}=zeros(Int, 0), syndrome::Vector{Int}=zeros(Int, 0), initial_probabilities::Vector{Float64}=zeros(Float64, 0), final_probabilities::Vector{Float64}=zeros(Float64, 0), verbose::Bool=false, runtime::Float64=0.0, is_decoder_failure::Bool=false)
        if !(algo in ("SumProduct", "MinSum"))
            throw(ArgumentError("Algorithm must be either 'SumProduct' or 'MinSum'."))
        end
        recovery_hard_decision = get_recovery_using_hard_decision(compute_llrs_from_probabilities(final_probabilities); confidence=0.0)
        new(algo, n_iterations_of_BP, rounds_per_BP, llr_convergence_threshold, llr_confidence_threshold, weight_soft_constraint, current_iteration, converged, error, syndrome, initial_probabilities, final_probabilities, recovery_hard_decision, verbose, runtime, is_decoder_failure)
    end
end

function save_bp_settings(bpset::BPSettings, filename::String)
    """
    Save the BPSettings to a JSON file.
    """
    bpset_dict = Dict(
        "algo" => bpset.algo,
        "n_iterations_of_BP" => bpset.n_iterations_of_BP,
        "rounds_per_BP" => bpset.rounds_per_BP,
        "llr_convergence_threshold" => bpset.llr_convergence_threshold,
        "llr_confidence_threshold" => bpset.llr_confidence_threshold,
        "weight_soft_constraint" => bpset.weight_soft_constraint,
        "current_iteration" => bpset.current_iteration,
        "converged" => bpset.converged,
        "error" => bpset.error,
        "syndrome" => bpset.syndrome,
        "initial_probabilities" => bpset.initial_probabilities,
        "final_probabilities" => bpset.final_probabilities,
        "recovery_hard_decision" => bpset.recovery_hard_decision,
        "verbose" => bpset.verbose,
        "runtime" => bpset.runtime,
        "is_decoder_failure" => bpset.is_decoder_failure
    )
    open(filename, "w") do io
        JSON.print(io, bpset_dict)
    end
end

function load_bp_settings(filename::String)::BPSettings
    """
    Load the BPSettings from a JSON file.
    """
    bpset_dict = open(filename, "r") do io
        JSON.parse(io)
    end
    return BPSettings(
        bpset_dict["algo"],
        bpset_dict["n_iterations_of_BP"],
        bpset_dict["rounds_per_BP"],
        bpset_dict["llr_convergence_threshold"],
        bpset_dict["llr_confidence_threshold"],
        bpset_dict["weight_soft_constraint"],
        bpset_dict["current_iteration"],
        bpset_dict["converged"],
        bpset_dict["error"],
        bpset_dict["syndrome"],
        bpset_dict["initial_probabilities"],
        bpset_dict["final_probabilities"],
        bpset_dict["verbose"],
        bpset_dict["runtime"],
        bpset_dict["is_decoder_failure"]
    )
end

function get_message_from_check_to_vertex(G::TannerGraph, check::Int, vertex::Int, syndrome_bit::Int, messages_v2c::Matrix{Float64}, algo::String)
	"""
	Compute the message sent from a check node to a variable node in a Tanner graph.
	The check node sends a message to the variable node based on the messages it received from all other connected variable nodes.
	The message indicates the likelihood of the variable node being in a certain state (0 or 1) given the parity-check constraint.
	For Sum-Product:
        m_{c->v} = 2 * atanh(∏_{v' ∈ N(c) - {v}} tanh(m_{v'->c}/2))
    For Min-Sum:
        m_{c->v} = (∏_{v' ∈ N(c) - {v}} sign(m_{v'->c})) * min_{v' ∈ N(c) - {v}} |m_{v'->c}|
	"""

	# Compute the product of the tanh messages from the neighboring variable nodes
	product = 1.0
    minimum_message = Inf
	for incident_vertex in G.check_neighbors[check]
        if (incident_vertex != vertex)
            if (algo == "SumProduct")
		        product *= tanh(messages_v2c[incident_vertex, check] / 2)
            elseif (algo == "MinSum")
                product *= sign(messages_v2c[incident_vertex, check])
                minimum_message = min(minimum_message, abs(messages_v2c[incident_vertex, check]))
            else
                throw(ArgumentError("Unknown algorithm: $algo. Supported algorithms are SumProduct and MinSum."))
            end
        end
	end

	# Compute the message from the check node to the variable node
    if (algo == "SumProduct")
        message = 2 * atanh(product)
    elseif (algo == "MinSum")
        message = product * minimum_message
    end
    if syndrome_bit == 1
        message = -message
    end
	return message
end

function get_message_from_vertex_to_check(G::TannerGraph, vertex::Int, check::Int, initial_llr::Vector{Float64}, messages_c2v::Matrix{Float64}, algo::String)
	"""
	Compute the message sent from a variable node to a check node in a Tanner graph.
	The variable node sends a message to the check node based on the received log-likelihood ratio (LLR) and the messages it received from all other connected check nodes.
	The message indicates the likelihood of the variable node being in a certain state (0 or 1) given the information from the channel and other checks.
	m_{v->c} = LLR(v) + ∑_{c' ∈ N(v) - {c}} m_{c'->v}
    The rule is common to both Sum-Product and Min-Sum algorithms.
	"""
    # Compute the sum of the messages from the neighboring check nodes
	sum_messages = 0.0
	for incident_check in G.vertex_neighbors[vertex]
        if (incident_check != check)
            if (algo == "SumProduct") || (algo == "MinSum")
                sum_messages += messages_c2v[incident_check, vertex]
            else
                throw(ArgumentError("Unknown algorithm: $algo. Supported algorithms are 'SumProduct' and 'MinSum'."))
            end
		end
	end

    # Compute the message from the variable node to the check node
	return initial_llr[vertex] + sum_messages
end

function compute_llrs_from_probabilities(probabilities::Vector{Float64})::Vector{Float64}
    """
    Compute the log-likelihood ratios (LLRs) from the given probabilities.
    The LLR for a bit is defined as:
    LLR = log(P(bit=0) / P(bit=1))
    """
    llrs = zeros(Float64, length(probabilities))
    for i in 1:length(probabilities)
        p0 = probabilities[i]
        p1 = 1.0 - p0
        llrs[i] = log(p0 / p1)
    end
    return llrs
end

function soft_message_from_check_to_vertex(G::TannerGraph, check::Int, vertex::Int, messages_v2c::Matrix{Float64}, weight_soft_constraint::Float64, algo::String)
    """
    Pass a message from a check node representing a soft constraint to a variable node in the Tanner graph.
    The difference between a soft constraint and a hard constraint is that a soft constraint allows for some uncertainty or probability in the satisfaction of the constraint.
    The soft constraint in this case is a two-bit parity-check constraint whose satisfaction enforces correlation between the two bits. This is useful for decoding correlated errors.
    
    Suppose the check is

    f_k = x_i + x_j (mod 2)

    where x_i and x_j are the two variable nodes connected to the check node f_k. The check node f_k enforces that the sum of x_i and x_j is even (0), in other words, x_i and x_j are correlated.

    The message from the check node to a variable node (say x_i) for the soft constraint is:
    1. Sum-Product algorithm:
        m_{f_k -> x_i} = log( (α + (1-α) exp(- m_{v_j -> f_k}) ) / (α exp(- m_{v_j -> f_k}) + (1 - α)) )
        For the sake of numerical stability, we can rewrite this as:
        m_{f_k -> x_i} = 2 atanh (tanh(J) * tanh(m_{v_j -> f_k}/2))
    2. Min-Sum algorithm:
        m_{f_k -> x_i} = log( max(α exp(- m_{v_j -> f_k}) , (1-α) (1 - exp(- m_{v_j -> f_k})) ) / max( α (1-exp(- m_{v_j -> f_k})) , (1 - α) ) )
    For the sake of numerical stability, we can rewrite this as:
        m_{f_k -> x_i} = |m_{v_j -> f_k} + J/2| - |m_{v_j -> f_k} - J/2|

    where
    - m_{v_j -> f_k} is the message from the other variable node (x_j) to the check node (f_k)
    - α is a parameter that controls the strength of the correlation. α = 0 is uncorrelated while α = 1 is fully correlated.
    - J = 1/2 ln(α / (1 - α)).

    where m_{v_j -> f_k} is the message from the other variable node (x_j) to the check node (f_k), and α is a parameter that controls the strength of the correlation. α = 0 is uncorrelated while α = 1 is fully correlated.

    The message from the vertex to the check node remains the same as in the hard constraint case.
    """
    neighbor = setdiff(G.check_neighbors[check], [vertex])[1]  # The other variable node connected to the check node
    ising_coupling = 0.5 * log(weight_soft_constraint / (1 - weight_soft_constraint))

    if (algo == "SumProduct")
        message_llr_from_check_to_vertex = 2 * atanh(tanh(ising_coupling) * tanh(messages_v2c[neighbor, check] / 2))
    elseif (algo == "MinSum")
        message_llr_from_check_to_vertex = abs(messages_v2c[neighbor, check] + ising_coupling / 2) - abs(messages_v2c[neighbor, check] - ising_coupling / 2)
    else
        throw(ArgumentError("Unknown algorithm: $algo. Supported algorithms are SumProduct and MinSum."))
    end
    return message_llr_from_check_to_vertex
end

function bp_round(G::TannerGraph, initial_llrs::Vector{Float64}, syndrome::Vector{Int}, messages_v2c::Matrix{Float64}, weight_soft_constraint::Float64, algo::String)
    """
    Perform one round of belief propagation on the Tanner graph G with the given initial log-likelihood ratios (LLRs).
    """
    # Initialize messages
    # messages_v2c = zeros(Float64, G.nv, G.nc)  # Messages from variable nodes to check nodes
    messages_c2v = zeros(Float64, G.nc, G.nv)  # Messages from check nodes to variable nodes

    # Pass messages from check nodes to variable nodes
    for c in 1:G.nc
        if c < G.soft_constraint_start
            # Hard constraint
            for v in G.check_neighbors[c]
                messages_c2v[c, v] = get_message_from_check_to_vertex(G, c, v, syndrome[c], messages_v2c, algo)
            end
        else
            # Soft constraint
            for v in G.check_neighbors[c]
                messages_c2v[c, v] = soft_message_from_check_to_vertex(G, c, v, messages_v2c, weight_soft_constraint, algo)
            end
        end
    end

    # Pass messages from variable nodes to check nodes
    for v in 1:G.nv
        for c in G.vertex_neighbors[v]
            messages_v2c[v, c] = get_message_from_vertex_to_check(G, v, c, initial_llrs, messages_c2v, algo)
        end
    end

    # Compute the updated LLRs for each variable node
    updated_llrs = zeros(Float64, G.nv)
    for v in 1:G.nv
        sum_messages = sum(messages_c2v[c, v] for c in G.vertex_neighbors[v])
        updated_llrs[v] = initial_llrs[v] + sum_messages
    end

    return (messages_v2c, updated_llrs)
end

function bp_initialize(G::TannerGraph, llrs::Vector{Float64})
    """
    Initialize the belief propagation algorithm by computing the initial log-likelihood ratios (LLRs)
    from the given probabilities and initializing the messages going from the vertices to the checks.
    The messages from the vertices to the checks are initialized to the initial LLRs.
    Note: nothing special is done for soft constraints at this stage; they are handled differently only during passing messages from checks to vertices.
    """
    messages_v2c = zeros(Float64, G.nv, G.nc)
    for v in 1:G.nv
        messages_v2c[v, G.vertex_neighbors[v]] .= llrs[v]
    end
    return messages_v2c
end

function get_recovery_using_hard_decision(llrs::Vector{Float64}; confidence::Float64=0.0)::Vector{Int}
    """
    Get the recovery vector using hard decision based on the log-likelihood ratios (LLRs).
    A bit is decided to be 0 if its LLR is greater than the confidence threshold, and 1 otherwise.
    """
    recovery = [llr >= confidence ? 0 : 1 for llr in llrs]
    return recovery
end

function should_bp_stop(G::TannerGraph, old_llrs::Vector{Float64}, new_llrs::Vector{Float64}, syndrome::Vector{Int}, llr_convergence_threshold::Float64, llr_confidence_threshold::Float64; verbose::Bool=false, io::IO=stdout)::Bool
    """
    Check if the belief propagation algorithm should be stopped.
    We will make a hard decision based on the LLRs and check if the decoded codeword satisfies all parity-check equations. This excludes the soft constraints added to handle correlations.
    If the maximum change in LLRs is below the threshold, we consider the algorithm to have converged.
    """
    stop = true
    # Make a hard decision based on the LLRs
    hard_decision_recovery = get_recovery_using_hard_decision(new_llrs; confidence=0.0)
    # Check if the decoded codeword satisfies all parity-check equations
    for c in 1:G.soft_constraint_start - 1
        parity_check = sum(hard_decision_recovery[v] for v in G.check_neighbors[c]) % 2
        if parity_check != syndrome[c]
            stop = false
            break
        end
    end
    if (stop == true)
        if verbose
            println(io, "Converged based on parity-check satisfaction.")
        end
        # Check if the LLRs have reached the threshold for confidence.
        if get_confident_bits(new_llrs, llr_confidence_threshold) == collect(1:G.nv)
            if verbose
                println(io, "Converged based on LLR confidence: All |LLR| >= ", llr_confidence_threshold)
            end
            stop = true
        else
            stop = false
        end
        # Check for convergence based on LLR changes
        max_change = maximum(abs.(new_llrs .- old_llrs))
        if max_change <= llr_convergence_threshold
            if verbose
                println(io, "Converged based on LLR change: ", max_change, " <= ", llr_convergence_threshold)
            end
            stop = true
        end
    end
    return stop
end

function get_confident_bits(llrs::Vector{Float64}, confidence_threshold::Float64)::Vector{Int}
    """
    Get the indices of bits that have LLRs exceeding the confidence threshold.
    """
    confident_bits = findall(abs.(llrs) .>= confidence_threshold)
    return confident_bits
end

function trim_constraints(H::Matrix{Int}, syndrome::Vector{Int}, soft_constraint_start::Int, confidence_threshold::Float64)::Tuple{Matrix{Int}, Vector{Int}, Vector{Int}, Vector{Float64}}
    """
    Reduce the number of constraints by removing any rows from the parity-check matrix that can be solved explicitly, and the corresponding syndrome bits.
    This is because for such constraints the running of BP is trivial.
    These are:
        1. Rows in H amongst the soft constraints that have exactly one non-zero entry.
            - This means that one of the variables is fixed. So the row can be removed.
        2. Rows in H amongst the hard constraints that have exactly one non-zero entry.
            - This means that the corresponding variable can be directly inferred from the syndrome.
            - Specifically, if H[i, j] = 1 for i ≥ `soft_constraint_start` and all other entries in row i are 0, then the value of variable j can be set to syndrome[i].
            - In other words, we set the LLR of variable j to a very high positive value if syndrome[i] = 0, or a very high negative value if syndrome[i] = 1.
            - After setting this variable, we can remove row i and column j from H, and also remove the corresponding entry from the syndrome.
            - We can also remove any row in the soft constraint part that has a 1 in column j, and update the syndrome accordingly.
        3. We have to run this iteratively until no more such rows exist.
    """
    llrs = Float64[]
    fixed_bits = Int[]
    updated_H = copy(H)
    updated_syndrome = copy(syndrome)
    # counter = 1 # Debugging variable
    # Identify rows with exactly one non-zero entry in the soft constraint part, and set those rows to zero.
    for row in eachindex(updated_H[:, 1])
        if (row >= soft_constraint_start) && (count(!iszero, updated_H[row, :]) == 1)
            updated_H[row, :] .= 0
            updated_syndrome[row] = 0
        end
    end
    # Now we will iteratively find rows in the hard constraint part that have exactly one non-zero entry, and fix the corresponding variable.
    while (n_single_one_rows = count(row -> count(!iszero, row) == 1, eachrow(updated_H[1:soft_constraint_start-1, :]))) > 0
        # Find rows with exactly one non-zero entry
        single_one_rows = findall(row -> count(!iszero, row) == 1, eachrow(updated_H[1:soft_constraint_start-1, :]))
        # We need to fix the corresponding variable based on the syndrome.
        # Get the columns corresponding to these rows that have a single one.
        bits_to_fix = unique([findfirst(x -> x != 0, updated_H[row, :]) for row in single_one_rows])
        
        # println("Iteration $(counter): Found $(length(single_one_rows)) rows with a single one. Bits to fix: ", bits_to_fix)
        # counter += 1 # Debugging variable

        # Add all the bits in `bits_to_fix` to `fixed_bits`
        append!(fixed_bits, bits_to_fix)
        # We will set the LLR of these bits to a very high positive value if syndrome[row] = 0, or a very high negative value if syndrome[row] = 1.
        for (row, bit) in zip(single_one_rows, bits_to_fix)
            if syndrome[row] == 0
                push!(llrs, confidence_threshold)  # Very high positive value
            else
                push!(llrs, -confidence_threshold)  # Very high negative value
            end
            # We have to look for other rows that have a one in this column and update the syndrome accordingly.
            for r in eachindex(updated_H[:, 1])
                if ((updated_H[r, bit] == 1) && (r != row))
                    updated_syndrome[r] = (updated_syndrome[r] + updated_syndrome[row]) % 2
                    # If this row is a soft constraint, we can just set it to zero, since we have fixed the variable.
                    if r >= soft_constraint_start
                        updated_H[r, :] .= 0
                        updated_syndrome[r] = 0
                    end
                end
            end
            # We can set the column to all zeros, since we have fixed the variable.
            # This is equivalent to removing the row and column, but easier to implement.
            # However, any other rows that have a one in this column will now have one less one.
            updated_H[:, bit] .= 0
            # Since the row is now all zeros, we can also set its syndrome to all zero.
            updated_syndrome[row] = 0
        end
    end
    # Finally, we will remove any columns that are all zeros, and the corresponding syndrome bits.
    non_zero_columns = findall(col -> any(x -> x != 0, col), eachcol(updated_H))
    updated_H = updated_H[:, non_zero_columns]
    # We don't need to update the syndrome, since we are not removing any rows.
    return (updated_H, updated_syndrome, fixed_bits, llrs)
end

function run_bp(algo::String, parity_check_matrix::Matrix{Int}, soft_constraint_start::Int, syndrome::Vector{Int}, initial_llrs::Vector{Float64}, max_interations::Int; llr_convergence_threshold::Float64=1e-6, llr_confidence_threshold::Float64=2.0, weight_soft_constraint::Float64=0.5, verbose::Bool=false, io::IO=stdout)::Tuple{Vector{Float64}, Int}
    """
    Run the belief propagation algorithm on the given parity-check matrix and syndrome.
    Returns the final log-likelihood ratios (LLRs) after running BP.
    """
    # Print the number of ones in each row and column of the non-trivial parity-check matrix
    # println("Row weights: ", [count(!iszero, row) for row in eachrow(parity_check_matrix)])
    # println("Column weights: ", [count(!iszero, col) for col in eachcol(parity_check_matrix)])
    # println("Start of soft constraint: ", soft_constraint_start)

    # Remove any rows from the parity-check matrix that have less than 2 ones, and corresponding syndrome bits
    non_trivial_rows = findall(row -> count(!iszero, row) > 0, eachrow(parity_check_matrix))
    n_hard_constraints = count(row -> count(!iszero, row) > 0, eachrow(parity_check_matrix[1:soft_constraint_start-1, :])) # We need to know where the hard constraints end, in the non-trivial parity check matrix.
    # non_zero_rows = findall(row -> any(x -> x != 0, row), eachrow(parity_check_matrix))
    parity_check_matrix_non_trivial = parity_check_matrix[non_trivial_rows, :]
    syndrome_non_trivial = syndrome[non_trivial_rows]

    # Print the number of ones in each row and column of the non-trivial parity-check matrix
    # println("Row weights: ", [count(!iszero, row) for row in eachrow(parity_check_matrix_non_trivial)])
    # println("Column weights: ", [count(!iszero, col) for col in eachcol(parity_check_matrix_non_trivial)])

    if verbose
        println(io, "Running BP on parity-check matrix of size ", size(parity_check_matrix_non_trivial), " with syndrome ", syndrome_non_trivial)
        println(io, "--------------------------------------------------------")
        println(io, "BP Round 0:\nLLRs = ", initial_llrs)
        println(io, "--------------------------------------------------------")
    end
    # Create the Tanner graph from the parity-check matrix
    soft_constraint_start = n_hard_constraints + 1
    G = TannerGraph(parity_check_matrix_non_trivial, soft_constraint_start)
    # Initialize messages
    messages_v2c = bp_initialize(G, initial_llrs)

    current_llrs = copy(initial_llrs)
    current_iteration = 1
    stop = false
    while ((stop == false) && (current_iteration <= max_interations))
        (messages_v2c_updated, new_llrs) = bp_round(G, initial_llrs, syndrome_non_trivial, messages_v2c, weight_soft_constraint, algo)
        #######
        # Temporary patch
        # messages_v2c = bp_initialize(G, new_llrs)
        #######
        if verbose
            println(io, "--------------------------------------------------------")
            println(io, "BP Round $(current_iteration):\nLLRs = ", new_llrs)
            println(io, "--------------------------------------------------------")
        end
        stop = should_bp_stop(G, current_llrs, new_llrs, syndrome, llr_convergence_threshold, llr_confidence_threshold; verbose=verbose, io=io)
        # Update current LLRs for the next iteration
        current_llrs .= new_llrs
        messages_v2c .= messages_v2c_updated
        # Increment the iteration counter
        current_iteration += 1
    end
    return (current_llrs, current_iteration-1)
end

function is_decoder_failure(error::Vector{Int}, recovery::Vector{Int}, logical_operators::Matrix{Int})::Bool
    """
    Check if there is a logical error after applying the recovery to the error.
    A logical error occurs if the combined error (error + recovery) anti-commutes with any of the logical operators.
    """
    residual_error = mod.(error .+ recovery, 2)
    conjugate_components = mod.(logical_operators * residual_error, 2)
    # If any of the conjugate components is 1, there is a logical error
    if any(conjugate_components .== 1)
        return true  # Logical error detected
    end
    return false  # No logical error
end
