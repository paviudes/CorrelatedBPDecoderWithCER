include("test_forward.jl")
include("test_bp_algo.jl")
include("test_bp_utils.jl")
include("test_loss.jl")
include("test_classical_bp.jl")
# Enriched (correlation-adapted) check node. Like test_loss.jl, its @testsets
# run at include time.
include("test_soft_constraints.jl")
# Which samples of the training pool the batches are drawn from. @testsets at
# include time.
include("test_sample_selection.jl")
# The test-time α transfer (coupling_scale_transfer = "alpha_star"). @testsets at
# include time.
include("test_coupling_scale_transfer.jl")
# The ballistic error model (V, A, error_model.json, closed-form CER marginals) and
# the empirical CER estimators. @testsets at include time.
include("test_error_model.jl")
# The hand-written backward pass, one forward rule at a time. @testsets at
# include time; the GPU testset runs on plain Arrays when no backend is present.
include("test_backward_pass.jl")
# The base-loss options and their derivatives, against Enzyme.
include("test_base_loss.jl")
# The hand-written gradient of the training loss, against Enzyme, every mode.
include("test_gradient.jl")

"""
Main test runner for all Neural BP tests.

Available test functions:
- Forward propagation tests: test_forward_propagation()
- BP algorithm tests: test_neural_BP(), test_training_Nachmani_BP()
- BP utilities tests: test_activation_functions(), test_messages_c2v_to_v2c(), test_messages_v2c_c2v(), test_readout()
- Loss function tests: the @testsets in test_loss.jl, run at include time
- Classical BP tests: test_classical_BP()
"""

function run_all_tests()
    """Run all neural BP tests."""
    println("="^60)
    println("Running all Neural BP tests...")
    println("="^60)
    
    # BP algorithm tests
    println("\n--- BP ALGORITHM TESTS ---")
    try
        test_neural_BP()
        println("✓ test_neural_BP passed")
    catch e
        println("✗ test_neural_BP failed: $e")
    end
    
    try
        test_training_Nachmani_BP()
        println("✓ test_training_Nachmani_BP passed")
    catch e
        println("✗ test_training_Nachmani_BP failed: $e")
    end
    
    # BP utilities tests
    println("\n--- BP UTILITIES TESTS ---")
    try
        test_activation_functions()
        println("✓ test_activation_functions passed")
    catch e
        println("✗ test_activation_functions failed: $e")
    end
    
    try
        test_messages_c2v_to_v2c()
        println("✓ test_messages_c2v_to_v2c passed")
    catch e
        println("✗ test_messages_c2v_to_v2c failed: $e")
    end
    
    try
        test_messages_v2c_c2v()
        println("✓ test_messages_v2c_c2v passed")
    catch e
        println("✗ test_messages_v2c_c2v failed: $e")
    end
    
    try
        test_readout()
        println("✓ test_readout passed")
    catch e
        println("✗ test_readout failed: $e")
    end
    
    # Loss function tests: test_loss.jl runs its @testsets at include time
    # (above), so there is nothing to call here.

    # Classical BP tests
    println("\n--- CLASSICAL BP TESTS ---")
    try
        test_classical_BP()
        println("✓ test_classical_BP passed")
    catch e
        println("✗ test_classical_BP failed: $e")
    end
    
    println("\n" * "="^60)
    println("All tests completed!")
    println("="^60)
end

function run_bp_algo_tests()
    """Run BP algorithm tests only."""
    println("Running BP algorithm tests...")
    println("Test if the Neural BP decoder with all weights set to 1.0 produces the same LLRs as the standard BP decoder after K iterations.")
    test_neural_BP()
    println("-"^60)
    println("Test if a trained BP decoder is able to correctly decode single qubit errors")
    test_training_Nachmani_BP()
    println("-"^60)
end

function run_bp_utils_tests()
    """Run BP utilities tests only."""
    println("Running BP utilities tests...")
    #
    println("Test the activation functions used in the BP decoder.")
    test_activation_functions()
    #
    println("-"^60)
    #
    println("Test the messages from check nodes to variable nodes (c2v).")
    test_messages_c2v_to_v2c()
    #
    println("-"^60)
    #
    println("Test the messages from variable nodes to check nodes (v2c).")
    test_messages_v2c_c2v()
    #
    println("-"^60)
    #
    println("Test the readout function that computes the final LLRs for each qubit after K iterations.")
    test_readout()
    #
    println("-"^60)
    #
end

# Uncomment the line below to run all tests when this file is executed
# run_all_tests()