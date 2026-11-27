function load_trained_weights(weights_filename::String)::Dict{String, Any}
    """
    Read a weights file written by `save_trained_neuralbp_model`: the three weight
    vectors that specify the forward pass (weights_c2v_v2c, weights_llrs,
    weights_c2v_readout, each a vectorised weight matrix), the enriched node's
    coupling scale α and its logit (the trained parameter), and the check-node
    rule and enriched table the weights were trained under.
    """
    weights_data::AbstractDict = open(JSON.parse, weights_filename, "r")
    formatted_weights::Dict{String, Any} = Dict{String, Any}(
        "weights_c2v_v2c" => Float32.(weights_data["weights_c2v_v2c"]),
        "weights_llrs" => Float32.(weights_data["weights_llrs"]),
        "weights_c2v_readout" => Float32.(weights_data["weights_c2v_readout"]),
        "coupling_scale" => Float32.(weights_data["coupling_scale"]),
        "coupling_logit" => Float32.(weights_data["coupling_logit"]),
        "check_node" => String(weights_data["check_node"]),
        "enriched_table" => String(weights_data["enriched_table"]),
    )
    return formatted_weights
end