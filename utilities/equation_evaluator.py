import numpy as np

def sample_noise(noise_spec):
    """
    Computes value for the noise variables.

    Args:
        nosie_spec: Object with noise dist and other values relevant to the distribution.

    Returns:
        caluculated noise value
    """
    
    dist = noise_spec["distribution"]
    if dist == "normal":
        return np.random.normal(noise_spec["mean"], noise_spec["std"])
    elif dist == "uniform":
        return np.random.uniform(noise_spec["low"], noise_spec["high"])
    elif dist == "constant":
        return noise_spec["value"]
    else:
        raise ValueError(f"Unsupported distribution: {dist}")

def evaluate_structural_equations(variables, noise, interventions, triggered_interactions=None):
    """
    Evaluates the structural equations of the SCM given the noise and interventions, and returns the values of all variables in the context.
    
    Arguments:
        - variables: A dictionary where keys are variable names and values are dictionaries containing variable attributes, including the structural equation under the key "equation".
        - noise: A dictionary where keys are noise variable names and values are their sampled values.
        - interventions: A dictionary where keys are variable names that are intervened upon (in the form "do_variable_name") and values are the intervened values.
        - triggered_interactions: An optional list of variable names corresponding to local SCM variables that the agent has interacted with in the current step. 
        If provided, the effects of these interactions will be applied after evaluating the structural equations and before applying interventions.
    
    Returns:
        - A dictionary where keys are variable names and values are their evaluated values after applying the structural equations, interactions, and interventions.
    
    """
    context = {}

    # Step 1: Load noise variables into context
    for noise_var, noise_val in noise.items():
        context[noise_var] = noise_val
        
    # Step 2: Load interventions into context
    for intv_var, intv_value in interventions.items():
        context[intv_var] = intv_value

    # Step 3: Evaluate each variable
    for var_name, var_info in variables.items():
        eq = var_info["equation"]
        
        try:
            context[var_name] = eval(eq, {"np": np}, context)
        except Exception as e:
            raise ValueError(f"Error while evaluating equation ({eq}) of variable {var_name}. Make sure it's resolvable. Error: {e}")
        
        # Step 4: If an interaction is triggered, apply its effect
        if (triggered_interactions is not None and 
            var_name in triggered_interactions
        ):
            # If a var interaction is triggered more than once, apply the effect multiple times
            for i in range(triggered_interactions.count(var_name)):
                interaction_effect = var_info["interaction"]["effect"]
                try:
                    context[var_name] = eval(interaction_effect, {"np": np}, context)
                except Exception as e:
                    raise ValueError(f"Error while evaluating interaction effect ({interaction_effect}) of variable {var_name}. Make sure it's resolvable. Error: {e}")
        
        # Step 5: Re-evaluate based on intervention
        intv_key = "do_" + var_name
        if intv_key in context and context[intv_key] is not None:
            # print(f"{var_name} old value: {context[var_name]}")
            context[var_name] = context[intv_key]
            # print(f"{var_name} new value: {context[var_name]}")
            
    
    return context
