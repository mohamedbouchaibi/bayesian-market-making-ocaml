open Domain

type t = {
  alpha_grid : float array;
  switch_hazard : float;
  low_mass : float array;
  high_mass : float array;
}

let validate_inputs ~prior_high ~alpha_grid ~switch_hazard =
  if Array.length alpha_grid = 0 then invalid_arg "alpha_grid cannot be empty";
  if prior_high < 0.0 || prior_high > 1.0 || Float.is_nan prior_high then
    invalid_arg "prior_high must lie in [0, 1]";
  if switch_hazard < 0.0 || switch_hazard >= 1.0 || Float.is_nan switch_hazard
  then invalid_arg "switch_hazard must lie in [0, 1)";
  Array.iter
    (fun alpha ->
      if alpha < 0.0 || alpha > 1.0 || Float.is_nan alpha then
        invalid_arg "every alpha candidate must lie in [0, 1]")
    alpha_grid

let create ~prior_high ~alpha_grid ~switch_hazard =
  validate_inputs ~prior_high ~alpha_grid ~switch_hazard;
  let slots = Array.length alpha_grid in
  let grid_size = float_of_int slots in
  {
    alpha_grid = Array.copy alpha_grid;
    switch_hazard;
    low_mass = Array.make slots ((1.0 -. prior_high) /. grid_size);
    high_mass = Array.make slots (prior_high /. grid_size);
  }

(* Factorized Markov transition on alpha_t while holding the fundamental V fixed.
   Row sums are preserved exactly, so P(V = High) is invariant to transition propagation. *)
let propagate_row ~switch_hazard row =
  let slots = Array.length row in
  if slots <= 1 || switch_hazard = 0.0 then Array.copy row
  else
    let row_sum = Array.fold_left ( +. ) 0.0 row in
    let stay = 1.0 -. switch_hazard in
    let jump = switch_hazard /. float_of_int (slots - 1) in
    Array.init slots (fun slot ->
        let current = row.(slot) in
        (stay *. current) +. (jump *. (row_sum -. current)))

let predictive_masses filter =
  let pred_low = propagate_row ~switch_hazard:filter.switch_hazard filter.low_mass in
  let pred_high =
    propagate_row ~switch_hazard:filter.switch_hazard filter.high_mass
  in
  (pred_low, pred_high)

let update filter side =
  let pred_low, pred_high = predictive_masses filter in
  let slots = Array.length filter.alpha_grid in
  let next_low = Array.make slots 0.0 in
  let next_high = Array.make slots 0.0 in
  let evidence = ref 0.0 in
  for alpha_slot = 0 to slots - 1 do
    let alpha = filter.alpha_grid.(alpha_slot) in
    let low_weight =
      pred_low.(alpha_slot)
      *. Binary_model.side_likelihood ~alpha ~fundamental:Low side
    in
    let high_weight =
      pred_high.(alpha_slot)
      *. Binary_model.side_likelihood ~alpha ~fundamental:High side
    in
    next_low.(alpha_slot) <- low_weight;
    next_high.(alpha_slot) <- high_weight;
    evidence := !evidence +. low_weight +. high_weight
  done;
  if !evidence <= 0.0 then invalid_arg "hmm posterior has zero evidence";
  for alpha_slot = 0 to slots - 1 do
    next_low.(alpha_slot) <- next_low.(alpha_slot) /. !evidence;
    next_high.(alpha_slot) <- next_high.(alpha_slot) /. !evidence
  done;
  { filter with low_mass = next_low; high_mass = next_high }

let total_mass filter =
  Array.fold_left ( +. ) 0.0 filter.low_mass
  +. Array.fold_left ( +. ) 0.0 filter.high_mass

let posterior_high filter = Array.fold_left ( +. ) 0.0 filter.high_mass
let switch_hazard filter = filter.switch_hazard

let mean_alpha filter =
  let estimate = ref 0.0 in
  for alpha_slot = 0 to Array.length filter.alpha_grid - 1 do
    let state_mass =
      filter.low_mass.(alpha_slot) +. filter.high_mass.(alpha_slot)
    in
    estimate := !estimate +. (filter.alpha_grid.(alpha_slot) *. state_mass)
  done;
  !estimate

let side_conditioned_value market filter side =
  let pred_low, pred_high = predictive_masses filter in
  let weighted_value = ref 0.0 in
  let side_evidence = ref 0.0 in
  for alpha_slot = 0 to Array.length filter.alpha_grid - 1 do
    let alpha = filter.alpha_grid.(alpha_slot) in
    let low_evidence =
      pred_low.(alpha_slot)
      *. Binary_model.side_likelihood ~alpha ~fundamental:Low side
    in
    let high_evidence =
      pred_high.(alpha_slot)
      *. Binary_model.side_likelihood ~alpha ~fundamental:High side
    in
    side_evidence := !side_evidence +. low_evidence +. high_evidence;
    weighted_value :=
      !weighted_value
      +. (market.low_value *. low_evidence)
      +. (market.high_value *. high_evidence)
  done;
  if !side_evidence <= 0.0 then invalid_arg "cannot quote an impossible side";
  !weighted_value /. !side_evidence

let quote market filter =
  let bid = side_conditioned_value market filter Sell in
  let ask = side_conditioned_value market filter Buy in
  { bid; ask }
