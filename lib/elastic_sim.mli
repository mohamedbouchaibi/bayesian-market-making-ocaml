type episode_summary = {
  terminal_wealth : float;
  final_inventory : int;
  max_abs_inventory : int;
  fair_value_rmse : float;
  informed_flow_pnl : float;
  noise_flow_pnl : float;
  mean_quoted_spread : float;
  fill_count : int;
  informed_fill_count : int;
  noise_fill_count : int;
  fill_rate : float;
  realized_informed_share : float;
}

val noise_fill_probability : elasticity:float -> distance:float -> float

val effective_informed_share :
  alpha:float -> elasticity:float -> half_spread:float -> float

val one_trade_expected_pnl :
  market:Domain.market ->
  true_alpha:float ->
  assumed_alpha:float ->
  elasticity:float ->
  float

val run :
  rng:Random.State.t ->
  market:Domain.market ->
  tape:Order_tape.t ->
  starting_strategy:Strategy.t ->
  elasticity:float ->
  episode_summary
