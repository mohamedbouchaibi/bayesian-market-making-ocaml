open Domain
open Order_tape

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

let validate_elasticity elasticity =
  if elasticity < 0.0 || Float.is_nan elasticity then
    invalid_arg "elasticity cannot be negative"

let noise_fill_probability ~elasticity ~distance =
  validate_elasticity elasticity;
  let quote_distance = max 0.0 distance in
  exp (-. elasticity *. quote_distance)

let effective_informed_share ~alpha ~elasticity ~half_spread =
  if alpha < 0.0 || alpha > 1.0 || Float.is_nan alpha then
    invalid_arg "alpha must lie in [0, 1]";
  let noise_prob = noise_fill_probability ~elasticity ~distance:half_spread in
  let total_rate = alpha +. ((1.0 -. alpha) *. noise_prob) in
  if total_rate <= 0.0 then 0.0 else alpha /. total_rate

let one_trade_expected_pnl ~market ~true_alpha ~assumed_alpha ~elasticity =
  validate_elasticity elasticity;
  if true_alpha < 0.0 || true_alpha > 1.0 || Float.is_nan true_alpha then
    invalid_arg "true_alpha must lie in [0, 1]";
  if assumed_alpha < 0.0 || assumed_alpha > 1.0 || Float.is_nan assumed_alpha
  then invalid_arg "assumed_alpha must lie in [0, 1]";
  let half_range = 0.5 *. (market.high_value -. market.low_value) in
  let half_spread = half_range *. assumed_alpha in
  let noise_prob = noise_fill_probability ~elasticity ~distance:half_spread in
  let informed_trades = if assumed_alpha < 1.0 then 1.0 else 0.0 in
  half_range
  *. (((1.0 -. true_alpha) *. assumed_alpha *. noise_prob)
     -. (true_alpha *. informed_trades *. (1.0 -. assumed_alpha)))

let run ~rng ~market ~tape ~starting_strategy ~elasticity =
  validate_elasticity elasticity;
  let terminal_value = Domain.value_of_fundamental market tape.fundamental in
  let live_account = ref Information_sim.empty_account in
  let active_strategy = ref starting_strategy in
  let squared_error_pile = ref 0.0 in
  let informed_flow_pnl = ref 0.0 in
  let noise_flow_pnl = ref 0.0 in
  let spread_total = ref 0.0 in
  let max_abs_inventory = ref 0 in
  let informed_fill_count = ref 0 in
  let noise_fill_count = ref 0 in

  Array.iter
    (fun arrival ->
      let belief_before = Strategy.belief_high !active_strategy in
      let fair_before = Binary_model.fair_value market belief_before in
      let live_quote = Strategy.quote market !active_strategy in
      squared_error_pile :=
        !squared_error_pile +. ((fair_before -. terminal_value) ** 2.0);
      spread_total := !spread_total +. (live_quote.ask -. live_quote.bid);

      let executes =
        match arrival.trader_kind with
        | Informed -> (
            match arrival.side with
            | Buy -> live_quote.ask < terminal_value
            | Sell -> live_quote.bid > terminal_value)
        | Noise ->
            let distance =
              match arrival.side with
              | Buy -> live_quote.ask -. fair_before
              | Sell -> fair_before -. live_quote.bid
            in
            if elasticity = 0.0 then true
            else
              let prob = noise_fill_probability ~elasticity ~distance in
              Random_tools.bernoulli rng prob
      in

      if executes then (
        let per_trade_pnl =
          Information_sim.economic_trade_pnl ~terminal_value
            ~customer_side:arrival.side live_quote
        in
        (match arrival.trader_kind with
        | Informed ->
            incr informed_fill_count;
            informed_flow_pnl := !informed_flow_pnl +. per_trade_pnl
        | Noise ->
            incr noise_fill_count;
            noise_flow_pnl := !noise_flow_pnl +. per_trade_pnl);
        let account_after_fill =
          Information_sim.execute_fill !live_account
            ~customer_side:arrival.side live_quote
        in
        live_account := account_after_fill;
        active_strategy := Strategy.observe !active_strategy arrival.side;
        max_abs_inventory :=
          max !max_abs_inventory (abs account_after_fill.inventory_units)))
    tape.arrivals;

  let arrival_count = Array.length tape.arrivals in
  let fill_count = !informed_fill_count + !noise_fill_count in
  let fair_value_rmse =
    if arrival_count = 0 then 0.0
    else sqrt (!squared_error_pile /. float_of_int arrival_count)
  in
  let mean_quoted_spread =
    if arrival_count = 0 then 0.0
    else !spread_total /. float_of_int arrival_count
  in
  let fill_rate =
    if arrival_count = 0 then 0.0
    else float_of_int fill_count /. float_of_int arrival_count
  in
  let realized_informed_share =
    if fill_count = 0 then 0.0
    else float_of_int !informed_fill_count /. float_of_int fill_count
  in
  let final_account = !live_account in
  {
    terminal_wealth = Information_sim.settle final_account ~terminal_value;
    final_inventory = final_account.inventory_units;
    max_abs_inventory = !max_abs_inventory;
    fair_value_rmse;
    informed_flow_pnl = !informed_flow_pnl;
    noise_flow_pnl = !noise_flow_pnl;
    mean_quoted_spread;
    fill_count;
    informed_fill_count = !informed_fill_count;
    noise_fill_count = !noise_fill_count;
    fill_rate;
    realized_informed_share;
  }
