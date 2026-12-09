open Domain

type config = {
  start_mid : float;
  step_count : int;
  volatility : float;
  half_spread : float;
  base_fill : float;
  fill_decay : float;
  inventory_skew : float;
}

type as_config = {
  start_mid : float;
  step_count : int;
  volatility : float;
  base_fill : float;
  fill_decay : float;
  risk_aversion : float;
}

type episode_summary = {
  terminal_wealth : float;
  final_inventory : int;
  max_abs_inventory : int;
  mean_abs_inventory : float;
  fill_count : int;
}

let quote_for_inventory ~mid ~half_spread ~inventory_skew ~inventory_units =
  if half_spread <= 0.0 then invalid_arg "half_spread must be positive";
  let reservation_price =
    mid -. (inventory_skew *. float_of_int inventory_units)
  in
  { bid = reservation_price -. half_spread; ask = reservation_price +. half_spread }

let risk_neutral_half_spread ~fill_decay =
  if fill_decay <= 0.0 || Float.is_nan fill_decay then
    invalid_arg "fill_decay must be positive";
  1.0 /. fill_decay

let avellaneda_stoikov_quote ~mid ~volatility ~fill_decay ~risk_aversion
    ~time_remaining ~inventory_units =
  if volatility < 0.0 || Float.is_nan volatility then
    invalid_arg "volatility cannot be negative";
  if fill_decay <= 0.0 || Float.is_nan fill_decay then
    invalid_arg "fill_decay must be positive";
  if risk_aversion < 0.0 || Float.is_nan risk_aversion then
    invalid_arg "risk_aversion cannot be negative";
  if time_remaining < 0.0 || Float.is_nan time_remaining then
    invalid_arg "time_remaining cannot be negative";
  let variance_remaining = volatility *. volatility *. time_remaining in
  let reservation_price =
    mid -. (float_of_int inventory_units *. risk_aversion *. variance_remaining)
  in
  let liquidity_term =
    if risk_aversion <= 1e-12 then 1.0 /. fill_decay
    else log (1.0 +. (risk_aversion /. fill_decay)) /. risk_aversion
  in
  let half_spread = (0.5 *. risk_aversion *. variance_remaining) +. liquidity_term in
  { bid = reservation_price -. half_spread; ask = reservation_price +. half_spread }

let fill_probability ~base_fill ~fill_decay ~distance =
  if base_fill < 0.0 || base_fill > 1.0 then invalid_arg "base_fill must lie in [0, 1]";
  if fill_decay < 0.0 then invalid_arg "fill_decay cannot be negative";
  let quote_distance = max 0.0 distance in
  min 1.0 (base_fill *. exp (-. fill_decay *. quote_distance))

let run_with_quoter ~rng ~start_mid ~step_count ~volatility ~base_fill ~fill_decay
    ~quote_at =
  if step_count < 0 then invalid_arg "step_count cannot be negative";
  if volatility < 0.0 then invalid_arg "volatility cannot be negative";

  let live_mid = ref start_mid in
  let cash_balance = ref 0.0 in
  let inventory_units = ref 0 in
  let max_abs_inventory = ref 0 in
  let absolute_inventory_total = ref 0.0 in
  let fill_count = ref 0 in

  for market_step = 1 to step_count do
    let live_quote =
      quote_at ~market_step ~mid:!live_mid ~inventory_units:!inventory_units
    in
    let customer_side = if Random_tools.bernoulli rng 0.5 then Buy else Sell in
    let distance =
      match customer_side with
      | Buy -> live_quote.ask -. !live_mid
      | Sell -> !live_mid -. live_quote.bid
    in
    let fill_chance = fill_probability ~base_fill ~fill_decay ~distance in
    let got_filled = Random_tools.bernoulli rng fill_chance in

    if got_filled then (
      incr fill_count;
      match customer_side with
      | Buy ->
          cash_balance := !cash_balance +. live_quote.ask;
          decr inventory_units
      | Sell ->
          cash_balance := !cash_balance -. live_quote.bid;
          incr inventory_units);

    max_abs_inventory := max !max_abs_inventory (abs !inventory_units);
    absolute_inventory_total :=
      !absolute_inventory_total +. float_of_int (abs !inventory_units);
    live_mid := !live_mid +. (volatility *. Random_tools.standard_normal rng)
  done;

  let mean_abs_inventory =
    if step_count = 0 then 0.0
    else !absolute_inventory_total /. float_of_int step_count
  in
  {
    terminal_wealth =
      !cash_balance +. (float_of_int !inventory_units *. !live_mid);
    final_inventory = !inventory_units;
    max_abs_inventory = !max_abs_inventory;
    mean_abs_inventory;
    fill_count = !fill_count;
  }

let run_episode ~rng (config : config) =
  run_with_quoter ~rng ~start_mid:config.start_mid ~step_count:config.step_count
    ~volatility:config.volatility ~base_fill:config.base_fill
    ~fill_decay:config.fill_decay
    ~quote_at:(fun ~market_step:_ ~mid ~inventory_units ->
      quote_for_inventory ~mid ~half_spread:config.half_spread
        ~inventory_skew:config.inventory_skew ~inventory_units)

let run_avellaneda_stoikov_episode ~rng (config : as_config) =
  run_with_quoter ~rng ~start_mid:config.start_mid ~step_count:config.step_count
    ~volatility:config.volatility ~base_fill:config.base_fill
    ~fill_decay:config.fill_decay
    ~quote_at:(fun ~market_step ~mid ~inventory_units ->
      let time_remaining = float_of_int (config.step_count - market_step + 1) in
      avellaneda_stoikov_quote ~mid ~volatility:config.volatility
        ~fill_decay:config.fill_decay ~risk_aversion:config.risk_aversion
        ~time_remaining ~inventory_units)

let cara_certainty_equivalent ~risk_aversion values =
  let n = Array.length values in
  if n = 0 then invalid_arg "cannot compute certainty equivalent of an empty sample";
  if risk_aversion < 0.0 || Float.is_nan risk_aversion then
    invalid_arg "risk_aversion cannot be negative";
  if risk_aversion <= 1e-12 then Stats.mean values
  else
    let max_neg_scaled = ref neg_infinity in
    for i = 0 to n - 1 do
      let scaled = -. risk_aversion *. values.(i) in
      if scaled > !max_neg_scaled then max_neg_scaled := scaled
    done;
    let shifted_sum = ref 0.0 in
    for i = 0 to n - 1 do
      let scaled = -. risk_aversion *. values.(i) in
      shifted_sum := !shifted_sum +. exp (scaled -. !max_neg_scaled)
    done;
    let log_mean_exp =
      !max_neg_scaled +. log (!shifted_sum /. float_of_int n)
    in
    -. log_mean_exp /. risk_aversion
