type t

val create :
  prior_high:float ->
  alpha_grid:float array ->
  switch_hazard:float ->
  t

val update : t -> Domain.side -> t
val posterior_high : t -> float
val mean_alpha : t -> float
val total_mass : t -> float
val switch_hazard : t -> float
val quote : Domain.market -> t -> Domain.quote
