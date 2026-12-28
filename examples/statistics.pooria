# Statistics on seeded synthetic data: summary, correlation and a line fit.
use ND.
use Random.
use Stats.

let rng as Rng be Random.seed(2024).
let x as NDArray be Random.uniform(rng, 0.0, 10.0, [500]).
let noise as NDArray be Random.normal(rng, 0.0, 2.0, [500]).
let y as NDArray be ND.add(ND.add_scalar(ND.mul_scalar(x, 3.0), 1.0), noise).

print(Stats.describe(y)).
print(Stats.linear_fit(x, y)).
print("Correlation matrix:").
let pair as NDArray be ND.transpose(ND.stack([x, y])).
print(Stats.corr(pair).h).
