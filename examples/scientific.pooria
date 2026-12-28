# Scientific computing: linear systems, quadrature, ODEs and root finding.
use ND.
use Linalg.
use Integrate.
use Optimize.
use Math.

let a as NDArray be ND.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]).
let b as NDArray be ND.array([1.0, 2.0, 3.0]).
print("Solution of Ax = b:").
print(Linalg.solve(a, b).h).

function gaussian(x as Num) as Num
  return Math.exp(0.0 - x * x).
end
print("Integral of exp(-x^2) over [-6, 6]: " + to_text(Integrate.quad(gaussian, -6.0, 6.0, 0.0000000001))).

function decay(t as Num, y as Num) as Num
  return -0.5 * y.
end
let path as NDArray be Integrate.rk4(decay, 1.0, 0.0, 4.0, 40).
print("y(4) by RK4: " + to_text(ND.num_at(path, [40])) + ", exact: " + to_text(Math.exp(-2.0))).

function fixed_point(x as Num) as Num
  return Math.cos(x) - x.
end
print("Root of cos(x) = x: " + to_text(Optimize.bisect(fixed_point, 0.0, 1.0, 0.000000000001))).
