use ND.
use Linalg.
use Random.

function check(condition as Bool, what as Text) as Void
  if not condition then
    raise "check failed: " + what.
  end
end

let a as NDArray be ND.array([[4.0, 1.0], [2.0, 3.0]]).
let b as NDArray be ND.array([1.0, 2.0]).
check(ND.shape(a)[0] == 2, "shape").
check(ND.sum(a) == 10.0, "sum").
check(ND.sum(ND.add(a, b)) == 16.0, "broadcasting").
let x as NDArray be Linalg.solve(a, b).
let residual as NDArray be ND.sub(Linalg.matmul(a, ND.reshape(x, [2, 1])), ND.reshape(b, [2, 1])).
check(ND.max(ND.abs(residual)) < 0.000000000001, "solve").

let first as Rng be Random.seed(42).
let second as Rng be Random.seed(42).
check(ND.all(ND.eq(Random.uniform(first, 0.0, 1.0, [8]), Random.uniform(second, 0.0, 1.0, [8]))), "seeded streams").

# Large integers stay exact through sorting.
let big as NDArray be ND.sort(ND.array([9223372036854775807, -9223372036854775807, 0])).
check(ND.int_at(big, [2]) == 9223372036854775807, "int64 sort").
