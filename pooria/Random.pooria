# Random: seeded PCG64 generators. A seed reproduces the same stream on
# every platform; `random` matches numpy.random.default_rng(seed).random.
# Not suitable for cryptography.
use ND.

type Rng { h as Any }

native pd_rng(seed as Int) as Any.
native pd_rng_fill(rng as Any, dist as Text, p0 as Num, p1 as Num, shape as List[Int]) as Any.
native pd_rng_integers(rng as Any, low as Int, high as Int, shape as List[Int]) as Any.
native pd_rng_permutation(rng as Any, n as Int) as Any.

function seed(value as Int) as Rng
  return Rng { h: pd_rng(value) }.
end
# Uniform on [0, 1).
function random(rng as Rng, shape as List[Int]) as NDArray
  return ND.wrap(pd_rng_fill(rng.h, "uniform", 0.0, 1.0, shape)).
end
function uniform(rng as Rng, low as Num, high as Num, shape as List[Int]) as NDArray
  return ND.wrap(pd_rng_fill(rng.h, "uniform", low, high, shape)).
end
function normal(rng as Rng, mean as Num, stddev as Num, shape as List[Int]) as NDArray
  return ND.wrap(pd_rng_fill(rng.h, "normal", mean, stddev, shape)).
end
function exponential(rng as Rng, scale as Num, shape as List[Int]) as NDArray
  return ND.wrap(pd_rng_fill(rng.h, "exponential", scale, 0.0, shape)).
end
# Integers on [low, high).
function integers(rng as Rng, low as Int, high as Int, shape as List[Int]) as NDArray
  return ND.wrap(pd_rng_integers(rng.h, low, high, shape)).
end
function permutation(rng as Rng, n as Int) as NDArray
  return ND.wrap(pd_rng_permutation(rng.h, n)).
end
# k draws from the values of a 1-D array.
function choice(rng as Rng, values as NDArray, k as Int, replace as Bool) as NDArray
  let n as Int be ND.size(values).
  if replace then
    return ND.take(values, integers(rng, 0, n, [k]), 0).
  end
  if k > n then
    raise "choice without replacement needs k <= size".
  end
  return ND.take(values, ND.slice(permutation(rng, n), ":" + to_text(k)), 0).
end
