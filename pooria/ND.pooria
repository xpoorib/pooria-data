# ND: typed multidimensional arrays (dtypes "bool", "i64", "f32", "f64").
#
#   use ND.
#   let a as NDArray be ND.array([[1, 2], [3, 4]]).
#   print(ND.sum(ND.mul(a, a))).
#
# reshape, transpose and slice return views that share memory with the
# source when the layout allows it; copy() always detaches.

use Conversion.
use Collections.

type NDArray { h as Any }

native pd_array(data as Any, dtype as Text) as Any.
native pd_to_list(a as Any) as Any.
native pd_item(a as Any, index as List[Int]) as Any.
native pd_shape(a as Any) as List[Int].
native pd_size(a as Any) as Int.
native pd_dtype(a as Any) as Text.
native pd_full(shape as List[Int], value as Num, dtype as Text) as Any.
native pd_arange(start as Num, stop as Num, step as Num, integral as Bool) as Any.
native pd_linspace(start as Num, stop as Num, count as Int) as Any.
native pd_binary(op as Text, a as Any, b as Any) as Any.
native pd_unary(op as Text, a as Any) as Any.
native pd_where(c as Any, a as Any, b as Any) as Any.
native pd_reduce(op as Text, a as Any, has_axis as Bool, axis as Int, ddof as Int, skipnan as Bool) as Any.
native pd_quantile(a as Any, q as Num, has_axis as Bool, axis as Int, skipnan as Bool) as Any.
native pd_scan(op as Text, a as Any, has_axis as Bool, axis as Int) as Any.
native pd_sort(a as Any, axis as Int, indices as Bool) as Any.
native pd_unique(a as Any) as Any.
native pd_histogram(a as Any, edges as Any) as Any.
native pd_reshape(a as Any, shape as List[Int]) as Any.
native pd_transpose(a as Any, perm as List[Int]) as Any.
native pd_slice(a as Any, spec as Text) as Any.
native pd_assign(dst as Any, src as Any) as Void.
native pd_take(a as Any, indices as Any, axis as Int) as Any.
native pd_compress(a as Any, mask as Any) as Any.
native pd_concat(parts as List[Any], axis as Int) as Any.
native pd_astype(a as Any, dtype as Text) as Any.
native pd_build_info() as Text.

function wrap(h as Any) as NDArray
  return NDArray { h: h }.
end

# ---- creation --------------------------------------------------------
function array(data as Any) as NDArray
  return wrap(pd_array(data, "")).
end
function array_as(data as Any, dtype as Text) as NDArray
  return wrap(pd_array(data, dtype)).
end
function scalar(x as Num) as NDArray
  return wrap(pd_array(x, "")).
end
function int_scalar(x as Int) as NDArray
  return wrap(pd_array(x, "")).
end
function zeros(shape as List[Int]) as NDArray
  return wrap(pd_full(shape, 0.0, "f64")).
end
function ones(shape as List[Int]) as NDArray
  return wrap(pd_full(shape, 1.0, "f64")).
end
function full(shape as List[Int], value as Num) as NDArray
  return wrap(pd_full(shape, value, "f64")).
end
function full_as(shape as List[Int], value as Num, dtype as Text) as NDArray
  return wrap(pd_full(shape, value, dtype)).
end
# Half-open integer range [start, stop).
function arange(start as Int, stop as Int) as NDArray
  return wrap(pd_arange(start, stop, 1, true)).
end
function arange_step(start as Num, stop as Num, step as Num) as NDArray
  return wrap(pd_arange(start, stop, step, false)).
end
function linspace(start as Num, stop as Num, count as Int) as NDArray
  return wrap(pd_linspace(start, stop, count)).
end
function eye(n as Int) as NDArray
  let out as NDArray be zeros([n, n]).
  if n > 0 then
    for i from 0 to n - 1 do
      pd_assign(pd_slice(out.h, to_text(i) + "," + to_text(i)), pd_array(1.0, "")).
    end
  end
  return out.
end

# ---- inspection ------------------------------------------------------
function shape(a as NDArray) as List[Int]
  return pd_shape(a.h).
end
function ndim(a as NDArray) as Int
  return len(pd_shape(a.h)).
end
function size(a as NDArray) as Int
  return pd_size(a.h).
end
function dtype(a as NDArray) as Text
  return pd_dtype(a.h).
end
function to_list(a as NDArray) as Any
  return pd_to_list(a.h).
end
# 1-D arrays as a typed list.
function to_nums(a as NDArray) as List[Num]
  let out as List[Num] be [].
  if len(pd_shape(a.h)) != 1 then
    raise "to_nums needs a 1-D array".
  end
  let n as Int be pd_size(a.h).
  if n > 0 then
    for i from 0 to n - 1 do
      Collections.push(out, Conversion.expect_num(pd_item(a.h, [i]))).
    end
  end
  return out.
end
function at(a as NDArray, index as List[Int]) as Any
  return pd_item(a.h, index).
end
function num_at(a as NDArray, index as List[Int]) as Num
  return Conversion.expect_num(pd_item(a.h, index)).
end
function int_at(a as NDArray, index as List[Int]) as Int
  return Conversion.expect_int(pd_item(a.h, index)).
end
# The single element of a size-1 array.
function item(a as NDArray) as Num
  return Conversion.expect_num(pd_item(a.h, [])).
end
function build_info() as Text
  return pd_build_info().
end

# ---- shape and selection --------------------------------------------
function reshape(a as NDArray, shape as List[Int]) as NDArray
  return wrap(pd_reshape(a.h, shape)).
end
function flatten(a as NDArray) as NDArray
  return wrap(pd_reshape(a.h, [-1])).
end
function transpose(a as NDArray) as NDArray
  let none as List[Int] be [].
  return wrap(pd_transpose(a.h, none)).
end
function permute(a as NDArray, axes as List[Int]) as NDArray
  return wrap(pd_transpose(a.h, axes)).
end
# NumPy basic indexing as text, e.g. slice(a, "1:, ::-1") or "0, ...".
function slice(a as NDArray, spec as Text) as NDArray
  return wrap(pd_slice(a.h, spec)).
end
function copy(a as NDArray) as NDArray
  return wrap(pd_astype(a.h, pd_dtype(a.h))).
end
function astype(a as NDArray, dtype as Text) as NDArray
  return wrap(pd_astype(a.h, dtype)).
end
# Broadcasting write into a (or into a view of it).
function assign(target as NDArray, value as NDArray) as Void
  pd_assign(target.h, value.h).
end
function put(a as NDArray, spec as Text, value as Num) as Void
  pd_assign(pd_slice(a.h, spec), pd_array(value, "")).
end
function take(a as NDArray, indices as NDArray, axis as Int) as NDArray
  return wrap(pd_take(a.h, indices.h, axis)).
end
function mask(a as NDArray, keep as NDArray) as NDArray
  return wrap(pd_compress(a.h, keep.h)).
end
function concat(parts as List[NDArray], axis as Int) as NDArray
  let handles as List[Any] be [].
  for p in parts do
    Collections.push(handles, p.h).
  end
  return wrap(pd_concat(handles, axis)).
end
# Join arrays of equal shape along a new leading axis.
function stack(parts as List[NDArray]) as NDArray
  let rows as List[NDArray] be [].
  for p in parts do
    let shape as List[Int] be [1].
    for n in pd_shape(p.h) do
      Collections.push(shape, n).
    end
    Collections.push(rows, reshape(p, shape)).
  end
  return concat(rows, 0).
end

# ---- elementwise (all binary operations broadcast) --------------------
function add(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("add", a.h, b.h)).
end
function sub(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("sub", a.h, b.h)).
end
function mul(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("mul", a.h, b.h)).
end
function div(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("div", a.h, b.h)).
end
# Sign follows the dividend, like POORIA's % operator.
function mod(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("mod", a.h, b.h)).
end
function pow(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("pow", a.h, b.h)).
end
function atan2(y as NDArray, x as NDArray) as NDArray
  return wrap(pd_binary("atan2", y.h, x.h)).
end
function minimum(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("min", a.h, b.h)).
end
function maximum(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("max", a.h, b.h)).
end
function add_scalar(a as NDArray, x as Num) as NDArray
  return wrap(pd_binary("add", a.h, pd_array(x, ""))).
end
function mul_scalar(a as NDArray, x as Num) as NDArray
  return wrap(pd_binary("mul", a.h, pd_array(x, ""))).
end
function eq(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("eq", a.h, b.h)).
end
function ne(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("ne", a.h, b.h)).
end
function lt(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("lt", a.h, b.h)).
end
function le(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("le", a.h, b.h)).
end
function gt(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("gt", a.h, b.h)).
end
function ge(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("ge", a.h, b.h)).
end
function logical_and(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("and", a.h, b.h)).
end
function logical_or(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("or", a.h, b.h)).
end
function logical_xor(a as NDArray, b as NDArray) as NDArray
  return wrap(pd_binary("xor", a.h, b.h)).
end
function logical_not(a as NDArray) as NDArray
  return wrap(pd_unary("not", a.h)).
end
# condition ? a : b, elementwise with broadcasting.
function where(condition as NDArray, a as NDArray, b as NDArray) as NDArray
  return wrap(pd_where(condition.h, a.h, b.h)).
end
# name is one of: neg abs sign sqrt exp log log2 log10 sin cos tan floor
# ceil round (half to even) isnan isfinite not
function apply(name as Text, a as NDArray) as NDArray
  return wrap(pd_unary(name, a.h)).
end
function neg(a as NDArray) as NDArray
  return wrap(pd_unary("neg", a.h)).
end
function abs(a as NDArray) as NDArray
  return wrap(pd_unary("abs", a.h)).
end
function sqrt(a as NDArray) as NDArray
  return wrap(pd_unary("sqrt", a.h)).
end
function exp(a as NDArray) as NDArray
  return wrap(pd_unary("exp", a.h)).
end
function log(a as NDArray) as NDArray
  return wrap(pd_unary("log", a.h)).
end
function sin(a as NDArray) as NDArray
  return wrap(pd_unary("sin", a.h)).
end
function cos(a as NDArray) as NDArray
  return wrap(pd_unary("cos", a.h)).
end
function isnan(a as NDArray) as NDArray
  return wrap(pd_unary("isnan", a.h)).
end

# ---- reductions --------------------------------------------------------
# reduce() takes: sum prod min max mean var std argmin argmax any all count.
function reduce(name as Text, a as NDArray, axis as Int, ddof as Int, skipnan as Bool) as NDArray
  return wrap(pd_reduce(name, a.h, true, axis, ddof, skipnan)).
end
function reduce_all(name as Text, a as NDArray, ddof as Int, skipnan as Bool) as Any
  return pd_item(pd_reduce(name, a.h, false, 0, ddof, skipnan), []).
end
function sum(a as NDArray) as Num
  return Conversion.expect_num(reduce_all("sum", a, 0, false)).
end
function prod(a as NDArray) as Num
  return Conversion.expect_num(reduce_all("prod", a, 0, false)).
end
function min(a as NDArray) as Num
  return Conversion.expect_num(reduce_all("min", a, 0, false)).
end
function max(a as NDArray) as Num
  return Conversion.expect_num(reduce_all("max", a, 0, false)).
end
function mean(a as NDArray) as Num
  return Conversion.expect_num(reduce_all("mean", a, 0, false)).
end
function argmin(a as NDArray) as Int
  return Conversion.expect_int(reduce_all("argmin", a, 0, false)).
end
function argmax(a as NDArray) as Int
  return Conversion.expect_int(reduce_all("argmax", a, 0, false)).
end
function any(a as NDArray) as Bool
  return Conversion.expect_bool(reduce_all("any", a, 0, false)).
end
function all(a as NDArray) as Bool
  return Conversion.expect_bool(reduce_all("all", a, 0, false)).
end
function sum_axis(a as NDArray, axis as Int) as NDArray
  return reduce("sum", a, axis, 0, false).
end
function mean_axis(a as NDArray, axis as Int) as NDArray
  return reduce("mean", a, axis, 0, false).
end
function min_axis(a as NDArray, axis as Int) as NDArray
  return reduce("min", a, axis, 0, false).
end
function max_axis(a as NDArray, axis as Int) as NDArray
  return reduce("max", a, axis, 0, false).
end
function cumsum(a as NDArray) as NDArray
  return wrap(pd_scan("cumsum", a.h, false, 0)).
end
function cumprod(a as NDArray) as NDArray
  return wrap(pd_scan("cumprod", a.h, false, 0)).
end
function cumsum_axis(a as NDArray, axis as Int) as NDArray
  return wrap(pd_scan("cumsum", a.h, true, axis)).
end

# ---- ordering ----------------------------------------------------------
# Ascending along the last axis; NaN sorts last.
function sort(a as NDArray) as NDArray
  return wrap(pd_sort(a.h, -1, false)).
end
function sort_axis(a as NDArray, axis as Int) as NDArray
  return wrap(pd_sort(a.h, axis, false)).
end
function argsort(a as NDArray) as NDArray
  return wrap(pd_sort(a.h, -1, true)).
end
function unique(a as NDArray) as NDArray
  return wrap(pd_unique(a.h)).
end

# ---- order statistics -------------------------------------------------
# Linear interpolation, as NumPy's default. 0 <= q <= 1.
function quantile(a as NDArray, q as Num) as Num
  return Conversion.expect_num(pd_item(pd_quantile(a.h, q, false, 0, false), [])).
end
function median(a as NDArray) as Num
  return quantile(a, 0.5).
end
function quantile_axis(a as NDArray, q as Num, axis as Int) as NDArray
  return wrap(pd_quantile(a.h, q, true, axis, false)).
end
# Counts per bin; edges must increase. The last bin includes its right edge.
function histogram(a as NDArray, edges as NDArray) as NDArray
  return wrap(pd_histogram(a.h, edges.h)).
end
