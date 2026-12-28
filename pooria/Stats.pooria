# Statistics on NDArrays. Sample statistics use ddof = 1.
use ND.
use Linalg.
use Math.
use Collections.

type Summary { count as Int, mean as Num, std as Num, min as Num, q25 as Num, median as Num, q75 as Num, max as Num }
type Fit { slope as Num, intercept as Num, r2 as Num }

function variance(a as NDArray) as Num
  return ND.item(ND.reduce("var", ND.flatten(a), 0, 1, false)).
end
function std(a as NDArray) as Num
  return Math.sqrt(variance(a)).
end
# Summary of the non-NaN values.
function describe(a as NDArray) as Summary
  let flat as NDArray be ND.flatten(a).
  let v as NDArray be ND.mask(flat, ND.logical_not(ND.isnan(flat))).
  if ND.size(v) == 0 then
    raise "describe needs at least one value".
  end
  return Summary { count: ND.size(v), mean: ND.mean(v), std: std(v), min: ND.min(v), q25: ND.quantile(v, 0.25), median: ND.median(v), q75: ND.quantile(v, 0.75), max: ND.max(v) }.
end
function zscore(a as NDArray) as NDArray
  let centred as NDArray be ND.add_scalar(a, 0.0 - ND.mean(a)).
  return ND.div(centred, ND.scalar(std(a))).
end
# Covariance matrix of a 2-D array whose columns are variables.
function cov(data as NDArray) as NDArray
  let shape as List[Int] be ND.shape(data).
  if len(shape) != 2 or shape[0] < 2 then
    raise "cov needs a 2-D array with at least two rows".
  end
  let centred as NDArray be ND.sub(data, ND.mean_axis(data, 0)).
  let product as NDArray be Linalg.matmul(ND.transpose(centred), centred).
  let rows as Num be shape[0] - 1.
  return ND.mul_scalar(product, 1.0 / rows).
end
# Pearson correlation matrix of the columns. Constant columns give NaN.
function corr(data as NDArray) as NDArray
  let c as NDArray be cov(data).
  let n as Int be ND.shape(c)[0].
  let scale as List[Num] be [].
  for i from 0 to n - 1 do
    Collections.push(scale, Math.sqrt(ND.num_at(c, [i, i]))).
  end
  let s as NDArray be ND.array(scale).
  return ND.div(c, ND.mul(ND.reshape(s, [n, 1]), ND.reshape(s, [1, n]))).
end
# Ordinary least squares line y = slope * x + intercept.
function linear_fit(x as NDArray, y as NDArray) as Fit
  if ND.size(x) != ND.size(y) or ND.size(x) < 2 then
    raise "linear_fit needs two equally long arrays of length >= 2".
  end
  let dx as NDArray be ND.add_scalar(x, 0.0 - ND.mean(x)).
  let dy as NDArray be ND.add_scalar(y, 0.0 - ND.mean(y)).
  let sxx as Num be ND.sum(ND.mul(dx, dx)).
  if sxx == 0.0 then
    raise "linear_fit needs x values that are not all equal".
  end
  let sxy as Num be ND.sum(ND.mul(dx, dy)).
  let syy as Num be ND.sum(ND.mul(dy, dy)).
  let slope as Num be sxy / sxx.
  let r2 as Num be 1.0.
  if syy != 0.0 then
    set r2 to sxy * sxy / (sxx * syy).
  end
  return Fit { slope: slope, intercept: ND.mean(y) - slope * ND.mean(x), r2: r2 }.
end
