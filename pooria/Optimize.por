# Basic root finding and local minimisation. Every solver either converges or
# raises an error; none silently returns an unconverged point.
use Math.
use Collections.
use Conversion.
use Collections.

type Minimum { x as List[Num], value as Num, iterations as Int }

function eval1(f as Func, x as Num) as Num
  return Conversion.expect_num(f(x)).
end

# Root of f in [a, b]; f(a) and f(b) must have opposite signs.
function bisect(f as Func, a as Num, b as Num, tol as Num) as Num
  let lo as Num be a.
  let hi as Num be b.
  let flo as Num be eval1(f, lo).
  let fhi as Num be eval1(f, hi).
  if flo == 0.0 then
    return lo.
  end
  if fhi == 0.0 then
    return hi.
  end
  if not (flo * fhi < 0.0) then
    raise "bisect needs a sign change between the end points".
  end
  for i from 1 to 200 do
    let mid as Num be 0.5 * (lo + hi).
    let fm as Num be eval1(f, mid).
    if fm == 0.0 or Math.abs(hi - lo) <= 2.0 * tol then
      return mid.
    end
    if flo * fm < 0.0 then
      set hi to mid.
    else
      set lo to mid.
      set flo to fm.
    end
  end
  raise "bisect did not reach the requested tolerance".
end

# Golden-section search for the minimum of a unimodal f on [a, b].
function golden(f as Func, a as Num, b as Num, tol as Num) as Num
  let ratio as Num be (Math.sqrt(5.0) - 1.0) / 2.0.
  let lo as Num be a.
  let hi as Num be b.
  for i from 1 to 200 do
    if Math.abs(hi - lo) <= tol then
      return 0.5 * (lo + hi).
    end
    let c as Num be hi - ratio * (hi - lo).
    let d as Num be lo + ratio * (hi - lo).
    if eval1(f, c) < eval1(f, d) then
      set hi to d.
    else
      set lo to c.
    end
  end
  raise "golden did not reach the requested tolerance".
end

function evaluate(f as Func, x as List[Num]) as Num
  let y as Num be Conversion.expect_num(f(x)).
  if y != y then
    raise "objective returned NaN".
  end
  return y.
end

# base + t * (base - other)
function move(base as List[Num], other as List[Num], t as Num) as List[Num]
  let out as List[Num] be [].
  for i from 0 to len(base) - 1 do
    Collections.push(out, base[i] + t * (base[i] - other[i])).
  end
  return out.
end

# Nelder-Mead simplex. f takes a List[Num]. Converged when both the values and
# the vertices of the simplex agree to within tol. Finds local minima only.
function nelder_mead(f as Func, start as List[Num], tol as Num, max_iterations as Int) as Minimum
  let n as Int be len(start).
  if n == 0 then
    raise "nelder_mead needs a non-empty starting point".
  end
  let points as List[List[Num]] be [start].
  let values as List[Num] be [evaluate(f, start)].
  for i from 0 to n - 1 do
    let p as List[Num] be [].
    for j from 0 to n - 1 do
      let v as Num be start[j].
      if i == j then
        set v to v + 0.05 * Math.abs(v) + 0.1.
      end
      Collections.push(p, v).
    end
    Collections.push(points, p).
    Collections.push(values, evaluate(f, p)).
  end
  for iteration from 1 to max_iterations do
    # insertion sort, best first
    for i from 1 to n do
      let j as Int be i.
      while j > 0 and values[j] < values[j - 1] do
        let tv as Num be values[j].
        set values[j] to values[j - 1].
        set values[j - 1] to tv.
        let tp as List[Num] be points[j].
        set points[j] to points[j - 1].
        set points[j - 1] to tp.
        set j to j - 1.
      end
    end
    let spread as Num be 0.0.
    for i from 1 to n do
      for j from 0 to n - 1 do
        set spread to Math.max(spread, Math.abs(points[i][j] - points[0][j])).
      end
    end
    if spread <= tol and Math.abs(values[n] - values[0]) <= tol then
      return Minimum { x: points[0], value: values[0], iterations: iteration }.
    end
    let centre as List[Num] be [].
    let count as Num be n.
    for j from 0 to n - 1 do
      let s as Num be 0.0.
      for i from 0 to n - 1 do
        set s to s + points[i][j].
      end
      Collections.push(centre, s / count).
    end
    let worst as List[Num] be points[n].
    let reflected as List[Num] be move(centre, worst, 1.0).
    let fr as Num be evaluate(f, reflected).
    let shrink as Bool be false.
    if fr < values[0] then
      let expanded as List[Num] be move(centre, worst, 2.0).
      let fe as Num be evaluate(f, expanded).
      if fe < fr then
        set points[n] to expanded.
        set values[n] to fe.
      else
        set points[n] to reflected.
        set values[n] to fr.
      end
    else if fr < values[n - 1] then
      set points[n] to reflected.
      set values[n] to fr.
    else
      let t as Num be -0.5.
      if fr < values[n] then
        set t to 0.5.
      end
      let contracted as List[Num] be move(centre, worst, t).
      let fc as Num be evaluate(f, contracted).
      if fc < Math.min(fr, values[n]) then
        set points[n] to contracted.
        set values[n] to fc.
      else
        set shrink to true.
      end
    end
    if shrink then
      for i from 1 to n do
        set points[i] to move(points[0], points[i], -0.5).
        set values[i] to evaluate(f, points[i]).
      end
    end
  end
  raise "nelder_mead did not converge; raise max_iterations or tol".
end
