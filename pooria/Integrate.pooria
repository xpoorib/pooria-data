# Numerical integration. Functions are `function(x as Num) as Num`.
use ND.
use Math.
use Collections.
use Conversion.

function call(f as Func, x as Num) as Num
  let y as Num be Conversion.expect_num(f(x)).
  if y - y != 0.0 then
    raise "integrand is not finite at x = " + to_text(x).
  end
  return y.
end

# Trapezoidal rule over samples y taken at x.
function trapezoid(y as NDArray, x as NDArray) as Num
  let n as Int be ND.size(y).
  if ND.ndim(y) != 1 or ND.ndim(x) != 1 or ND.size(x) != n or n < 2 then
    raise "trapezoid needs two equally long 1-D arrays of length >= 2".
  end
  let widths as NDArray be ND.sub(ND.slice(x, "1:"), ND.slice(x, ":-1")).
  let heights as NDArray be ND.add(ND.slice(y, "1:"), ND.slice(y, ":-1")).
  return 0.5 * ND.sum(ND.mul(widths, heights)).
end

# Composite Simpson rule with n (even) equal intervals.
function simpson(f as Func, a as Num, b as Num, n as Int) as Num
  if n < 2 or n % 2 != 0 then
    raise "simpson needs an even number of intervals >= 2".
  end
  let count as Num be n.
  let h as Num be (b - a) / count.
  let total as Num be call(f, a) + call(f, b).
  for i from 1 to n - 1 do
    let k as Num be i.
    let w as Num be 2.0.
    if i % 2 == 1 then
      set w to 4.0.
    end
    set total to total + w * call(f, a + k * h).
  end
  return total * h / 3.0.
end

type Panel { a as Num, b as Num, fa as Num, fm as Num, fb as Num, value as Num, error as Num }

# Simpson on [a, b] refined once, with the Richardson error estimate.
function panel(f as Func, a as Num, b as Num, fa as Num, fm as Num, fb as Num) as Panel
  let m as Num be 0.5 * (a + b).
  let flm as Num be call(f, 0.5 * (a + m)).
  let frm as Num be call(f, 0.5 * (m + b)).
  let whole as Num be (b - a) / 6.0 * (fa + 4.0 * fm + fb).
  let halves as Num be (b - a) / 12.0 * (fa + 4.0 * flm + 2.0 * fm + 4.0 * frm + fb).
  let delta as Num be halves - whole.
  return Panel { a: a, b: b, fa: fa, fm: fm, fb: fb, value: halves + delta / 15.0, error: Math.abs(delta) / 15.0 }.
end

# Globally adaptive Simpson quadrature to an absolute tolerance on a finite
# interval: the panel with the largest error estimate is split until the total
# estimate is within tol. Like any sampling method it can miss very narrow
# features; it starts from 16 panels to make that less likely.
function quad(f as Func, a as Num, b as Num, tol as Num) as Num
  if not (tol > 0.0) then
    raise "quad needs a positive tolerance".
  end
  let panels as List[Panel] be [].
  let width as Num be (b - a) / 16.0.
  for i from 0 to 15 do
    let k as Num be i.
    let lo as Num be a + k * width.
    let hi as Num be lo + width.
    Collections.push(panels, panel(f, lo, hi, call(f, lo), call(f, 0.5 * (lo + hi)), call(f, hi))).
  end
  for round from 0 to 5000 do
    let total as Num be 0.0.
    let error as Num be 0.0.
    let worst as Int be 0.
    for i from 0 to len(panels) - 1 do
      set total to total + panels[i].value.
      set error to error + panels[i].error.
      if panels[i].error > panels[worst].error then
        set worst to i.
      end
    end
    if error <= tol then
      return total.
    end
    let p as Panel be panels[worst].
    let m as Num be 0.5 * (p.a + p.b).
    set panels[worst] to panel(f, p.a, m, p.fa, call(f, 0.5 * (p.a + m)), p.fm).
    Collections.push(panels, panel(f, m, p.b, p.fm, call(f, 0.5 * (m + p.b)), p.fb)).
  end
  raise "quad did not converge; split the interval or relax the tolerance".
end

# Classical RK4 for dy/dt = f(t, y), y scalar. Returns steps + 1 values.
function rk4(f as Func, y0 as Num, t0 as Num, t1 as Num, steps as Int) as NDArray
  if steps < 1 then
    raise "rk4 needs at least one step".
  end
  let count as Num be steps.
  let h as Num be (t1 - t0) / count.
  let y as Num be y0.
  let out as List[Num] be [y0].
  for i from 0 to steps - 1 do
    let k as Num be i.
    let t as Num be t0 + k * h.
    let k1 as Num be Conversion.expect_num(f(t, y)).
    let k2 as Num be Conversion.expect_num(f(t + 0.5 * h, y + 0.5 * h * k1)).
    let k3 as Num be Conversion.expect_num(f(t + 0.5 * h, y + 0.5 * h * k2)).
    let k4 as Num be Conversion.expect_num(f(t + h, y + h * k3)).
    set y to y + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4).
    Collections.push(out, y).
  end
  return ND.array(out).
end
