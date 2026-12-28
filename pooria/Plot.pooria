# Static PNG charts drawn with POORIA Graphics (software renderer).
# NaN points are skipped and break lines; infinite values are rejected.
use ND.
use Canvas.
use Color.
use Math.
use Collections.

type Chart { canvas as Canvas, x0 as Num, x1 as Num, y0 as Num, y1 as Num, width as Num, height as Num }

native pd_text_strokes(text as Text, x as Num, y as Num, size as Num, align as Int) as List[Num].

# align: 0 left, 1 centre, 2 right. y is the top of the text.
function write(canvas as Canvas, text as Text, x as Num, y as Num, size as Num, color as Int, align as Int) as Void
  let s as List[Num] be pd_text_strokes(text, x, y, size, align).
  let segments as Int be len(s) / 4.
  if segments > 0 then
    for i from 0 to segments - 1 do
      let k as Int be i * 4.
      Canvas.line(canvas, s[k], s[k + 1], s[k + 2], s[k + 3], color, 1.2).
    end
  end
end

function left() as Num
  return 72.0.
end
function top() as Num
  return 40.0.
end

function finite_values(a as NDArray) as List[Num]
  let out as List[Num] be ND.to_nums(ND.flatten(a)).
  for v in out do
    if v == v and v - v != 0.0 then
      raise "cannot plot infinite values".
    end
  end
  return out.
end

function bounds(values as List[Num]) as List[Num]
  let found as Bool be false.
  let lo as Num be 0.0.
  let hi as Num be 0.0.
  for v in values do
    if v == v then
      if not found then
        set lo to v.
        set hi to v.
        set found to true.
      end
      set lo to Math.min(lo, v).
      set hi to Math.max(hi, v).
    end
  end
  if not found then
    raise "nothing to plot: no finite values".
  end
  return [lo, hi].
end

# A 1/2/5 step giving about `count` ticks.
function nice_step(span as Num, count as Num) as Num
  let raw as Num be span / count.
  let magnitude as Num be 1.0.
  while magnitude > raw do
    set magnitude to magnitude / 10.0.
  end
  while magnitude * 10.0 <= raw do
    set magnitude to magnitude * 10.0.
  end
  for m in [1.0, 2.0, 5.0] do
    if m * magnitude >= raw then
      return m * magnitude.
    end
  end
  return 10.0 * magnitude.
end

function label(v as Num, step as Num) as Text
  if Math.abs(v) < step * 0.000001 then
    return "0".
  end
  return to_text(v).
end

function px(c as Chart, x as Num) as Num
  return left() + (x - c.x0) / (c.x1 - c.x0) * c.width.
end
function py(c as Chart, y as Num) as Num
  return top() + c.height - (y - c.y0) / (c.y1 - c.y0) * c.height.
end

function ink() as Int
  return Color.rgb(40, 44, 52).
end
function accent() as Int
  return Color.rgb(37, 99, 235).
end

# Blank chart with title, horizontal gridlines and y labels.
function begin_chart(title as Text, x0 as Num, x1 as Num, y0 as Num, y1 as Num) as Chart
  let lo as Num be y0.
  let hi as Num be y1.
  if lo == hi then
    set lo to lo - 1.0.
    set hi to hi + 1.0.
  end
  let step as Num be nice_step(hi - lo, 5.0).
  let below as Num be Math.floor(lo / step).
  let above as Num be Math.ceil(hi / step).
  let first as Num be below * step.
  let last as Num be above * step.
  let a as Num be x0.
  let b as Num be x1.
  if a == b then
    set a to a - 1.0.
    set b to b + 1.0.
  end
  let canvas as Canvas be Canvas.make(800, 480).
  Canvas.clear(canvas, Color.rgb(255, 255, 255)).
  let c as Chart be Chart { canvas: canvas, x0: a, x1: b, y0: first, y1: last, width: 700.0, height: 390.0 }.
  write(canvas, title, 400.0, 12.0, 16.0, ink(), 1).
  let y as Num be first.
  while y <= last + step * 0.5 do
    Canvas.line(canvas, left(), py(c, y), left() + c.width, py(c, y), Color.rgb(225, 228, 234), 1.0).
    write(canvas, label(y, step), left() - 6.0, py(c, y) - 4.0, 11.0, ink(), 2).
    set y to y + step.
  end
  return c.
end

function x_ticks(c as Chart) as Void
  let step as Num be nice_step(c.x1 - c.x0, 6.0).
  let start as Num be Math.ceil(c.x0 / step).
  let x as Num be start * step.
  while x <= c.x1 + step * 0.000001 do
    write(c.canvas, label(x, step), px(c, x), top() + c.height + 8.0, 11.0, ink(), 1).
    set x to x + step.
  end
end

function finish(c as Chart, path as Text) as Void
  Canvas.line(c.canvas, left(), top() + c.height, left() + c.width, top() + c.height, ink(), 1.0).
  Canvas.line(c.canvas, left(), top(), left(), top() + c.height, ink(), 1.0).
  Canvas.save_image(c.canvas, path).
  Canvas.dispose(c.canvas).
end

function xy_chart(x as NDArray, y as NDArray, title as Text, path as Text, connect as Bool) as Void
  let xs as List[Num] be finite_values(x).
  let ys as List[Num] be finite_values(y).
  if len(xs) != len(ys) then
    raise "x and y must have the same length".
  end
  let xb as List[Num] be bounds(xs).
  let yb as List[Num] be bounds(ys).
  let c as Chart be begin_chart(title, xb[0], xb[1], yb[0], yb[1]).
  x_ticks(c).
  let previous as Bool be false.
  let lx as Num be 0.0.
  let ly as Num be 0.0.
  if len(xs) > 0 then
    for i from 0 to len(xs) - 1 do
      if xs[i] == xs[i] and ys[i] == ys[i] then
        let cx as Num be px(c, xs[i]).
        let cy as Num be py(c, ys[i]).
        if not connect then
          Canvas.circle(c.canvas, cx, cy, 3.0, accent()).
        else if previous then
          Canvas.line(c.canvas, lx, ly, cx, cy, accent(), 2.0).
        end
        set lx to cx.
        set ly to cy.
        set previous to true.
      else
        set previous to false.
      end
    end
  end
  finish(c, path).
end

function line(x as NDArray, y as NDArray, title as Text, path as Text) as Void
  xy_chart(x, y, title, path, true).
end
function scatter(x as NDArray, y as NDArray, title as Text, path as Text) as Void
  xy_chart(x, y, title, path, false).
end

# One bar per label; the axis always includes zero.
function bar(labels as List[Text], values as NDArray, title as Text, path as Text) as Void
  let ys as List[Num] be finite_values(values).
  if len(ys) != len(labels) or len(ys) == 0 then
    raise "bar needs one value per label".
  end
  let b as List[Num] be bounds(ys).
  let count as Num be len(ys).
  let c as Chart be begin_chart(title, 0.0, count, Math.min(0.0, b[0]), Math.max(0.0, b[1])).
  for i from 0 to len(ys) - 1 do
    let k as Num be i.
    if ys[i] == ys[i] and ys[i] != 0.0 then
      let base as Num be py(c, 0.0).
      let tip as Num be py(c, ys[i]).
      Canvas.rect(c.canvas, px(c, k + 0.15), Math.min(base, tip), px(c, k + 0.85) - px(c, k + 0.15), Math.abs(base - tip), accent()).
    end
    write(c.canvas, labels[i], px(c, k + 0.5), top() + c.height + 8.0, 11.0, ink(), 1).
  end
  finish(c, path).
end

# Equal-width bins between the minimum and maximum of the non-NaN values.
function histogram(values as NDArray, bins as Int, title as Text, path as Text) as Void
  if bins < 1 then
    raise "histogram needs at least one bin".
  end
  let all as List[Num] be finite_values(values).
  let b as List[Num] be bounds(all).
  let lo as Num be b[0].
  let hi as Num be b[1].
  if lo == hi then
    set lo to lo - 0.5.
    set hi to hi + 0.5.
  end
  let edges as NDArray be ND.linspace(lo, hi, bins + 1).
  let flat as NDArray be ND.flatten(values).
  let kept as NDArray be ND.mask(flat, ND.logical_not(ND.isnan(flat))).
  let counts as List[Num] be ND.to_nums(ND.astype(ND.histogram(kept, edges), "f64")).
  let peak as List[Num] be bounds(counts).
  let c as Chart be begin_chart(title, lo, hi, 0.0, peak[1]).
  x_ticks(c).
  let parts as Num be bins.
  let width as Num be (hi - lo) / parts.
  for i from 0 to bins - 1 do
    let k as Num be i.
    let x as Num be px(c, lo + k * width).
    if counts[i] > 0.0 then
      Canvas.rect(c.canvas, x + 1.0, py(c, counts[i]), Math.max(1.0, px(c, lo + (k + 1.0) * width) - x - 1.0), py(c, 0.0) - py(c, counts[i]), accent()).
    end
  end
  finish(c, path).
end
