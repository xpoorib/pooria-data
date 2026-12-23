# Chart generation. Writes PNG files into the current directory.
use ND.
use Random.
use Plot.
use Frame.

let x as NDArray be ND.linspace(0.0, 12.0, 200).
Plot.line(x, ND.apply("sin", x), "sin(x)", "line.png").

let rng as Rng be Random.seed(7).
let samples as NDArray be Random.normal(rng, 50.0, 10.0, [2000]).
Plot.histogram(samples, 30, "Normal samples", "histogram.png").

let a as NDArray be Random.uniform(rng, 0.0, 1.0, [150]).
let b as NDArray be ND.add(a, Random.normal(rng, 0.0, 0.1, [150])).
Plot.scatter(a, b, "Noisy linear relation", "scatter.png").

let df as DataFrame be Frame.parse_csv("quarter,revenue\nQ1,120\nQ2,150\nQ3,90\nQ4,180\n").
Plot.bar(["Q1", "Q2", "Q3", "Q4"], Frame.values(df, "revenue"), "Revenue", "bar.png").
print("wrote line.png histogram.png scatter.png bar.png").
