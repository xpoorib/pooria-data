# Spreadsheet analysis: clean, derive, group, join and resample a CSV.
# Run from the repository root: bin/por-data run examples/spreadsheet.por
use Frame.
use Series.
use ND.

let sales as DataFrame be Frame.to_time(Frame.read_csv("examples/data/sales.csv"), "date").
print("Missing units: " + to_text(ND.sum(Frame.isna(sales, "units")))).
print("Missing prices: " + to_text(ND.sum(Frame.isna(sales, "price")))).
let clean as DataFrame be Frame.dropna(sales, ["units", "price"]).

let revenue as NDArray be ND.mul(Frame.values(clean, "units"), Frame.values(clean, "price")).
let full as DataFrame be Frame.with_column(clean, "revenue", revenue).

let totals as DataFrame be Frame.groupby(full, ["region"], ["revenue", "units"], ["sum", "mean"]).
let named as DataFrame be Frame.merge(totals, Frame.read_csv("examples/data/regions.csv"), ["region"], "left").
print(Frame.sort(named, ["revenue_sum"], [false]).h).

print("Monthly revenue").
print(Series.resample(full, "date", "1mo", ["revenue"], ["sum"]).h).
