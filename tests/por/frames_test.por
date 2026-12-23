use ND.
use Frame.
use Series.

function check(condition as Bool, what as Text) as Void
  if not condition then
    raise "check failed: " + what.
  end
end

let df as DataFrame be Frame.parse_csv("team,day,points\nred,2024-01-01,3\nblue,2024-01-02,\nred,2024-01-03,5\n").
check(Frame.rows(df) == 3, "rows").
check(Frame.types(df)[2] == "int", "type inference").
check(ND.sum(Frame.isna(df, "points")) == 1.0, "missing values").
let totals as DataFrame be Frame.groupby(df, ["team"], ["points"], ["sum"]).
check(ND.sum(Frame.values(totals, "points_sum")) == 8.0, "groupby").
check(Frame.rows(Frame.where(df, "team", "eq", "red")) == 2, "filter").
check(Frame.rows(Series.resample(df, "day", "1d", ["points"], ["sum"])) == 3, "resample").
check(Series.parse_time("1970-01-02") == 86400000, "time parsing").
check(Frame.to_csv(Frame.parse_csv(Frame.to_csv(df))) == Frame.to_csv(df), "csv round trip").
