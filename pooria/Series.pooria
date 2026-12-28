# Series: time series operations on DataFrames. Times are UTC.
use Frame.
use ND.

native pd_df_shift(df as Any, column as Text, periods as Int, name as Text) as Any.
native pd_df_rolling(df as Any, column as Text, window as Int, agg as Text, min_periods as Int) as Any.
native pd_df_resample(df as Any, time as Text, rule as Text, columns as List[Text], aggs as List[Text]) as Any.
native pd_parse_time(text as Text) as Int.
native pd_format_time(millis as Int) as Text.

# Epoch milliseconds from ISO-8601, and back.
function parse_time(text as Text) as Int
  return pd_parse_time(text).
end
function format_time(millis as Int) as Text
  return pd_format_time(millis).
end

# Add column `name` holding `column` shifted by `periods` rows.
function shift(df as DataFrame, column as Text, periods as Int, name as Text) as DataFrame
  return Frame.wrap(pd_df_shift(df.h, column, periods, name)).
end
# x[i] - x[i - periods]; NaN where undefined.
function diff(df as DataFrame, column as Text, periods as Int) as NDArray
  let shifted as DataFrame be shift(df, column, periods, "__shifted").
  return ND.sub(Frame.values(df, column), Frame.values(shifted, "__shifted")).
end
# x[i] / x[i - periods] - 1; missing values are not forward-filled.
function pct_change(df as DataFrame, column as Text, periods as Int) as NDArray
  let shifted as DataFrame be shift(df, column, periods, "__shifted").
  let ratio as NDArray be ND.div(Frame.values(df, column), Frame.values(shifted, "__shifted")).
  return ND.add_scalar(ratio, -1.0).
end
# Trailing window over rows. agg: sum mean min max std var median count.
function rolling(df as DataFrame, column as Text, window as Int, agg as Text) as NDArray
  return ND.wrap(pd_df_rolling(df.h, column, window, agg, window)).
end
function rolling_min_periods(df as DataFrame, column as Text, window as Int, agg as Text, min_periods as Int) as NDArray
  return ND.wrap(pd_df_rolling(df.h, column, window, agg, min_periods)).
end
# Calendar bins: "15min", "1h", "1d", "1w" (Monday), "1mo", "1y". Bins are
# left-closed, labelled by their start, and empty bins are kept.
function resample(df as DataFrame, time as Text, rule as Text, columns as List[Text], aggs as List[Text]) as DataFrame
  return Frame.wrap(pd_df_resample(df.h, time, rule, columns, aggs)).
end
