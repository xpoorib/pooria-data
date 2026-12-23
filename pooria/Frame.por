# Frame: immutable column-oriented DataFrames.
# Column types: num, int, bool, text, time. Missing values are nil.
# Every operation returns a new frame; unchanged columns are shared.
use ND.
use Files.
use Collections.
use Conversion.

type DataFrame { h as Any }

native pd_df_new(names as List[Text], columns as List[Any]) as Any.
native pd_df_rows(df as Any) as Int.
native pd_df_names(df as Any) as List[Text].
native pd_df_types(df as Any) as List[Text].
native pd_df_get(df as Any, row as Int, column as Text) as Any.
native pd_df_column(df as Any, column as Text) as List[Any].
native pd_df_matrix(df as Any, columns as List[Text], vector as Bool) as Any.
native pd_df_select(df as Any, columns as List[Text]) as Any.
native pd_df_rename(df as Any, old as Text, new as Text) as Any.
native pd_df_with(df as Any, name as Text, data as Any) as Any.
native pd_df_to_time(df as Any, column as Text) as Any.
native pd_df_take(df as Any, rows as Any) as Any.
native pd_df_slice(df as Any, start as Int, stop as Int) as Any.
native pd_df_filter(df as Any, mask as Any) as Any.
native pd_df_compare(df as Any, column as Text, op as Text, value as Any) as Any.
native pd_df_isna(df as Any, column as Text) as Any.
native pd_df_dropna(df as Any, columns as List[Text]) as Any.
native pd_df_fillna(df as Any, column as Text, value as Any) as Any.
native pd_df_ffill(df as Any, column as Text, backward as Bool) as Any.
native pd_df_sort(df as Any, columns as List[Text], ascending as List[Bool]) as Any.
native pd_df_groupby(df as Any, keys as List[Text], columns as List[Text], aggs as List[Text]) as Any.
native pd_df_merge(left as Any, right as Any, on as List[Text], how as Text) as Any.
native pd_df_concat(frames as List[Any]) as Any.
native pd_df_read_csv(text as Text, delimiter as Text) as Any.
native pd_df_to_csv(df as Any, delimiter as Text) as Text.
native pd_df_read_json(text as Text) as Any.
native pd_df_to_json(df as Any) as Text.

function wrap(h as Any) as DataFrame
  return DataFrame { h: h }.
end

# ---- construction and IO ---------------------------------------------
# columns[i] is a List (nil = missing) or a 1-D NDArray.
function make(names as List[Text], columns as List[Any]) as DataFrame
  return wrap(pd_df_new(names, columns)).
end
# A 2-D NDArray with one name per column.
function from_array(a as NDArray, names as List[Text]) as DataFrame
  let columns as List[Any] be [].
  let shape as List[Int] be ND.shape(a).
  if len(shape) != 2 or shape[1] != len(names) then
    raise "from_array needs a 2-D array with one name per column".
  end
  if len(names) > 0 then
    for j from 0 to len(names) - 1 do
      Collections.push(columns, ND.slice(a, ":," + to_text(j)).h).
    end
  end
  return make(names, columns).
end
function parse_csv(text as Text) as DataFrame
  return wrap(pd_df_read_csv(text, ",")).
end
function parse_delimited(text as Text, delimiter as Text) as DataFrame
  return wrap(pd_df_read_csv(text, delimiter)).
end
function read_csv(path as Text) as DataFrame
  return parse_csv(Files.read(path)).
end
function to_csv(df as DataFrame) as Text
  return pd_df_to_csv(df.h, ",").
end
function write_csv(df as DataFrame, path as Text) as Void
  Files.write(path, to_csv(df)).
end
# Accepts records [{...}, ...] or columns {"name": [...], ...}.
function parse_json(text as Text) as DataFrame
  return wrap(pd_df_read_json(text)).
end
function read_json(path as Text) as DataFrame
  return parse_json(Files.read(path)).
end
function to_json(df as DataFrame) as Text
  return pd_df_to_json(df.h).
end
function write_json(df as DataFrame, path as Text) as Void
  Files.write(path, to_json(df)).
end

# ---- inspection ------------------------------------------------------
function rows(df as DataFrame) as Int
  return pd_df_rows(df.h).
end
function columns(df as DataFrame) as List[Text]
  return pd_df_names(df.h).
end
function types(df as DataFrame) as List[Text]
  return pd_df_types(df.h).
end
function get(df as DataFrame, row as Int, column as Text) as Any
  return pd_df_get(df.h, row, column).
end
function column(df as DataFrame, name as Text) as List[Any]
  return pd_df_column(df.h, name).
end
# One column as a 1-D array; missing becomes NaN.
function values(df as DataFrame, name as Text) as NDArray
  return ND.wrap(pd_df_matrix(df.h, [name], true)).
end
# Several numeric columns as a 2-D array.
function matrix(df as DataFrame, names as List[Text]) as NDArray
  return ND.wrap(pd_df_matrix(df.h, names, false)).
end

# ---- columns and rows ------------------------------------------------
function select(df as DataFrame, names as List[Text]) as DataFrame
  return wrap(pd_df_select(df.h, names)).
end
function drop(df as DataFrame, names as List[Text]) as DataFrame
  let have as List[Text] be columns(df).
  for n in names do
    if not Collections.contains(have, n) then
      raise "unknown column '" + n + "'".
    end
  end
  let keep as List[Text] be [].
  for n in have do
    if not Collections.contains(names, n) then
      Collections.push(keep, n).
    end
  end
  return select(df, keep).
end
function rename(df as DataFrame, old as Text, new as Text) as DataFrame
  return wrap(pd_df_rename(df.h, old, new)).
end
# Add or replace a column from a List.
function with_list(df as DataFrame, name as Text, data as List[Any]) as DataFrame
  return wrap(pd_df_with(df.h, name, data)).
end
# Add or replace a column from a 1-D array.
function with_column(df as DataFrame, name as Text, data as NDArray) as DataFrame
  return wrap(pd_df_with(df.h, name, data.h)).
end
function to_time(df as DataFrame, column as Text) as DataFrame
  return wrap(pd_df_to_time(df.h, column)).
end
function head(df as DataFrame, n as Int) as DataFrame
  if n <= 0 then
    return wrap(pd_df_slice(df.h, 0, 0)).
  end
  return wrap(pd_df_slice(df.h, 0, n)).
end
function tail(df as DataFrame, n as Int) as DataFrame
  let total as Int be rows(df).
  if n >= total then
    return df.
  end
  if n <= 0 then
    return wrap(pd_df_slice(df.h, 0, 0)).
  end
  return wrap(pd_df_slice(df.h, total - n, total)).
end
# Python-style row range [start, stop); negative counts from the end.
function row_range(df as DataFrame, start as Int, stop as Int) as DataFrame
  return wrap(pd_df_slice(df.h, start, stop)).
end
function take(df as DataFrame, indices as NDArray) as DataFrame
  return wrap(pd_df_take(df.h, indices.h)).
end

# ---- filtering and sorting -------------------------------------------
# op: eq ne lt le gt ge contains starts_with isin. Missing never matches.
function compare(df as DataFrame, column as Text, op as Text, value as Any) as NDArray
  return ND.wrap(pd_df_compare(df.h, column, op, value)).
end
# Keep rows where mask is true. Combine masks with ND.logical_and etc.
function filter(df as DataFrame, mask as NDArray) as DataFrame
  return wrap(pd_df_filter(df.h, mask.h)).
end
function where(df as DataFrame, column as Text, op as Text, value as Any) as DataFrame
  return filter(df, compare(df, column, op, value)).
end
# Stable; missing values sort last in both directions.
function sort(df as DataFrame, names as List[Text], ascending as List[Bool]) as DataFrame
  return wrap(pd_df_sort(df.h, names, ascending)).
end
function sort_by(df as DataFrame, name as Text) as DataFrame
  return sort(df, [name], [true]).
end

# ---- missing values --------------------------------------------------
function isna(df as DataFrame, column as Text) as NDArray
  return ND.wrap(pd_df_isna(df.h, column)).
end
# Drop rows with a missing value in the named columns ([] = any column).
function dropna(df as DataFrame, names as List[Text]) as DataFrame
  return wrap(pd_df_dropna(df.h, names)).
end
function fillna(df as DataFrame, column as Text, value as Any) as DataFrame
  return wrap(pd_df_fillna(df.h, column, value)).
end
function ffill(df as DataFrame, column as Text) as DataFrame
  return wrap(pd_df_ffill(df.h, column, false)).
end
function bfill(df as DataFrame, column as Text) as DataFrame
  return wrap(pd_df_ffill(df.h, column, true)).
end

# ---- grouping, joins, stacking ----------------------------------------
# aggs[i] applies to value_columns[i] and yields "<column>_<agg>". One of:
# sum mean count size min max std var median first last nunique.
function groupby(df as DataFrame, keys as List[Text], value_columns as List[Text], aggs as List[Text]) as DataFrame
  return wrap(pd_df_groupby(df.h, keys, value_columns, aggs)).
end
# how: inner left right outer. Missing keys never match (SQL semantics).
function merge(left as DataFrame, right as DataFrame, on as List[Text], how as Text) as DataFrame
  return wrap(pd_df_merge(left.h, right.h, on, how)).
end
function concat(frames as List[DataFrame]) as DataFrame
  let handles as List[Any] be [].
  for f in frames do
    Collections.push(handles, f.h).
  end
  return wrap(pd_df_concat(handles)).
end
