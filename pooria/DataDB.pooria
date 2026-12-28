# Move DataFrames in and out of PooriaDB. Open handles with Database.open.
# Time columns are stored as ISO-8601 TEXT; convert back with Frame.to_time.
use Frame.

native pd_db_frame(handle as Int, sql as Text, params as List[Any]) as Any.
native pd_db_write(handle as Int, table as Text, df as Any, create as Bool) as Int.

# Run one SELECT ('?' placeholders bound from params) into a frame.
function query(handle as Int, sql as Text, params as List[Any]) as DataFrame
  return Frame.wrap(pd_db_frame(handle, sql, params)).
end
# Create `table` from the frame's columns and insert every row, atomically.
function create_table(handle as Int, table as Text, df as DataFrame) as Int
  return pd_db_write(handle, table, df.h, true).
end
# Append to an existing table, atomically. Do not call inside a transaction.
function append(handle as Int, table as Text, df as DataFrame) as Int
  return pd_db_write(handle, table, df.h, false).
end
