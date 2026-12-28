# DataFrames and PooriaDB. Creates a temporary database in the current directory.
use Frame.
use Database.
use DataDB.
use Files.

let path be "example.pdb".
if Files.exists(path) then
  Files.remove(path).
end
let db as Int be Database.open(path).
let df as DataFrame be Frame.parse_csv("city,temp\nLeeds,7.5\nYork,6.0\nLeeds,9.0\n").
print(DataDB.create_table(db, "readings", df)).
let warm as DataFrame be DataDB.query(db, "SELECT city, temp FROM readings WHERE temp > ?", [6.5]).
print(warm.h).
Database.close(db).
