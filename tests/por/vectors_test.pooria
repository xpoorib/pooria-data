use ND.
use Vectors.

function check(condition as Bool, what as Text) as Void
  if not condition then
    raise "check failed: " + what.
  end
end

# The shape of an AI.embeddings result, without calling a provider.
let result as Map[Any, Any] be {"ok": true, "embeddings": [[1.0, 0.0], [0.0, 2.0]]}.
let vectors as NDArray be Vectors.from_result(result).
check(ND.shape(vectors)[1] == 2, "shape").
let best as NDArray be Vectors.top_k(ND.array([0.0, 1.0]), vectors, 1).
check(ND.int_at(best, [0]) == 1, "nearest").
let failed as Bool be false.
attempt
  let bad as NDArray be Vectors.from_result({"ok": false, "message": "no key"}).
rescue e as Error
  set failed to true.
end
check(failed, "provider errors raise").
