# Bridge between POORIA AI embedding results and NDArrays.
use ND.
use Linalg.
use AI.
use Conversion.

# Convert an AI.embeddings result map; raises with the provider's message.
function from_result(result as Map[Any, Any]) as NDArray
  if not Conversion.expect_bool(result["ok"]) then
    raise "embedding request failed: " + to_text(result["message"]).
  end
  return ND.array(result["embeddings"]).
end
# Request embeddings and return them as an (inputs x dimensions) array.
function embed(config as Map[Any, Any], inputs as List[Any]) as NDArray
  return from_result(AI.embeddings(config, inputs)).
end
function unit_rows(a as NDArray) as NDArray
  let shape as List[Int] be ND.shape(a).
  if len(shape) != 2 then
    raise "expected a 2-D array of row vectors".
  end
  let norms as NDArray be ND.sqrt(ND.sum_axis(ND.mul(a, a), 1)).
  if ND.any(ND.eq(norms, ND.scalar(0.0))) then
    raise "cosine similarity is undefined for a zero vector".
  end
  return ND.div(a, ND.reshape(norms, [shape[0], 1])).
end
# Cosine similarity between every row of a and every row of b.
function cosine_matrix(a as NDArray, b as NDArray) as NDArray
  return Linalg.matmul(unit_rows(a), ND.transpose(unit_rows(b))).
end
# Indices of the k rows of `documents` most similar to the 1-D query.
function top_k(query as NDArray, documents as NDArray, k as Int) as NDArray
  let q as NDArray be ND.reshape(query, [1, ND.size(query)]).
  let scores as NDArray be ND.flatten(cosine_matrix(q, documents)).
  let order as NDArray be ND.argsort(ND.neg(scores)).
  if k < 0 then
    raise "k must not be negative".
  end
  if k >= ND.size(order) then
    return order.
  end
  return ND.slice(order, ":" + to_text(k)).
end
