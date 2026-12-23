# Linalg: dense linear algebra on BLAS/LAPACK, computed in f64.
use ND.

type QR { q as NDArray, r as NDArray }
type SVD { u as NDArray, s as NDArray, vt as NDArray }
type Eigh { values as NDArray, vectors as NDArray }
type Eigvals { real as NDArray, imag as NDArray }
type Lstsq { solution as NDArray, singular_values as NDArray, rank as Int }

native pd_matmul(a as Any, b as Any) as Any.
native pd_solve(a as Any, b as Any) as Any.
native pd_inv(a as Any) as Any.
native pd_det(a as Any) as Num.
native pd_norm2(a as Any) as Num.
native pd_cholesky(a as Any) as Any.
native pd_qr(a as Any) as List[Any].
native pd_svd(a as Any) as List[Any].
native pd_eigh(a as Any) as List[Any].
native pd_eigvals(a as Any) as List[Any].
native pd_lstsq(a as Any, b as Any) as List[Any].

# Matrix product; 1-D operands act as row (left) or column (right) vectors.
function matmul(a as NDArray, b as NDArray) as NDArray
  return ND.wrap(pd_matmul(a.h, b.h)).
end
function dot(a as NDArray, b as NDArray) as Num
  return ND.item(matmul(a, b)).
end
function outer(a as NDArray, b as NDArray) as NDArray
  return matmul(ND.reshape(a, [-1, 1]), ND.reshape(b, [1, -1])).
end
# Solve a x = b for square a (LU with partial pivoting).
function solve(a as NDArray, b as NDArray) as NDArray
  return ND.wrap(pd_solve(a.h, b.h)).
end
function inv(a as NDArray) as NDArray
  return ND.wrap(pd_inv(a.h)).
end
function det(a as NDArray) as Num
  return pd_det(a.h).
end
# Euclidean (vector) or Frobenius (matrix) norm, overflow-safe.
function norm(a as NDArray) as Num
  return pd_norm2(a.h).
end
function trace(a as NDArray) as Num
  let shape as List[Int] be ND.shape(a).
  if len(shape) != 2 or shape[0] != shape[1] then
    raise "trace needs a square matrix".
  end
  let total as Num be 0.0.
  if shape[0] > 0 then
    for i from 0 to shape[0] - 1 do
      set total to total + ND.num_at(a, [i, i]).
    end
  end
  return total.
end
# Lower-triangular L with a = L L^T (reads the lower triangle of a).
function cholesky(a as NDArray) as NDArray
  return ND.wrap(pd_cholesky(a.h)).
end
function qr(a as NDArray) as QR
  let p as List[Any] be pd_qr(a.h).
  return QR { q: ND.wrap(p[0]), r: ND.wrap(p[1]) }.
end
# Thin SVD: a = u diag(s) vt, singular values descending.
function svd(a as NDArray) as SVD
  let p as List[Any] be pd_svd(a.h).
  return SVD { u: ND.wrap(p[0]), s: ND.wrap(p[1]), vt: ND.wrap(p[2]) }.
end
# Symmetric eigenproblem (reads the lower triangle), ascending eigenvalues,
# eigenvectors in columns.
function eigh(a as NDArray) as Eigh
  let p as List[Any] be pd_eigh(a.h).
  return Eigh { values: ND.wrap(p[0]), vectors: ND.wrap(p[1]) }.
end
# Eigenvalues of a general real matrix as real and imaginary parts.
function eigvals(a as NDArray) as Eigvals
  let p as List[Any] be pd_eigvals(a.h).
  return Eigvals { real: ND.wrap(p[0]), imag: ND.wrap(p[1]) }.
end
# Minimum-norm least squares.
function lstsq(a as NDArray, b as NDArray) as Lstsq
  let p as List[Any] be pd_lstsq(a.h, b.h).
  let solution as NDArray be ND.wrap(p[0]).
  let s as NDArray be ND.wrap(p[1]).
  return Lstsq { solution: solution, singular_values: s, rank: ND.int_at(ND.wrap(p[2]), []) }.
end
