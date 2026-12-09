# SPDX-License-Identifier: MPL-2.0
"""Linear algebra utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .. import types


if TYPE_CHECKING:
    from numpy.typing import NDArray


__all__ = ["matmul_dense_out"]


def matmul_dense_out(x: types.CSBase, y: NDArray[np.generic] | types.CSBase, /) -> NDArray[np.number]:
    """Multiply a sparse matrix with a dense or sparse matrix into a dense result, in parallel over the rows of ``x``.

    Equivalent to ``x @ y`` densified, which :mod:`scipy.sparse` computes on a single thread
    and returns as a sparse matrix if ``y`` is sparse.
    A typical ``x`` is a k-nearest-neighbors weight matrix, making the result a weighted sum
    of each row’s neighbors in ``y``.
    The result doesn’t depend on the number of threads.

    Parameters
    ----------
    x
        CSR/CSC array or matrix of shape ``(n, m)``.
        A CSC ``x`` is converted to CSR first.
    y
        :class:`numpy.ndarray` or CSR/CSC array or matrix of shape ``(m, k)``.
        A CSC ``y`` is converted to CSR first.

    Returns
    -------
    Dense product of shape ``(n, k)``, with the dtype that ``x @ y`` has.

    Example
    -------
    >>> import numpy as np
    >>> import scipy.sparse as sps
    >>> x = sps.csr_array([[0.5, 0.5, 0], [0, 0, 0]])
    >>> y = np.array([[1, 2], [3, 4], [5, 6]])
    >>> matmul_dense_out(x, y)
    array([[2., 3.],
           [0., 0.]])

    See Also
    --------
    :data:`numpy.matmul`
    """
    if not isinstance(x, types.CSBase):
        msg = f"`x` must be a CSR/CSC array or matrix, got {type(x).__name__}."
        raise TypeError(msg)
    if not isinstance(y, np.ndarray | types.CSBase):
        msg = f"`y` must be a numpy array or a CSR/CSC array or matrix, got {type(y).__name__}."
        raise TypeError(msg)
    if (x.ndim, y.ndim) != (2, 2) or x.shape[1] != y.shape[0]:
        msg = f"Shapes {x.shape} and {y.shape} are not aligned for a 2D matrix product."
        raise ValueError(msg)

    from ._matmul import matmul_csr_csr, matmul_csr_dense

    x = x.tocsr()
    out = np.zeros((x.shape[0], y.shape[1]), dtype=np.result_type(x.dtype, y.dtype))
    if isinstance(y, np.ndarray):
        matmul_csr_dense(x, np.ascontiguousarray(y), out)  # the kernel reads rows of `y`
    else:
        matmul_csr_csr(x, y.tocsr(), out)
    return out
