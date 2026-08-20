import numbers
import warnings
import numpy as np
def first_derivative(f, x, eps=1e-5):
    """Approximate the first derivative of a function.
    Parameters
    ----------
    f : callable
        Function whose derivative is approximated.
    x : float
        Point at which to evaluate the derivative.
    eps : float, optional
        Step size used in the finite difference approximation.
    Returns
    -------
    float
        Approximation of the first derivative at x.
    """
    return (f(x + eps) - f(x - eps)) / (2 * eps)


def second_derivative(f, x, eps=1e-5):
    """Approximate the second derivative of a function.
    Parameters
    ----------
    f : callable
        Function whose second derivative is approximated.
    x : float
        Point at which to evaluate the second derivative.
    eps : float, optional
        Step size used in the finite difference approximation.

    Returns
    -------
    float
        Approximation of the second derivative at x.
    """
    return (f(x + eps) - 2 * f(x) + f(x - eps)) / eps**2


def optimize(x0, f, tol=1e-6, max_iter=100):
    if not isinstance(x0, numbers.Real):
        raise TypeError("`x0` must be numeric")

    if not callable(f):
        raise TypeError("`f` must be callable")

    if not isinstance(tol, numbers.Real):
        raise TypeError("`tol` must be numeric")

    if tol <= 0:
        raise ValueError("`tol` must be positive")

    x = x0

    for iteration in range(max_iter):
        first_deriv = first_derivative(f, x)
        second_deriv = second_derivative(f, x)

        if abs(second_deriv) < 1e-12:
            return {
                "x": x,
                "success": False,
                "message": "Second derivative is too close to zero.",
            }

        x_new = x - first_deriv / second_deriv

        if f(x_new) > f(x):
            warnings.warn(
                "Newton step increased the objective function.",
                UserWarning,
            )

        if abs(x_new - x) < tol:
            return {
                "x": x_new,
                "success": True,
                "message": "Optimization converged.",
            }

        x = x_new

    return {
        "x": x,
        "success": False,
        "message": "Maximum number of iterations reached.",
    }

def gradient(f, x, eps=1e-5):
    """Approximate the gradient of a multivariate function."""
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)

    for i in range(len(x)):
        step = np.zeros_like(x)
        step[i] = eps

        grad[i] = (f(x + step) - f(x - step)) / (2 * eps)

    return grad


def hessian(f, x, eps=1e-4):
    """Approximate the Hessian matrix of a multivariate function."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    hess = np.zeros((n, n))

    for i in range(n):
        step_i = np.zeros_like(x)
        step_i[i] = eps

        hess[i, i] = (
            f(x + step_i) - 2 * f(x) + f(x - step_i)
        ) / eps**2

        for j in range(i + 1, n):
            step_j = np.zeros_like(x)
            step_j[j] = eps

            value = (
                f(x + step_i + step_j)
                - f(x + step_i - step_j)
                - f(x - step_i + step_j)
                + f(x - step_i - step_j)
            ) / (4 * eps**2)

            hess[i, j] = value
            hess[j, i] = value

    return hess


def optimize_multivariate(x0, f, tol=1e-6, max_iter=100):
    """Minimize a multivariate function using Newton's method."""
    if not callable(f):
        raise TypeError("`f` must be callable")

    if tol <= 0:
        raise ValueError("`tol` must be positive")

    x = np.asarray(x0, dtype=float)

    if x.ndim != 1:
        raise ValueError("`x0` must be a one-dimensional vector")

    for _ in range(max_iter):
        grad = gradient(f, x)
        hess = hessian(f, x)

        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return {
                "x": x,
                "success": False,
                "message": "Hessian is singular.",
            }

        x_new = x - step

        if f(x_new) > f(x):
            warnings.warn(
                "Newton step increased the objective function.",
                UserWarning,
            )

        if np.linalg.norm(x_new - x) < tol:
            return {
                "x": x_new,
                "success": True,
                "message": "Optimization converged.",
            }

        x = x_new

    return {
        "x": x,
        "success": False,
        "message": "Maximum number of iterations reached.",
    }