import numbers
import warnings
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
    """Perform multivariate Newton's method for optimization."""
    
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

        # Stopping criterion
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
        