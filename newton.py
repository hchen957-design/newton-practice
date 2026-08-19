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


def optimize(x0, f, tol=1e-6):
    """Minimize a univariate function using Newton's method.
    Parameters
    ----------
    x0 : float
        Starting value for the optimization.
    f : callable
        Function to minimize.
    tol : float, optional
        Tolerance used to determine convergence.

    Returns
    -------
    float
        Approximate location of a local minimum.
    """
    x = x0

    while True:
        first_deriv = first_derivative(f, x)
        second_deriv = second_derivative(f, x)

        # Take a Newton step using the numerical derivatives.
        x_new = x - first_deriv / second_deriv

        # Stop when successive estimates are sufficiently close.
        if abs(x_new - x) < tol:
            return x_new

        x = x_new
