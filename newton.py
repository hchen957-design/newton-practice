def first_derivative(f, x, eps=1e-5):
    return (f(x + eps) - f(x - eps)) / (2 * eps)
def second_derivative(f, x, eps=1e-5):
    return (f(x + eps) - 2 * f(x) + f(x - eps)) / eps**2
def optimize(x0, f, tol=1e-6):
    x = x0
    while True:
        fp = first_derivative(f, x) 
        fpp = second_derivative(f, x)
        x_new = x - fp / fpp
        if abs(x_new - x) < tol:
            return x_new
        x = x_new