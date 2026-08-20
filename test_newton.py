import pytest
import numpy as np
import math

import newton

## Important: structure of tests assumes a dictionary with an 'x'
## key as the output. 

def test_basic_function():
    assert np.isclose(newton.optimize(2.95, np.cos)['x'], math.pi)

def test_bad_input():
    with pytest.raises(TypeError):   
        newton.optimize(np.cos, 2.95)
    ## Ideally, our function would raise the exception with a useful message.
    with pytest.raises(TypeError, match='`x0` must be numeric'):
        newton.optimize(np.cos, 2.95)

## How to check that a warning is (correctly) emitted:
## def test_warning():
##    with pytest.warns(UserWarning, match='greater'):
##        newton.optimize(...., ....)
def test_quadratic():
    f = lambda x: (x - 3) ** 2
    result = newton.optimize(0.0, f)

    assert np.isclose(result["x"], 3.0)
    assert result["success"] is True

def test_negative_tolerance():
    with pytest.raises(ValueError):
        newton.optimize(1.0, np.cos, tol=-1e-6)


def test_noncallable_function():
    with pytest.raises(TypeError):
        newton.optimize(1.0, 5) 
    