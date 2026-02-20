import numpy as np
from regal.model.survival import weibull_cdf, lambda_from_median

def test_lambda_from_median():
    lam = lambda_from_median(12, 1.0)
    # for k=1, CDF is exponential; median m => lam = m/ln2
    assert abs(lam - (12/np.log(2))) < 1e-9

def test_weibull_cdf_bounds():
    t = np.array([0.0, 1.0, 10.0])
    p = weibull_cdf(t, lam=5.0, k=1.5)
    assert np.all(p >= 0) and np.all(p <= 1)
