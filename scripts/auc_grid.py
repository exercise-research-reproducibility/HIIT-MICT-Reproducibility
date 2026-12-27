"""Exact comparison of empirical AUCs on their half-pair rank grid."""
import numpy as np

def auc_exceedances(null, observed, n_positive=20, n_negative=20):
    # AUC is (number of wins + half the number of ties) / (n_pos*n_neg).
    # All empirical, unweighted AUC values therefore lie on the grid below.
    scale=2*n_positive*n_negative
    null=np.asarray(null,float)
    integer_null=np.rint(null*scale)
    integer_obs=np.rint(float(observed)*scale)
    if (not np.allclose(null*scale,integer_null,rtol=0,atol=1e-8)
            or not np.isclose(observed*scale,integer_obs,rtol=0,atol=1e-8)):
        raise ValueError('AUC values are not on the expected empirical rank grid')
    return int(np.sum(integer_null>=integer_obs))

def display_auc(value, digits=2, n_positive=20, n_negative=20):
    """Round the exact empirical AUC to the paper's decimal precision."""
    from decimal import Decimal, ROUND_HALF_UP
    scale=2*n_positive*n_negative
    grid=int(np.rint(value*scale))
    if not np.isclose(value*scale,grid,rtol=0,atol=1e-8):
        raise ValueError('AUC value is not on the expected empirical rank grid')
    exact=Decimal(grid)/Decimal(scale)
    return str(exact.quantize(Decimal(1).scaleb(-digits),rounding=ROUND_HALF_UP))
