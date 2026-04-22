from statsmodels.tsa.vector_ar.vecm import VECM

def get_var_lags_for_white_noise(model, max_search_lags=10, white_noise_lags=20, alpha=0.05):
    """Returns the lowest lag that achieves white noise residuals, or None."""
    for p in range(1, max_search_lags + 1):
        if model.fit(p).test_whiteness(nlags=white_noise_lags).pvalue > alpha:
            return p
    return None

def get_vecm_lags_for_white_noise(data, deterministic="li", max_search_lags=10, white_noise_lags=20, alpha=0.05):
    """Returns the lowest k_ar_diff that achieves white noise residuals."""
    for p in range(1, max_search_lags + 1):
        white_noise_results = VECM(data, k_ar_diff=p, deterministic=deterministic).fit().test_whiteness(nlags=white_noise_lags)
        if white_noise_results.pvalue > alpha:
            return white_noise_results, p
    return None, None # If no lags achieve white noise