"""
regime_detection.py
--------------------
Uses a Gaussian Hidden Markov Model (HMM) to infer latent market regimes
(e.g. "Bull", "Bear", "Volatile") purely from observed return/volatility
behavior of a representative market series (e.g. an equal-weight portfolio
or an index proxy).

The HMM is fit unsupervised on [return, rolling_volatility] features, then
states are re-labeled by their mean return / volatility so labels are
human-interpretable rather than arbitrary integers.
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM


def _build_features(returns: pd.Series, vol_window: int = 21):
    rolling_vol = returns.rolling(vol_window).std() * np.sqrt(252)
    df = pd.DataFrame({"return": returns, "volatility": rolling_vol}).dropna()
    return df


def fit_regime_model(returns: pd.Series, n_states: int = 3, vol_window: int = 10, seed: int = 42):
    """
    Fit a Gaussian HMM on [daily return, rolling annualized volatility].

    Returns
    -------
    labeled_states : pd.Series      human-readable regime label per date
    model           : fitted GaussianHMM
    feature_df      : pd.DataFrame  features used for fitting (for reference)
    """
    feature_df = _build_features(returns, vol_window)
    X = feature_df.values

    model = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=300,
        random_state=seed,
    )
    model.fit(X)
    hidden_states = model.predict(X)

    # Rank states by mean return so labeling is consistent & interpretable
    state_means = [feature_df["return"].values[hidden_states == s].mean() for s in range(n_states)]
    state_vols = [feature_df["volatility"].values[hidden_states == s].mean() for s in range(n_states)]

    order = np.argsort(state_means)  # ascending: worst return first

    if n_states == 3:
        # lowest return -> Bear, highest return -> Bull, remaining -> Volatile
        # but if the "middle" state actually has much higher vol, keep naming by return
        label_map = {order[0]: "Bear", order[1]: "Volatile", order[2]: "Bull"}
        # If the middle-return state is not actually the highest-vol state,
        # relabel purely by volatility rank as a sanity fallback for the "Volatile" tag
        vol_order = np.argsort(state_vols)
        highest_vol_state = vol_order[-1]
        if label_map.get(highest_vol_state) != "Volatile":
            # swap labels so the highest-vol state is always tagged Volatile
            other_state = [s for s, lbl in label_map.items() if lbl == "Volatile"][0]
            label_map[highest_vol_state], label_map[other_state] = "Volatile", label_map[highest_vol_state]
    else:
        label_map = {s: f"Regime {i+1}" for i, s in enumerate(order)}

    labels = pd.Series([label_map[s] for s in hidden_states], index=feature_df.index, name="predicted_regime")

    return labels, model, feature_df, label_map


def regime_accuracy(predicted: pd.Series, ground_truth: pd.Series) -> float:
    """Optional: compare predicted regimes to known ground truth (synthetic data only)."""
    aligned = pd.concat([predicted, ground_truth], axis=1).dropna()
    aligned.columns = ["predicted", "true"]
    return (aligned["predicted"] == aligned["true"]).mean()
