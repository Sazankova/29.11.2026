from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import roc_auc_score
from sklearn.base import ClassifierMixin


# ====================================================================== #
#  2.4.1 — критерий сплита XGBoost                                       #
# ====================================================================== #
def find_best_split(feature_vector, grad_vector, hess_vector, l2=1.0):
    x = np.asarray(feature_vector, dtype=float)
    g = np.asarray(grad_vector, dtype=float)
    h = np.asarray(hess_vector, dtype=float)
    l2 = 0.0 if l2 is None else l2

    order = np.argsort(x, kind="stable")
    x, g, h = x[order], g[order], h[order]

    G = np.cumsum(g)
    H = np.cumsum(h)

    valid = np.flatnonzero(x[:-1] != x[1:])
    if len(valid) == 0:
        return None, 0.0

    gl = G[valid]
    hl = np.maximum(H[valid], 1e-10)
    gr = G[-1] - gl
    hr = np.maximum(H[-1] - H[valid], 1e-10)

    gains = gl**2 / (hl + l2) + gr**2 / (hr + l2) - G[-1]**2 / (H[-1] + l2)
    best_idx = int(np.argmax(gains))
    best_threshold = 0.5 * (x[valid[best_idx]] + x[valid[best_idx] + 1])
    return float(best_threshold), float(gains[best_idx])


# ====================================================================== #
#  2.4.2 — дерево с Newton-критерием                                    #
# ====================================================================== #
class NewtonTreeRegressor:
    def __init__(self, max_depth=3, min_samples_leaf=20, l2=1.0):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2 = l2
        self.tree_ = None
        self.n_features_ = None

    def fit(self, X, g, h):
        X = np.asarray(X)
        self.n_features_ = X.shape[1]
        self.tree_ = self._build(X, np.asarray(g, float), np.asarray(h, float), depth=0)
        return self

    def _build(self, X, g, h, depth):
        n = len(g)
        leaf_value = -g.sum() / (h.sum() + self.l2)

        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return {"leaf": leaf_value}

        best_gain = 0.0
        best_split = None
        for j in range(self.n_features_):
            thr, gain = find_best_split(X[:, j], g, h, self.l2)
            if thr is not None and gain > best_gain:
                left = X[:, j] <= thr
                if left.sum() >= self.min_samples_leaf and (n - left.sum()) >= self.min_samples_leaf:
                    best_gain = gain
                    best_split = (j, thr, left)

        if best_split is None:
            return {"leaf": leaf_value}

        j, thr, left = best_split
        right = ~left
        return {
            "feature": j,
            "threshold": thr,
            "left": self._build(X[left], g[left], h[left], depth + 1),
            "right": self._build(X[right], g[right], h[right], depth + 1),
        }

    def predict(self, X):
        X = np.asarray(X)
        out = np.empty(len(X), dtype=float)
        for i, row in enumerate(X):
            node = self.tree_
            while "feature" in node:
                node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            out[i] = node["leaf"]
        return out


# ====================================================================== #
#  2.2 / 2.3 — target encoding                                          #
# ====================================================================== #
class TargetEncoder:
    def __init__(self, cat_features=None, smoothing=10.0, prior=0.5, ordered=False):
        self.cat_features = cat_features
        self.smoothing = smoothing
        self.prior = prior
        self.ordered = ordered

    def fit(self, X, y):
        y = np.asarray(y)
        y_pos = (y == 1).astype(float)
        X = np.asarray(X, dtype=object)
        self.maps_ = {}
        self.priors_ = {}
        for j in self.cat_features:
            col = X[:, j]
            mapping = {}
            for c in np.unique(col):
                mask = col == c
                mapping[c] = (y_pos[mask].sum() + self.smoothing * self.prior) / (mask.sum() + self.smoothing)
            self.maps_[j] = mapping
            self.priors_[j] = self.prior
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=object).copy()
        for j, mapping in self.maps_.items():
            col = X[:, j]
            encoded = np.full(col.shape, self.priors_[j], dtype=float)
            for c, val in mapping.items():
                encoded[col == c] = val
            X[:, j] = encoded
        return X.astype(float)

    def fit_transform(self, X, y):
        if not self.ordered:
            return self.fit(X, y).transform(X)

        y = np.asarray(y)
        y_pos = (y == 1).astype(float)
        X = np.asarray(X, dtype=object).copy()
        self.fit(X, y)

        for j in self.cat_features:
            df = pd.DataFrame({"cat": X[:, j].astype(str), "y": y_pos})
            cnt_before = df.groupby("cat").cumcount().values
            sum_before = df.groupby("cat")["y"].cumsum().values - y_pos
            X[:, j] = (sum_before + self.smoothing * self.prior) / (cnt_before + self.smoothing)
        return X.astype(float)


# ====================================================================== #
#  Основной бустинг                                                     #
# ====================================================================== #
class Boosting(ClassifierMixin):

    def __init__(
        self,
        base_model_class=DecisionTreeRegressor,
        base_model_params=None,
        n_estimators=20,
        learning_rate=0.05,
        random_state=None,
        verbose=True,
        early_stopping_rounds=0,
        eval_metric=None,
        cat_features=None,
        ordered=True,
        l2=0.0,
        subsample=1.0,
        bagging_temperature=1.0,
        bootstrap_type="Bernoulli",
        rsm=1.0,
        goss=False,
        goss_k=0.2,
    ):
        super().__init__()
        self.base_model_class = base_model_class
        self.base_model_params = {} if base_model_params is None else base_model_params
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.verbose = verbose
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        self.cat_features = cat_features
        self.ordered = ordered
        self.l2 = l2
        self.subsample = subsample
        self.bagging_temperature = bagging_temperature
        self.bootstrap_type = bootstrap_type
        self.rsm = rsm
        self.goss = goss
        self.goss_k = goss_k

        self.models = None
        self.gammas = None
        self.features_ = None
        self.history = None
        self.n_estimators_done = 0
        self.best_iteration_ = None
        self.encoder_ = None
        self._n_features = None

        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: np.logaddexp(0, -y * z).mean()
        self.grad_fn = lambda y, z: y / (1 + np.exp(y * z))   # антиградиент BCE
        self.hess_fn = lambda y, z: self.sigmoid(z) * (1 - self.sigmoid(z))

    # ------------------------------------------------------------------ #
    #                      сэмплирование (2.5.1 / 2.5.2)                  #
    # ------------------------------------------------------------------ #
    def _sample_indices_weights(self, grad_abs):
        n = len(grad_abs)
        rng = np.random.default_rng(
            None if self.random_state is None
            else self.random_state + self.n_estimators_done
        )

        # --- 2.5.2 GOSS ---
        if self.goss:
            n_top = max(1, int(n * self.goss_k))
            order = np.argsort(-grad_abs)
            top = order[:n_top]
            rest = order[n_top:]
            mask = rng.random(len(rest)) < self.subsample
            rows = np.concatenate([top, rest[mask]])
            weights = np.concatenate([
                np.ones(len(top)),
                np.full(mask.sum(), 1.0 / self.subsample),
            ])
        # --- 2.5.1 Bernoulli ---
        elif self.bootstrap_type == "Bernoulli" and self.subsample < 1.0:
            rows = np.flatnonzero(rng.random(n) < self.subsample)
            if len(rows) == 0:
                rows = np.array([int(rng.integers(n))])
            weights = None
        # --- 2.5.1 Bayesian ---
        elif self.bootstrap_type == "Bayesian":
            u = rng.random(n)
            weights = (-np.log(u + 1e-12)) ** self.bagging_temperature
            rows = np.arange(n)
        else:
            rows = np.arange(n)
            weights = None

        # --- 2.5.1 rsm ---
        if self.rsm < 1.0:
            cols = np.flatnonzero(rng.random(self._n_features) < self.rsm)
            if len(cols) == 0:
                cols = np.array([int(rng.integers(self._n_features))])
        else:
            cols = np.arange(self._n_features)

        return rows, weights, cols

    # ------------------------------------------------------------------ #
    #                          ОДИН ШАГ                                  #
    # ------------------------------------------------------------------ #
    def partial_fit(self, X, y, eval_set=None):
        if self.n_estimators_done == 0:
            current = np.zeros(X.shape[0])
        else:
            current = self._train_predictions.copy()

        is_newton = (self.base_model_class is NewtonTreeRegressor)

        anti_grad = self.grad_fn(y, current)
        rows, weights, cols = self._sample_indices_weights(np.abs(anti_grad))

        if is_newton:
            p = self.sigmoid(current)
            y_pos = (y == 1).astype(float)
            g = p - y_pos
            h = np.maximum(p * (1 - p), 1e-10)

            model = self.base_model_class(**self.base_model_params)
            if weights is not None:
                g_s, h_s = g[rows] * weights, h[rows] * weights
            else:
                g_s, h_s = g[rows], h[rows]
            model.fit(X[np.ix_(rows, cols)], g_s, h_s)
            new_pred = model.predict(X[:, cols])
            gamma = 1.0
        else:
            model = self.base_model_class(**self.base_model_params)
            if self.random_state is not None and hasattr(model, "random_state"):
                model.set_params(random_state=self.random_state + self.n_estimators_done)
            fit_kwargs = {}
            if weights is not None:
                fit_kwargs["sample_weight"] = weights
            model.fit(X[np.ix_(rows, cols)], anti_grad[rows], **fit_kwargs)
            new_pred = model.predict(X[:, cols])
            gamma = self._find_optimal_gamma(y, current, new_pred)

        self.models[self.n_estimators_done] = model
        self.gammas[self.n_estimators_done] = gamma
        self.features_.append(cols)

        self._train_predictions += gamma * new_pred
        self.history["train_loss"].append(self.loss_fn(y, self._train_predictions))
        self.history["train_roc_auc"].append(
            roc_auc_score(y == 1, self.sigmoid(self._train_predictions))
        )

        if eval_set is not None:
            X_valid, y_valid = eval_set
            valid_pred = model.predict(X_valid[:, cols])
            self._valid_predictions += gamma * valid_pred
            self.history["valid_loss"].append(self.loss_fn(y_valid, self._valid_predictions))
            self.history["valid_roc_auc"].append(
                roc_auc_score(y_valid == 1, self.sigmoid(self._valid_predictions))
            )

        self.n_estimators_done += 1
        return self

    # ------------------------------------------------------------------ #
    #                          ОБУЧЕНИЕ                                  #
    # ------------------------------------------------------------------ #
    def fit(self, X_train, y_train, eval_set=None, use_best_model=False):
        self.n_estimators_done = 0
        self.models = [None] * self.n_estimators
        self.gammas = [0.0] * self.n_estimators
        self.features_ = []
        self.history = defaultdict(list)
        self.classes_ = np.unique(y_train)
        self.best_iteration_ = None

        X_train = np.asarray(X_train)

        if self.cat_features:
            self.encoder_ = TargetEncoder(cat_features=self.cat_features,
                                          smoothing=10.0, prior=0.5,
                                          ordered=self.ordered)
            X_train = self.encoder_.fit_transform(X_train, y_train)
            if eval_set is not None:
                X_valid_raw, y_valid_enc = eval_set
                eval_set = (self.encoder_.transform(X_valid_raw), y_valid_enc)
        else:
            self.encoder_ = None

        self._n_features = X_train.shape[1]

        self._train_predictions = np.zeros(X_train.shape[0])
        self._valid_predictions = (
            np.zeros(eval_set[0].shape[0]) if eval_set is not None else None
        )

        if (use_best_model or self.early_stopping_rounds) and eval_set is None:
            raise ValueError("Early stopping / use_best_model require eval_set")

        metric = self.eval_metric
        if metric is None:
            metric = "valid_loss" if eval_set is not None else "train_loss"
        maximize = metric.endswith("roc_auc")

        best_score = -np.inf if maximize else np.inf
        best_count, best_gammas, stale = 0, None, 0

        for _ in range(self.n_estimators):
            self.partial_fit(X_train, y_train, eval_set=eval_set)
            score = self.history[metric][-1]
            improved = (score > best_score + 1e-12) if maximize else (score < best_score - 1e-12)
            if improved:
                best_score, best_count, stale = score, self.n_estimators_done, 0
                best_gammas = self.gammas.copy()
            else:
                stale += 1
            if self.early_stopping_rounds and stale >= self.early_stopping_rounds:
                if self.verbose:
                    print(f"early stopping at iteration {self.n_estimators_done}")
                break

        self.best_iteration_ = best_count - 1

        if use_best_model and best_count < self.n_estimators_done:
            self.models = self.models[:best_count]
            self.gammas = best_gammas[:best_count]
            self.features_ = self.features_[:best_count]
            self.n_estimators_done = best_count
            self._train_predictions = self._compute_raw(X_train)
            if eval_set is not None:
                self._valid_predictions = self._compute_raw(eval_set[0])

        for key in self.history:
            self.history[key] = np.asarray(self.history[key])
        return self

    def _compute_raw(self, X):
        raw = np.zeros(X.shape[0])
        for model, gamma, cols in zip(self.models[:self.n_estimators_done],
                                      self.gammas[:self.n_estimators_done],
                                      self.features_[:self.n_estimators_done]):
            raw += gamma * model.predict(X[:, cols])
        return raw

    def predict_proba(self, X):
        X = np.asarray(X)
        if getattr(self, "encoder_", None) is not None:
            X = self.encoder_.transform(X)
        raw = self._compute_raw(X)
        p1 = self.sigmoid(raw)
        return np.column_stack([1 - p1, p1])

    def _find_optimal_gamma(self, y, old_predictions, new_predictions):
        gammas = np.linspace(0.0, 1.0, 100)
        losses = [self.loss_fn(y, old_predictions + g * new_predictions) for g in gammas]
        return float(gammas[int(np.argmin(losses))])

    def score(self, X, y):
        return roc_auc_score(y == 1, self.predict_proba(X)[:, 1])

    def plot_history(self, keys):
        import matplotlib.pyplot as plt
        if isinstance(keys, str):
            keys = [keys]
        fig, ax = plt.subplots(figsize=(8, 4))
        for key in keys:
            ax.plot(np.arange(1, len(self.history[key]) + 1),
                    self.history[key], label=key)
        ax.set(xlabel="Итерация", ylabel="Значение метрики")
        ax.legend()
        fig.tight_layout()
        return ax


BoostingClassifier = Boosting