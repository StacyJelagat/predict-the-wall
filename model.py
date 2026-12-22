"""Four ways to guess who will crash, from the simplest up. Each is trained on two races and tested on the third."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data import KNOWN_AT_20K


def average(train, test):
    """Knows nothing about the runner: everyone gets last races' crash rate."""
    return np.full(len(test), train.crash.mean())


def one_number(train, test):
    """A coach's rule: how much slower was the fourth 5 km than the first?"""
    return LogisticRegression().fit(train[['leg4']], train.crash).predict_proba(test[['leg4']])[:, 1]


def logistic(train, test):
    m = make_pipeline(StandardScaler(), LogisticRegression())
    return m.fit(train[KNOWN_AT_20K], train.crash).predict_proba(test[KNOWN_AT_20K])[:, 1]


def boosted_trees(train, test):
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=15, random_state=1)
    return m.fit(train[KNOWN_AT_20K], train.crash).predict_proba(test[KNOWN_AT_20K])[:, 1]


MODELS = {'everyone gets the average': average, 'one number: fourth 5 km against the first': one_number,
          'logistic regression, 6 numbers': logistic, 'boosted trees, 6 numbers': boosted_trees}


def score(actual, chance):
    top = chance >= np.quantile(chance, .9)
    return {'auc': roc_auc_score(actual, chance), 'brier': brier_score_loss(actual, chance),
            'predicted': chance.mean(), 'actual': actual.mean(), 'top': actual[top].mean() if np.ptp(chance) else np.nan}
