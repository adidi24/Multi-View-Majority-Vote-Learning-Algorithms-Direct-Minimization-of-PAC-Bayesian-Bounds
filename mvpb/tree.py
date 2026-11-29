import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.base import BaseEstimator, ClassifierMixin



###############################################################################


class Tree(BaseEstimator, ClassifierMixin):

    def __init__(self, rand=None, max_features="sqrt", max_depth=None, select_k=None):
        # Optional chi-squared feature selection fitted on the voter's own (in-bag) training sample
        # only, then reused for every prediction (OOB, unlabeled, test): no label outside the
        # in-bag sample is ever seen by the voter.
        self.select_k = select_k
        self.selector = None
        # Same tree as [1]
        # (see https://github.com/StephanLorenzen/MajorityVoteBounds/
        # blob/master/mvb/rfc.py)
        self.tree = DecisionTreeClassifier(
            criterion="gini",
            max_features=max_features,
            min_samples_split=2,
            min_samples_leaf=1,
            max_depth=max_depth,
            random_state=rand)

    def fit(self, X, y):
        """
        Run the algorithm CB-Boost

        Parameters
        ----------
        X: ndarray
            The inputs
        y: ndarray
            The labels
        """
        if self.select_k is not None and self.select_k < X.shape[1]:
            self.selector = SelectKBest(chi2, k=self.select_k).fit(X, y)
            X = self.selector.transform(X)
        self.tree.fit(X, y)
        return self

    def predict(self, X):
        check_is_fitted(self.tree)
        X = check_array(X)
        if self.selector is not None:
            X = self.selector.transform(X)

        pred = self.tree.predict(X)
        
        return pred