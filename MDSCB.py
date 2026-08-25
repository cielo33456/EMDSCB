from sklearn.base import ClassifierMixin, clone
from sklearn.ensemble import BaseEnsemble
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from math import pi, exp
import numpy as np


class MDSCB_Lite(ClassifierMixin, BaseEnsemble):

    def __init__(self,
                 base_estimator=DecisionTreeClassifier(max_depth=12,min_samples_leaf=10,random_state=42),
                 number_of_chunks=72,
                 balance_ratio=0.45,
                 oversampling=SMOTE(),
                 undersampling=RandomUnderSampler(),
                 is_weighted=True,
                 alpha=0.01,
                 min_param=5,
                 delta=0.1,
                 delay=5,
                 clf_num=20,
                 theta=0.8,
                 beta=0.3
                 ):

        self.clf_num = clf_num
        self.base_estimator = base_estimator
        self.number_of_chunks = number_of_chunks
        self.undersampling = undersampling
        self.oversampling = oversampling
        self.balance_ratio = balance_ratio

        self.is_weighted = is_weighted
        self.alpha = alpha
        self.min_param = min_param
        self.delay = delay
        self.theta = theta
        self.delta = delta
        self.beta = beta

        self.clf_weight = np.ones(clf_num)
        self.ensemble_ = []
        self.stored_X = []
        self.stored_y = []
        self.scores = []

        self.number_of_features = None
        self.minority_name = None
        self.majority_name = None
        self.classes_ = None
        self.label_encoder = None
        
        self.iterator = 0

    def partial_fit(self, X, y, classes=None):
        #self.ensemble_ = []

        # ________________________________________
        # Initial preperation

        if classes is None and self.classes_ is None:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(y)
            self.classes_ = self.label_encoder.classes
        elif self.classes_ is None:
            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(classes)
            self.classes_ = classes

        if classes[0] == 1 or classes[0] == "positive":
            self.minority_name = self.label_encoder.transform(classes[0])
            self.majority_name = self.label_encoder.transform(classes[1])
        elif classes[1] == 0 or classes[1] == "positive":
            self.minority_name = self.label_encoder.transform(classes[1])
            self.majority_name = self.label_encoder.transform(classes[0])

        y = self.label_encoder.transform(y)

        if self.minority_name is None or self.majority_name is None:
            self.minority_name, self.majority_name = self.minority_majority_name(y)
            self.number_of_features = len(X[0])

        # ________________________________________
                # Get stored data

        new_X, new_y = [], []

        for tmp_X, tmp_y in zip(self.stored_X, self.stored_y):
            new_X.extend(tmp_X)
            new_y.extend(tmp_y)

        new_X.extend(X)
        new_y.extend(y)

        new_X = np.array(new_X)
        new_y = np.array(new_y)

        # ________________________________________
        # Undersample and store new data
        if np.unique(y).size == 2:
            und_X, und_y = self.undersampling.fit_resample(X, y)
        else:
            und_X = X
            und_y = y

        self.stored_X.append(und_X)
        self.stored_y.append(und_y)

        if len(self.stored_X) > self.number_of_chunks:
            del self.stored_X[0]
            del self.stored_y[0]
        # ________________________________________
        # Oversample when below ratio

        minority, majority = self.minority_majority_split(new_X, new_y, self.minority_name, self.majority_name)
        ratio = len(minority)/len(majority)
        
        if ratio < self.balance_ratio:
            new_X, new_y = self.oversampling.fit_resample(new_X, new_y)

        # ________________________________________
        # Evaluation clssifiers for new chunk
        self.clf_predict(X, y)

        # Train classifiers
        self.bagging(X, y, alpha=self.alpha)

    def bagging(self, X, y, alpha):
        weights = []
        new_X, new_y = [], []
        iter = len(self.stored_X)

        #set weight
        for tmp_X, tmp_y in zip(self.stored_X, self.stored_y):

            w_maj = exp((iter*alpha)/2)
            if self.iterator < self.delay:
                w_min = exp(((iter-self.min_param)*alpha)/2)
            else:
                w_min = exp((iter*alpha)/2)

            wr = np.where(tmp_y == 0, w_maj, w_min)
            weights.extend(wr)
            
            new_X.extend(tmp_X)
            new_y.extend(tmp_y)
            iter -= 1
        
        wr = np.where(y == 0, w_maj, w_min)
        weights.extend(wr)

        weights = np.array(weights)
        weights = weights / weights.sum()

        new_X.extend(X)
        new_y.extend(y)

        new_X = np.array(new_X)
        new_y = np.array(new_y)

        indicies = np.array(list(range(new_X.shape[0])))
        #print(self.ensemble_)
        for i in range(self.clf_num-len(self.ensemble_ )):
            
            #Select features
            num_features = max(1, int(new_X.shape[1] * self.beta))
            selected_features = np.random.choice(new_X.shape[1], num_features, replace=False)
            #selected_features = np.arange(new_X.shape[1])

            #weighted bagging
            if self.is_weighted:
                bag = np.random.choice(indicies, new_X.shape[0], replace=True, p=weights)
                #bag_size = int(0.7 * len(indicies))
                #bag = np.random.choice(indicies, bag_size, replace=True)
            else:
                bag = np.random.choice(indicies, new_X.shape[0], replace=True)
                #bag_size = int(0.7 * len(indicies))
                #bag = np.random.choice(indicies, bag_size, replace=True)

            # train classifier (use weighted bagging sample and then select random features)
            temp = new_X[bag]
            X_train = temp[:, selected_features]
            model = clone(self.base_estimator).fit(X_train, new_y[bag])
            
            # save classifier
            self.ensemble_.append((model, selected_features))
        #print(len(self.ensemble_))
        self.ensemble_ = np.array(self.ensemble_, dtype=object)
        self.iterator += 1

    def clf_predict(self, X, y):
        self.scores = np.array([])

        for clf in self.ensemble_:
            member_clf, feat = clf
            y_pred = member_clf.predict(X[:,feat])
            self.scores = np.append(self.scores, accuracy_score(y, y_pred))

        if self.iterator > 0:
            sorted_indices = np.argsort(self.scores)
            self.clf_weight = self.clf_weight[sorted_indices]
            self.ensemble_ = self.ensemble_[sorted_indices]
            self.ensemble_ = list(self.ensemble_[int(len(self.scores)*self.theta):]) #int(len(self.ensemble_)*self.theta):


    def ensemble_support_matrix(self, X):
        """Ensemble support matrix."""
        prediction = []
        for (member_clf, feat) in self.ensemble_:
            prediction.append(member_clf.predict_proba(X[:,feat]))
        return np.array(prediction)

    def predict_proba(self, X):
        esm = self.ensemble_support_matrix(X)
        average_support = np.mean(esm, axis=0)[:,1]
        return average_support

    def predict(self, X):
        """
        Predict classes for X.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            The training input samples.

        Returns
        -------
        y : array-like, shape (n_samples, )
            The predicted classes.
        """
        esm = self.ensemble_support_matrix(X)
        average_support = np.mean(esm, axis=0)
        prediction = np.argmax(average_support, axis=1)
        return prediction
    
    def minority_majority_split(self, X, y, minority_name, majority_name):
        """Returns minority and majority data

        Parameters
        ----------
        X : array-like, shape = [n_samples, n_features]
            The training input samples.
        y : array-like, shape = [n_samples]
            The target values.

        Returns
        -------
        minority : array-like, shape = [n_samples, n_features]
            Minority class samples.
        majority : array-like, shape = [n_samples, n_features]
            Majority class samples.
        """

        minority_ma = np.ma.masked_where(y == minority_name, y)
        minority = X[minority_ma.mask]

        majority_ma = np.ma.masked_where(y == majority_name, y)
        majority = X[majority_ma.mask]

        return minority, majority

    def minority_majority_name(self, y):
        """Returns the name of minority and majority class

        Parameters
        ----------
        y : array-like, shape = [n_samples]
            The target values.

        Returns
        -------
        minority_name : object
            Name of minority class.
        majority_name : object
            Name of majority class.
        """

        unique, counts = np.unique(y, return_counts=True)

        if counts[0] > counts[1]:
            majority_name = unique[0]
            minority_name = unique[1]
        else:
            majority_name = unique[1]
            minority_name = unique[0]

        return minority_name, majority_name