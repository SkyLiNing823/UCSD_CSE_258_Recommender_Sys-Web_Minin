from collections import defaultdict
from sklearn import linear_model
import numpy as np
import math

# Question 1


def getMaxLen(dataset):
    # Find the longest review (number of characters)
    maxLen = max(len(datum['review_text']) for datum in dataset)
    return maxLen


def featureQ1(datum, maxLen):
    # Feature vector for one data point
    return [1, len(datum['review_text']) / maxLen]


def Q1(dataset):
    # Implement...
    maxLen = getMaxLen(dataset)
    X, y = [], []
    for datum in dataset:
        X.append(featureQ1(datum, maxLen))
        y.append(datum['rating'])
    X, y = np.array(X), np.array(y)
    theta = np.linalg.inv(X.T @ X) @ X.T @ y
    y_hat = X @ theta
    MSE = np.mean((y - y_hat) ** 2)
    return theta, MSE


# Question 2


def featureQ2(datum, maxLen):
    # Implement (should be 1, length feature, day feature, month feature)
    res = [1, len(datum['review_text'])/maxLen]
    from datetime import datetime
    dt = datetime.strptime(datum['date_added'], '%a %b %d %H:%M:%S %z %Y')
    weekday = dt.weekday()
    weekday_onehot = [0] * 6
    if weekday > 0:
        weekday_onehot[weekday - 1] = 1
    res.extend(weekday_onehot)
    month = dt.month
    month_onehot = [0] * 11
    if month - 1 > 0:
        month_onehot[month - 2] = 1
    res.extend(month_onehot)
    return res


def Q2(dataset):
    # Implement (note MSE should be a *number*, not e.g. an array of length 1)
    maxLen = getMaxLen(dataset)
    X2, Y2 = [], []
    for datum in dataset:
        X2.append(featureQ2(datum, maxLen))
        Y2.append(datum['rating'])
    X2, Y2 = np.array(X2), np.array(Y2)
    theta = np.linalg.inv(X2.T @ X2) @ X2.T @ Y2
    Y2_hat = X2 @ theta
    MSE2 = np.mean((Y2 - Y2_hat) ** 2)
    return X2, Y2, MSE2


# Question 3

def featureQ3(datum, maxLen):
    # Implement
    res = [1, len(datum['review_text'])/maxLen]
    from datetime import datetime
    dt = datetime.strptime(datum['date_added'], '%a %b %d %H:%M:%S %z %Y')
    res.append(dt.weekday())
    res.append(dt.month)
    return res


def Q3(dataset):
    # Implement
    maxLen = getMaxLen(dataset)
    X3, Y3 = [], []
    for datum in dataset:
        X3.append(featureQ3(datum, maxLen))
        Y3.append(datum['rating'])
    X3, Y3 = np.array(X3), np.array(Y3)
    theta = np.linalg.inv(X3.T @ X3) @ X3.T @ Y3
    Y3_hat = X3 @ theta
    MSE3 = np.mean((Y3 - Y3_hat) ** 2)
    return X3, Y3, MSE3


# Question 4

def Q4(dataset):
    # Implement
    maxLen = getMaxLen(dataset)
    train = dataset[:len(dataset) // 2]
    test = dataset[len(dataset) // 2:]
    X_train_2, X_train_3, y_train_2, y_train_3 = [], [], [], []
    for datum in train:
        X_train_2.append(featureQ2(datum, maxLen))
        X_train_3.append(featureQ3(datum, maxLen))
        y_train_2.append(datum['rating'])
        y_train_3.append(datum['rating'])
    X_train_2, X_train_3, y_train_2, y_train_3 = np.array(X_train_2), np.array(
        X_train_3), np.array(y_train_2), np.array(y_train_3)
    X_test_2, X_test_3, y_test_2, y_test_3 = [], [], [], []
    for datum in test:
        X_test_2.append(featureQ2(datum, maxLen))
        X_test_3.append(featureQ3(datum, maxLen))
        y_test_2.append(datum['rating'])
        y_test_3.append(datum['rating'])
    X_test_2, X_test_3, y_test_2, y_test_3 = np.array(X_test_2), np.array(
        X_test_3), np.array(y_test_2), np.array(y_test_3)
    theta2 = np.linalg.inv(
        X_train_2.T @ X_train_2) @ X_train_2.T @ y_train_2
    Y_test_hat_2 = X_test_2 @ theta2
    test_mse2 = float(np.mean((y_test_2 - Y_test_hat_2)**2))
    theta3 = np.linalg.inv(
        X_train_3.T @ X_train_3) @ X_train_3.T @ y_train_3
    Y_test_hat_3 = X_test_3 @ theta3
    test_mse3 = float(np.mean((y_test_3 - Y_test_hat_3)**2))
    return test_mse2, test_mse3


# Question 5

def featureQ5(datum):
    # Implement
    return [1, len(datum['review/text'])]


def Q5(dataset, feat_func):
    # Implement
    X, y = [], []
    for datum in dataset:
        X.append(feat_func(datum))
        y.append(datum['review/overall'] >= 4)
    X, y = np.array(X), np.array(y)
    LR = linear_model.LogisticRegression(class_weight='balanced')
    LR.fit(X, y)
    y_hat = LR.predict(X)
    TP = np.sum((y_hat == 1) & (y == 1))
    TN = np.sum((y_hat == 0) & (y == 0))
    FP = np.sum((y_hat == 1) & (y == 0))
    FN = np.sum((y_hat == 0) & (y == 1))
    FNR = FN / (TP + FN) if (TP + FN) > 0 else 0
    FPR = FP / (TN + FP) if (TN + FP) > 0 else 0
    BER = 0.5 * (FNR + FPR)
    return TP, TN, FP, FN, BER


# Question 6

def Q6(dataset):
    # Implement
    X, y = [], []
    for datum in dataset:
        X.append(featureQ5(datum))
        y.append(datum['review/overall'] >= 4)
    X, y = np.array(X), np.array(y)
    LR = linear_model.LogisticRegression(class_weight='balanced')
    LR.fit(X, y)
    proba = LR.predict_proba(X)[:, 1]
    K = [1, 100, 1000, 10000]
    precs = []
    sorted_idx = np.argsort(-proba)
    for k in K:
        topK_idx = sorted_idx[:k]
        precision = np.sum(y[topK_idx]) / k
        precs.append(precision)
    return precs

# Question 7


def featureQ7(datum):
    # Implement (any feature vector which improves performance over Q5)
    features = [1]
    features.append(len(datum['review/text']))
    features.append(datum['beer/ABV'])
    features.append(datum['review/appearance'])
    features.append(datum['review/palate'])
    features.append(datum['review/taste'])
    features.append(datum['review/aroma'])
    all_styles = ['Altbier', 'American Adjunct Lager', 'American Amber / Red Ale', 'American Amber / Red Lager', 'American Barleywine', 'American Black Ale', 'American Blonde Ale', 'American Brown Ale', 'American Dark Wheat Ale', 'American Double / Imperial IPA', 'American Double / Imperial Pilsner', 'American Double / Imperial Stout', 'American IPA', 'American Malt Liquor', 'American Pale Ale (APA)', 'American Pale Lager', 'American Pale Wheat Ale', 'American Porter', 'American Stout', 'American Strong Ale', 'American Wild Ale', 'Baltic Porter', 'Belgian Dark Ale', 'Belgian IPA', 'Belgian Pale Ale', 'Belgian Strong Dark Ale', 'Belgian Strong Pale Ale', 'Berliner Weissbier', 'BiÃ¨re de Garde', 'Black & Tan', 'Bock', 'Braggot', 'California Common / Steam Beer', 'Chile Beer', 'Cream Ale', 'Czech Pilsener', 'Doppelbock', 'Dortmunder / Export Lager', 'Dubbel', 'Dunkelweizen', 'Eisbock', 'English Barleywine', 'English Bitter', 'English Brown Ale', 'English Dark Mild Ale', 'English India Pale Ale (IPA)',
                  'English Pale Ale', 'English Pale Mild Ale', 'English Porter', 'English Stout', 'English Strong Ale', 'Euro Dark Lager', 'Euro Pale Lager', 'Euro Strong Lager', 'Extra Special / Strong Bitter (ESB)', 'Flanders Oud Bruin', 'Flanders Red Ale', 'Foreign / Export Stout', 'Fruit / Vegetable Beer', 'German Pilsener', 'Hefeweizen', 'Herbed / Spiced Beer', 'Irish Dry Stout', 'Irish Red Ale', 'Keller Bier / Zwickel Bier', 'Kristalweizen', 'KÃ¶lsch', 'Lambic - Fruit', 'Lambic - Unblended', 'Light Lager', 'Low Alcohol Beer', 'Maibock / Helles Bock', 'Milk / Sweet Stout', 'Munich Dunkel Lager', 'Munich Helles Lager', 'MÃ¤rzen / Oktoberfest', 'Oatmeal Stout', 'Old Ale', 'Pumpkin Ale', 'Quadrupel (Quad)', 'Rauchbier', 'Russian Imperial Stout', 'Rye Beer', 'Saison / Farmhouse Ale', 'Schwarzbier', 'Scotch Ale / Wee Heavy', 'Scottish Ale', 'Scottish Gruit / Ancient Herbed Ale', 'Smoked Beer', 'Tripel', 'Vienna Lager', 'Weizenbock', 'Wheatwine', 'Winter Warmer', 'Witbier']
    style_onehot = [0] * len(all_styles)
    style_onehot[all_styles.index(datum['beer/style'])] = 1
    features.extend(style_onehot)
    return features
