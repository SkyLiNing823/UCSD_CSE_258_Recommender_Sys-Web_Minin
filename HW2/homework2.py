from collections import defaultdict
from sklearn import linear_model
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import math


def feat(d, catID, maxLength, includeCat=True, includeReview=True, includeLength=True):
    feat = []
    if includeCat:
        # My implementation is modular such that this one function concatenates all three features together,
        # depending on which are selected
        one_hot = [0] * len(catID)
        if d['beer/style'] in catID:
            beer_id = catID[d['beer/style']]
            one_hot[beer_id] = 1
        feat += one_hot
    if includeReview:
        #
        feat += [d['review/appearance'], d['review/aroma'],
                 d['review/palate'], d['review/taste'], d['review/overall']]
    if includeLength:
        #
        feat.append(len(d['review/text']) / maxLength)
    return feat + [1]


def pipeline(reg, catID, dataTrain, dataValid, dataTest, includeCat=True, includeReview=True, includeLength=True):
    mod = linear_model.LogisticRegression(C=reg, class_weight='balanced')

    maxLength = max([len(d['review/text']) for d in dataTrain])

    Xtrain = [feat(d, catID, maxLength, includeCat,
                   includeReview, includeLength) for d in dataTrain]
    Xvalid = [feat(d, catID, maxLength, includeCat,
                   includeReview, includeLength) for d in dataValid]
    Xtest = [feat(d, catID, maxLength, includeCat, includeReview,
                  includeLength) for d in dataTest]

    yTrain = [d['beer/ABV'] > 7 for d in dataTrain]
    yValid = [d['beer/ABV'] > 7 for d in dataValid]
    yTest = [d['beer/ABV'] > 7 for d in dataTest]

    # (1) Fit the model on the training set
    # (2) Compute validation BER
    # (3) Compute test BER
    mod.fit(Xtrain, yTrain)
    valid_pred, test_pred = mod.predict(Xvalid), mod.predict(Xtest)
    vBER = 1 - balanced_accuracy_score(yValid, valid_pred)
    tBER = 1 - balanced_accuracy_score(yTest, test_pred)
    return mod, vBER, tBER


def Q1(catID, dataTrain, dataValid, dataTest):
    # No need to modify this if you've implemented the functions above
    mod, validBER, testBER = pipeline(
        10, catID, dataTrain, dataValid, dataTest, True, False, False)
    return mod, validBER, testBER


def Q2(catID, dataTrain, dataValid, dataTest):
    mod, validBER, testBER = pipeline(
        10, catID, dataTrain, dataValid, dataTest, True, True, True)
    return mod, validBER, testBER


def Q3(catID, dataTrain, dataValid, dataTest):
    # Your solution here...
    mod, validBER, testBER = 0, float('inf'), 0
    for c in [0.001, 0.01, 0.1, 1, 10]:
        #
        m, vBER, tBER = pipeline(
            c, catID, dataTrain, dataValid, dataTest, True, True, True)
        if vBER < validBER:
            mod, validBER, testBER = m, vBER, tBER
    # Return the validBER and testBER for the model that works best on the validation set
    return mod, validBER, testBER


def Q4(C, catID, dataTrain, dataValid, dataTest):
    mod, validBER, testBER_noCat = pipeline(
        C, catID, dataTrain, dataValid, dataTest, False, True, True)
    mod, validBER, testBER_noReview = pipeline(
        C, catID, dataTrain, dataValid, dataTest, True, False, True)
    mod, validBER, testBER_noLength = pipeline(
        C, catID, dataTrain, dataValid, dataTest, True, True, False)
    return testBER_noCat, testBER_noReview, testBER_noLength


def Jaccard(s1, s2):
    # Implement
    return len(s1.intersection(s2)) / len(s1.union(s2))


def mostSimilar(i, N, usersPerItem):
    # Implement...
    similarities = []
    for j, users_j in usersPerItem.items():
        if j == i:
            continue
        similarity = Jaccard(usersPerItem[i], users_j)
        similarities.append((similarity, j))
    similarities.sort(reverse=True)
    # Should be a list of (similarity, itemID) pairs
    return similarities[:N]


def MSE(y, ypred):
    # Implement...
    return sum((y_i - ypred_i) ** 2 for y_i, ypred_i in zip(y, ypred)) / len(y)


def getMeanRating(dataTrain):
    # Implement...
    return sum(d['star_rating'] for d in dataTrain) / len(dataTrain)


def getUserAverages(itemsPerUser, ratingDict):
    # Implement (should return a dictionary mapping users to their averages)
    userAverages = {}
    for user, items in itemsPerUser.items():
        ratings = [ratingDict[(user, item)] for item in items]
        userAverages[user] = sum(ratings) / len(ratings)
    return userAverages


def getItemAverages(usersPerItem, ratingDict):
    # Implement...
    itemAverages = {}
    for item, users in usersPerItem.items():
        ratings = [ratingDict[(user, item)] for user in users]
        itemAverages[item] = sum(ratings) / len(ratings)
    return itemAverages


def predictRating(user, item, ratingMean, reviewsPerUser, usersPerItem, itemsPerUser, userAverages, itemAverages):
    # Solution for Q6, should return a rating
    if item not in itemAverages:
        return ratingMean
    if user not in itemsPerUser:
        return itemAverages[item]
    numerator, denominator = 0, 0
    for j in itemsPerUser[user]:
        if j == item:
            continue
        sim = Jaccard(usersPerItem[item], usersPerItem[j])
        R_uj = None
        for r in reviewsPerUser[user]:
            if r['product_id'] == j:
                R_uj = r['star_rating']
                break
        numerator += (R_uj - itemAverages[j]) * sim
        denominator += sim
    return itemAverages[item] + numerator / denominator if denominator != 0 else itemAverages[item]


def predictRatingQ7(user, item, ratingMean, reviewsPerUser, usersPerItem, itemsPerUser, userAverages, itemAverages):
    # Your solution here
    user_avg = userAverages.get(user, ratingMean)
    item_avg = itemAverages.get(item, ratingMean)
    return 0.5 * (user_avg + item_avg)
