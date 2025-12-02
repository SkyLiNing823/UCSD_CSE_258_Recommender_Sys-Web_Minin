from collections import defaultdict
import math
import scipy.optimize
import numpy
import string
from sklearn import linear_model
import random
import gzip


def readGz(path):
    for l in gzip.open(path, 'rt'):
        yield eval(l)


def readCSV(path):
    f = gzip.open(path, 'rt')
    f.readline()
    for l in f:
        u, b, r = l.strip().split(',')
        r = int(r)
        yield u, b, r


def Jaccard(s1, s2):
    numer = len(s1.intersection(s2))
    denom = len(s1.union(s2))
    if denom > 0:
        return numer/denom
    return 0


##################################################
# Rating prediction                              #
##################################################

def getGlobalAverage(trainRatings):
    # Return the average rating in the training set
    return sum(trainRatings) / len(trainRatings)


def trivialValidMSE(ratingsValid, globalAverage):
    # Compute and return the MSE of a trivial model that always returns the global mean computed above
    errors = []
    for u, b, r in ratingsValid:
        errors.append((globalAverage - r)**2)
    return sum(errors) / len(errors)


def alphaUpdate(ratingsTrain, alpha, betaU, betaI, lamb):
    # Update equation for alpha
    numerator = 0
    for u, i, r in ratingsTrain:
        numerator += r - betaU[u] - betaI[i]
    newAlpha = numerator / len(ratingsTrain)
    return newAlpha


def betaUUpdate(ratingsPerUser, alpha, betaU, betaI, lamb):
    # Update equation for betaU
    newBetaU = {}
    for u, arr in ratingsPerUser.items():
        numerator = 0
        for i, r in arr:
            numerator += r - (alpha + betaI[i])
        newBetaU[u] = numerator / (lamb + len(arr))
    return newBetaU


def betaIUpdate(ratingsPerItem, alpha, betaU, betaI, lamb):
    # Update equation for betaI
    newBetaI = {}
    for i, arr in ratingsPerItem.items():
        numerator = 0
        for u, r in arr:
            numerator += r - (alpha + betaU[u])
        newBetaI[i] = numerator / (lamb + len(arr))
    return newBetaI


def msePlusReg(ratingsTrain, alpha, betaU, betaI, lamb):
    # Compute the MSE and the mse+regularization term
    errors = []
    for u, i, r in ratingsTrain:
        errors.append((alpha + betaU[u] + betaI[i] - r) ** 2)
    mse = sum(errors) / len(errors)
    regularizer = 0
    for u in betaU:
        regularizer += betaU[u] ** 2
    for i in betaI:
        regularizer += betaI[i] ** 2
    return mse, mse + lamb*regularizer


def validMSE(ratingsValid, alpha, betaU, betaI):
    # Compute the MSE on the validation set
    errors = []
    for u, i, r in ratingsValid:
        errors.append((alpha + betaU.get(u, 0) + betaI.get(i, 0) - r) ** 2)
    validMSE = sum(errors) / len(errors)
    return validMSE


def goodModel(ratingsTrain, ratingsPerUser, ratingsPerItem, alpha, betaU, betaI):
    # Improve upon your model from the previous question (e.g. by running multiple iterations)
    lamb = 1
    N = 25
    for i in range(N):
        alpha = alphaUpdate(ratingsTrain, alpha, betaU, betaI, lamb)
        betaU = betaUUpdate(ratingsPerUser, alpha, betaU, betaI, lamb)
        betaI = betaIUpdate(ratingsPerItem, alpha, betaU, betaI, lamb)
    return alpha, betaU, betaI

##################################################
# Read prediction                                #
##################################################


def generateValidation(allRatings, ratingsValid):
    # Using ratingsValid, generate two sets:
    # readValid: set of (u,b) pairs in the validation set
    # notRead: set of (u,b') pairs, containing one negative (not read) for each row (u) in readValid
    # Both should have the same size as ratingsValid
    booksReadByUser = defaultdict(set)
    allBookIDs = set()
    for u, b, _ in allRatings:
        booksReadByUser[u].add(b)
        allBookIDs.add(b)
    allBookList = list(allBookIDs)
    readValid = set()
    notRead = set()
    for u, b, _ in ratingsValid:
        readValid.add((u, b))
        while True:
            b_prime = random.choice(allBookList)
            if b_prime not in booksReadByUser[u] and (u, b_prime) not in notRead:
                notRead.add((u, b_prime))
                break
    return readValid, notRead


def baseLineStrategy(mostPopular, totalRead):
    return1 = set()

    # Compute the set of items for which we should return "True"
    # This is the same strategy implemented in the baseline code for Assignment 1
    return1 = set()
    count = 0
    for ic, i in mostPopular:
        count += ic
        return1.add(i)
        if count > totalRead/2:
            break

    return return1


def improvedStrategy(mostPopular, totalRead):
    return1 = set()
    # Same as above function, just find an item set that'll have higher accuracy
    count = 0
    for ic, i in mostPopular:
        count += ic
        return1.add(i)
        if count > totalRead * 0.6:
            break
    return return1


def evaluateStrategy(res, readValid, notRead):

    # Compute the accuracy of a strategy which just returns "true" for a set of items (those in return1)
    # readValid: instances with positive label
    # notRead: instances with negative label
    TP = 0
    TN = 0
    for _, b in readValid:
        if b in res:
            TP += 1
    for _, b in notRead:
        if b not in res:
            TN += 1
    total_samples = len(readValid) + len(notRead)
    acc = (TP + TN) / total_samples
    return acc


def jaccardThresh(u, b, ratingsPerItem, ratingsPerUser):

    # Compute the similarity of the query item (b) compared to the most similar item in the user's history
    # Return true if the similarity is high or the item is popular
    maxSim = 0
    users_who_read_b = set([user for user, _ in ratingsPerItem[b]])
    for b_prime, _ in ratingsPerUser[u]:
        users_who_read_b_prime = set(
            [user for user, _ in ratingsPerItem[b_prime]])
        sim = Jaccard(users_who_read_b, users_who_read_b_prime)
        if sim > maxSim:
            maxSim = sim

    # Keep these thresholds as-is
    if maxSim > 0.013 or len(ratingsPerItem[b]) > 40:
        return 1
    return 0


def writePredictionsRead(ratingsPerItem, ratingsPerUser):
    predictions = open("predictions_Read.csv", 'w')
    for l in open("pairs_Read.csv"):
        if l.startswith("userID"):
            predictions.write(l)
            continue
        u, b = l.strip().split(',')
        pred = jaccardThresh(u, b, ratingsPerItem, ratingsPerUser)
        _ = predictions.write(u + ',' + b + ',' + str(pred) + '\n')

    predictions.close()

##################################################
# Category prediction                            #
##################################################


def featureCat(datum, words, wordId, wordSet):
    feat = [0]*len(words)

    # Compute features counting instance of each word in "words"
    # after converting to lower case and removing punctuation
    text = ''.join([ch for ch in datum['review_text'].lower()
                   if ch not in set(string.punctuation)])
    for word in text.split():
        if word in wordSet:
            idx = wordId[word]
            feat[idx] += 1
    feat.append(1)  # offset (put at the end)
    return feat


def betterFeatures(data):

    # Produce better features than those from the above question
    # Return matrix (each row is the feature vector for one entry in the dataset)
    NW = 1000
    wordCount = defaultdict(int)
    punctuation = set(string.punctuation)
    for d in data:
        r = ''.join([c for c in d['review_text'].lower()
                    if not c in punctuation])
        for w in r.split():
            wordCount[w] += 1
    counts = [(wordCount[w], w) for w in wordCount]
    counts.sort()
    counts.reverse()
    words = [x[1] for x in counts[:NW]]
    wordId = dict(zip(words, range(len(words))))
    wordSet = set(words)

    X = []
    for datum in data:
        X.append(featureCat(datum, words, wordId, wordSet))
    return X


def runOnTest(data_test, mod):
    Xtest = [featureCat(d) for d in data_test]
    pred_test = mod.predict(Xtest)


def writePredictionsCategory(pred_test):
    predictions = open("predictions_Category.csv", 'w')
    pos = 0

    for l in open("pairs_Category.csv"):
        if l.startswith("userID"):
            predictions.write(l)
            continue
        u, b = l.strip().split(',')
        _ = predictions.write(u + ',' + b + ',' + str(pred_test[pos]) + '\n')
        pos += 1

    predictions.close()
