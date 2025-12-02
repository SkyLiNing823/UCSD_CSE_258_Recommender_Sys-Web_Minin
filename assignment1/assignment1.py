import gzip
from collections import defaultdict
import random
import gzip
from sklearn import linear_model
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def readGz(path):
    for l in gzip.open(path, 'rt'):
        yield eval(l)


def readCSV(path):
    f = gzip.open(path, 'rt')
    f.readline()
    for l in f:
        u, b, r = l.strip().split(',')
        r = int(r)
        yield (u, b, r)

##################################################
# Rating prediction                              #
##################################################


allRatings = []

for u, b, r in readCSV("train_Interactions.csv.gz"):
    allRatings.append((u, b, r))

ratingsTrain = allRatings
ratingsPerUser = defaultdict(list)
ratingsPerItem = defaultdict(list)
for u, b, r in ratingsTrain:
    ratingsPerUser[u].append((b, r))
    ratingsPerItem[b].append((u, r))

trainRatings = [r for _, _, r in ratingsTrain]
globalAverage = sum(trainRatings) / len(trainRatings)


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


def RatingPredictionModel(ratingsTrain, ratingsPerUser, ratingsPerItem, alpha, betaU, betaI, lamb, N):
    # Improve upon your model from the previous question (e.g. by running multiple iterations)
    for _ in range(N):
        alpha = alphaUpdate(ratingsTrain, alpha, betaU, betaI, lamb)
        betaU = betaUUpdate(ratingsPerUser, alpha, betaU, betaI, lamb)
        betaI = betaIUpdate(ratingsPerItem, alpha, betaU, betaI, lamb)
    return alpha, betaU, betaI


lamb = 5
N = 100

betaU = {}
betaI = {}
for u in ratingsPerUser:
    betaU[u] = 0
for b in ratingsPerItem:
    betaI[b] = 0
alpha = globalAverage
alpha, betaU, betaI = RatingPredictionModel(
    ratingsTrain, ratingsPerUser, ratingsPerItem, alpha, betaU, betaI, lamb, N)

predictions = open("predictions_Rating.csv", 'w')
for l in open("pairs_Rating.csv"):
    if l.startswith("userID"):
        # header
        predictions.write(l)
        continue
    u, i = l.strip().split(',')
    pred = alpha + betaU.get(u, 0) + betaI.get(i, 0)
    pred = min(pred, 5)
    pred = max(pred, 1)
    predictions.write(u + ',' + i + ',' + str(pred) + '\n')

predictions.close()

print('Rating prediction ends')

##################################################
# Read prediction                                #
##################################################


def Jaccard(s1, s2):
    numer = len(s1.intersection(s2))
    denom = len(s1.union(s2))
    if denom > 0:
        return numer/denom
    return 0


def jaccardThresh(u, b, ratingsPerItem, ratingsPerUser):

    # Compute the similarity of the query item (b) compared to the most similar item in the user's history
    # Return true if the similarity is high or the item is popular
    if len(ratingsPerItem[b]) > 35:
        return 1

    if u not in ratingsPerUser:
        return 0

    maxSim = 0
    users_who_read_b = set([user for user, _ in ratingsPerItem[b]])
    for b_prime, _ in ratingsPerUser[u]:
        users_who_read_b_prime = set(
            [user for user, _ in ratingsPerItem[b_prime]])
        sim = Jaccard(users_who_read_b, users_who_read_b_prime)
        if sim > maxSim:
            maxSim = sim

    return 1 if maxSim > 0.013 else 0


predictions = open("predictions_Read.csv", 'w')
for l in open("pairs_Read.csv"):
    if l.startswith("userID"):
        predictions.write(l)
        continue
    u, b = l.strip().split(',')
    pred = jaccardThresh(u, b, ratingsPerItem, ratingsPerUser)
    _ = predictions.write(u + ',' + b + ',' + str(pred) + '\n')

predictions.close()

print('Read prediction ends')

##################################################
# Category prediction                            #
##################################################

data = []
for d in readGz("train_Category.json.gz"):
    data.append(d)

split_point = int(len(data) * 0.9)
train_data = data[:split_point]
valid_data = data[split_point:]

X_train_text = [d['review_text'] for d in train_data]
y_train = [d['genreID'] for d in train_data]
X_valid_text = [d['review_text'] for d in valid_data]
y_valid = [d['genreID'] for d in valid_data]

best_acc = 0
best_C = 1.0
best_ngram = (1, 1)
for C_val in [0.1, 1, 10]:
    for ngram_range in [(1, 1), (1, 2)]:
        vectorizer = TfidfVectorizer(
            max_features=50000, ngram_range=ngram_range)
        vectorizer.fit(X_train_text)
        X_train_feat = vectorizer.transform(X_train_text)
        X_valid_feat = vectorizer.transform(X_valid_text)
        mod = linear_model.LogisticRegression(
            C=C_val, max_iter=1000, solver='liblinear')
        mod.fit(X_train_feat, y_train)
        acc = mod.score(X_valid_feat, y_valid)
        if acc > best_acc:
            best_acc = acc
            best_C = C_val
            best_ngram = ngram_range
print('best C: ', best_C, ' best ngram: ', best_ngram)
X_all_text = [d['review_text'] for d in data]
y_all = [d['genreID'] for d in data]
vectorizer = TfidfVectorizer(max_features=50000, ngram_range=best_ngram)
vectorizer.fit(X_all_text)
X_all_feat = vectorizer.transform(X_all_text)
mod = linear_model.LogisticRegression(
    C=best_C, max_iter=1000, solver='liblinear')
mod.fit(X_all_feat, y_all)
genre_counts = defaultdict(int)
for g_id in y_all:
    genre_counts[g_id] += 1
most_common_category = max(genre_counts, key=genre_counts.get)
test_reviews_dict = {}
for d in readGz("test_Category.json.gz"):
    test_reviews_dict[d['review_id']] = d

predictions = open("predictions_Category.csv", 'w')
predictions.write("userID,reviewID,prediction\n")
for l in open("pairs_Category.csv"):
    if l.startswith("userID"):
        continue
    u, r_id = l.strip().split(',')

    if r_id in test_reviews_dict:
        datum = test_reviews_dict[r_id]
        feat_vec = vectorizer.transform([datum['review_text']])
        pred = mod.predict(feat_vec)[0]
    else:
        pred = most_common_category
    predictions.write(f"{u},{r_id},{pred}\n")

predictions.close()

print('Category prediction ends')
