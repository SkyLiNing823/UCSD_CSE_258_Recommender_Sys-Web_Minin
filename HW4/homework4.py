import gzip
import math
import numpy as np
import random
import sklearn
import string
from collections import defaultdict
from gensim.models import Word2Vec
from sklearn import linear_model
from dateutil import parser


def MSE(predictions, y):
    diffs = [(a-b)**2 for (a, b) in zip(predictions, y)]
    return sum(diffs)/len(diffs)


punctuation = set(string.punctuation)


def counts(dataset):
    # Your solution here
    unigramCounts = defaultdict(int)
    bigramCounts = defaultdict(int)
    for d in dataset:
        text = ''.join(
            [c for c in d['review_text'].lower() if c not in punctuation])
        words = text.split()
        for word in words:
            unigramCounts[word] += 1
        for i in range(len(words) - 1):
            bigramCounts[words[i] + ' ' + words[i+1]] += 1

    bothCounts = unigramCounts.copy()
    bothCounts.update(bigramCounts)

    sortedUnigrams = sorted(unigramCounts.items(),
                            key=lambda x: x[1], reverse=True)
    sortedBigrams = sorted(bigramCounts.items(),
                           key=lambda x: x[1], reverse=True)
    sortedBoth = sorted(bothCounts.items(), key=lambda x: x[1], reverse=True)

    mostCommonUnigrams = [word for word, _ in sortedUnigrams[:1000]]
    mostCommonBigrams = [word for word, _ in sortedBigrams[:1000]]
    mostCommonBoth = [word for word, count in sortedBoth[:1000]]
    # Return word lists. Bigrams should be strings with a space in the middle, e.g. "like this"
    return mostCommonUnigrams, mostCommonBigrams, mostCommonBoth


def feature(datum, wordId, wordSet, which):
    # "which" is one of "unigrams", "bigrams", or "both"
    feat = [0]*len(wordSet)

    # Your solution here
    text = ''.join(
        [c for c in datum['review_text'].lower() if c not in punctuation])
    words = text.split()
    if which != "bigrams":
        for word in words:
            if word in wordSet:
                feat[wordId[word]] += 1
    if which != "unigrams":
        for i in range(len(words) - 1):
            biword = words[i] + ' ' + words[i + 1]
            if biword in wordSet:
                feat[wordId[biword]] += 1
    # Do not include an offset term, it'll be done by the library
    return feat


def fitModel(wList, which, dataset):
    wordId = dict(zip(wList, range(len(wList))))
    wordSet = set(wList)
    X, y = [], []
    # Your solution here
    for datum in dataset:
        X.append(feature(datum, wordId, wordSet, which))
        y.append(datum['rating'])
    X = np.array(X)
    y = np.array(y)
    clf = linear_model.Ridge(alpha=1)
    clf.fit(X, y)
    predictions = clf.predict(X)
    mse = MSE(predictions, y)
    theta = [clf.intercept_] + list(clf.coef_)
    # clf = the model
    return clf, theta, predictions, mse


def DF(dataset, wordSet):
    df = defaultdict(int)

    # Dictionary of document frequencies for words in wordset. Convert to lower case and remove punctuation.
    for d in dataset:
        wordSelected = set()
        text = ''.join(
            [c for c in d['review_text'].lower() if c not in punctuation])
        words = text.split()
        for word in words:
            if word in wordSet and word not in wordSelected:
                df[word] += 1
                wordSelected.add(word)
    return df


def TF(query, wordSet):
    tf = defaultdict(int)

    # Dictionary of term frequencies for the query, and words in wordset.
    # Convert to lower case and remove punctuation.
    # TFs should be binary (i.e., 1 if the word is present), not counts
    queryText = ''.join(
        [c for c in query['review_text'].lower() if c not in punctuation])
    queryWords = queryText.split(' ')
    for word in queryWords:
        if word in wordSet:
            tf[word] = 1
    return tf


def TFIDF(query, df, dataset, wordSet):
    tf = TF(query, wordSet)
    tfidfQuery = [tf[w] * math.log2(len(dataset) / df[w])
                  for w in wordSet]
    return tfidfQuery


def Cosine(x1, x2):
    numer = 0
    norm1 = 0
    norm2 = 0
    for a1, a2 in zip(x1, x2):
        numer += a1*a2
        norm1 += a1**2
        norm2 += a2**2
    if norm1*norm2:
        return numer / math.sqrt(norm1*norm2)
    return 0


def similarities(query, dataset, wordSet):
    similarities = []

    # Vector of cosine similarity, review pairs.
    # Should preserve the ordering of the original dataset, though skipping the query review if present.
    df = DF(dataset, wordSet)
    tfidfQuery = TFIDF(query, df, dataset, wordSet)
    for datum in dataset:
        if datum == query:
            continue
        similarities.append(
            (Cosine(tfidfQuery, TFIDF(datum, df, dataset, wordSet)), datum))
    return similarities


def makeUserSentences(dataset):
    # For every user, make a "sentence" (a list of item IDs) containing their user history, ordered by time
    # dateutil.parser is available on the autograder if you want to use it to process temporal data
    # Returned value should be a list of lists of book_ids
    reviewsPerUser = defaultdict(list)
    for d in dataset:
        reviewsPerUser[d['user_id']].append(d)
    sentences = []
    for _, reviews in reviewsPerUser.items():
        reviews.sort(key=lambda x: parser.parse(x['date_added']))
        user_history = [r['book_id'] for r in reviews]
        sentences.append(user_history)
    return sentences


def makeWVmodel(sentences):
    random.seed(0)
    model10 = Word2Vec(sentences,
                       min_count=1,  # Words/items with fewer instances are discarded
                       vector_size=10,  # Model dimensionality
                       window=3,  # Window size
                       sg=1)  # Skip-gram model
    return model10


def predictRating(user, item, model10, ratingMean, itemAverages, reviewsPerUser):
    # reviewsPerUser maps a user ID to a list of their reviews
    # itemAverages contains the average rating for each item
    # ratingMean is the global average (all above provided by the runner)
    most_similar_book = model10.wv.similar_by_word(item)[0][0]
    return itemAverages[most_similar_book]


def betterPredictRating(user, item, model10, ratingMean, itemAverages, reviewsPerUser):
    # Fix the above function
    if item not in itemAverages:
        return ratingMean

    R_i_bar = itemAverages[item]

    if user not in reviewsPerUser:
        return R_i_bar

    userReviews = reviewsPerUser[user]
    numerator = 0
    denominator = 0
    alpha = 1
    for review_j in userReviews:
        item_j = review_j['book_id']
        if item_j == item:
            continue
        R_u_j = review_j['rating']
        R_j_bar = itemAverages.get(item_j, ratingMean)
        if item in model10.wv and item_j in model10.wv:
            Sim_i_j = model10.wv.similarity(item, item_j)
            abs_Sim_i_j = abs(Sim_i_j)
            numerator += (R_u_j - R_j_bar) * Sim_i_j
            denominator += abs_Sim_i_j
    if denominator == 0:
        return R_i_bar
    prediction = R_i_bar + (numerator / (denominator + alpha))

    return prediction
