"""Streaming TRAIN-only hashed character TF-IDF and regularized logistic learning."""
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


def vectorizer(config):
    return HashingVectorizer(analyzer='char', ngram_range=tuple(config['hashing_ngram_range']),
        n_features=config['hashing_features'], alternate_sign=False, lowercase=False, norm=None, dtype=np.float32)


def fit_idf(urls, hasher, batch_size):
    frequencies = np.zeros(hasher.n_features, dtype=np.int64)
    for start in range(0, len(urls), batch_size):
        values = hasher.transform(urls[start:start + batch_size]); values.sum_duplicates()
        frequencies += np.bincount(values.indices, minlength=hasher.n_features)
    return (np.log((1 + len(urls)) / (1 + frequencies)) + 1).astype(np.float32)


def transform(urls, hasher, idf):
    values = hasher.transform(urls).tocsr(); values.sum_duplicates()
    np.log(values.data, out=values.data); values.data += 1
    values.data *= idf[values.indices]
    return normalize(values, norm='l2', copy=False)


def predict(payload, urls, batch_size=4096):
    chunks = []
    for start in range(0, len(urls), batch_size):
        values = transform(urls[start:start + batch_size], payload['hasher'], payload['idf'])
        chunks.append(payload['classifier'].predict_proba(values)[:, 1])
    return np.concatenate(chunks)
