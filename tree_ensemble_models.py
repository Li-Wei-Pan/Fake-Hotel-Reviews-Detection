#!/usr/bin/env python
# coding: utf-8

# In[8]:


import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.pipeline import Pipeline
from nltk.corpus import stopwords
from sklearn.base import clone
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import f1_score, precision_score, accuracy_score, recall_score
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

# In[2]:


# load data
train_df = pd.read_csv('train.csv')
test_df = pd.read_csv('test.csv')
STOPWORDS = list(stopwords.words("english"))

# In[ ]:


X_train, y_train = train_df["Combined_Review"], train_df["source"]
X_test,  y_test  = test_df["Combined_Review"],  test_df["source"]
cv = StratifiedKFold(n_splits= 5, shuffle= True, random_state= 42)


# In[ ]:




# **RANDOM FOREST CLASSIFIER**

# In[11]:


rf_pipeline = Pipeline([
    ('vectorizer', CountVectorizer(
    )),
    ('top_k', SelectKBest(chi2, k=1000)),
    ('rf', RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

rf_pipeline.fit(X_train, y_train)


# In[17]:


param_rand_rf = {
    'vectorizer__min_df': [1, 2, 5],
    'vectorizer__ngram_range': [(1, 1), (1,2)],
    'top_k__k': [500, 1000, 'all'],

    'rf__n_estimators': [200, 500, 750],
    'rf__max_depth': [None, 20],
    'rf__min_samples_leaf': [1, 2],
    'rf__max_features': ['sqrt', 'log2', 0.05, 0.1],
    "vectorizer__stop_words": [None, STOPWORDS],
    'vectorizer__min_df': [ 1,2,5]
}

rand_rf = RandomizedSearchCV(
    rf_pipeline,
    param_rand_rf,
    n_iter= 60,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    verbose= 1,
     random_state = 42
)

rand_rf.fit(X_train, y_train)


# In[20]:


print(rand_rf.best_params_)
best_rf = rand_rf.best_estimator_


# In[21]:


y_pred_rf = best_rf.predict(X_test)
f1_rf = f1_score(y_test, y_pred_rf)
acc_rf = accuracy_score(y_test, y_pred_rf)
recall_rf = recall_score(y_test, y_pred_rf)
pre_rf= precision_score(y_test, y_pred_rf)
print('rf result')
print('f1',f1_rf)
print('-----')
print('accuracy: ', acc_rf)
print('-----')
print('recall:', recall_rf)
print('-----')
print('precision: ', pre_rf)
print('-----')

# save y_pred_rf for stat test
y_pred_rf_df = pd.DataFrame(y_pred_rf)
y_pred_rf_df.to_csv("data/y_pred_rf.csv", index=False)

res = pd.DataFrame(rand_rf.cv_results_)
res["stopwords"] = res["param_vectorizer__stop_words"].apply(
    lambda s: "kept" if s is None else "removed")
res = res.drop(columns=["params", "param_vectorizer__stop_words"])
res.to_csv("models/rf_cv_results.csv", index=False)

for sw, label in [(None, "kept"), (STOPWORDS, "removed")]:
    m = clone(best_rf).set_params(vectorizer__stop_words=sw)
    s = cross_val_score(m, X_train, y_train, cv=cv, n_jobs=-1)
    print(label, s.mean().round(4), s.std().round(4), s.round(4))

print(rand_rf.best_params_)

# print(best_rf.named_steps['rf'].feature_importances_)

joblib.dump(best_rf, 'models/rf_tree.joblib')
vec = best_rf.named_steps['vectorizer']
sel = best_rf.named_steps['top_k']
imp = best_rf.named_steps['rf'].feature_importances_
names = vec.get_feature_names_out()[sel.get_support()]

top = np.argsort(imp)[::-1][:5]
for n, v in zip(names[top], imp[top]):
    print(f"{n}: {v:.4f}", "(stopword)" if n in STOPWORDS else "")


# **GRADIENT BOOSTING CLASSIFIER**
# 

# In[27]:


gb_pipeline = Pipeline([
    ('vectorizer', CountVectorizer(
        min_df=2,
        max_df=0.95
    )),
    ('top_k', SelectKBest(chi2, k=1000)),
    ('gb', GradientBoostingClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# In[28]:


param_rand_gb = {
    'vectorizer__min_df': [1, 2, 5],
    'vectorizer__ngram_range': [(1, 1), (1, 2)],
    'top_k__k': [500, 1000, 'all'],

    'gb__n_estimators': [50, 100, 200],
    'gb__learning_rate': [0.05, 0.1],
    'gb__max_depth': [2, 3],
    'gb__min_samples_leaf': [1, 5],
    'gb__subsample': [0.8, 1.0],
    'vectorizer__stop_words': [None, STOPWORDS],
    'vectorizer__min_df': [ 1,2,5]
    
}

rand_gb = RandomizedSearchCV(
    gb_pipeline,
    param_rand_gb,
    n_iter=60,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1,
    random_state= 42
)

rand_gb.fit(X_train, y_train)


# In[ ]:


# print(rand_gb.best_params_)

best_gb = rand_gb.best_estimator_


# In[30]:


y_pred_gb = best_gb.predict(X_test)
f1_gb = f1_score(y_test, y_pred_gb)
acc_gb = accuracy_score(y_test, y_pred_gb)
recall_gb = recall_score(y_test, y_pred_gb)
pre_gb= precision_score(y_test, y_pred_gb)
print('gb result')
print('f1',f1_gb)
print('-----')
print('accuracy: ', acc_gb)
print('-----')
print('recall:', recall_gb)
print('-----')
print('precision: ', pre_gb)
print('-----')
# save y_pred_gb for stat test
y_pred_gb_df = pd.DataFrame(y_pred_gb)
y_pred_gb_df.to_csv("data/y_pred_gb_ct.csv", index=False)


res = pd.DataFrame(rand_gb.cv_results_)
res["stopwords"] = res["param_vectorizer__stop_words"].apply(
    lambda s: "kept" if s is None else "removed")
res = res.drop(columns=["params", "param_vectorizer__stop_words"])

for sw, label in [(None, "kept"), (STOPWORDS, "removed")]:
    m = clone(best_gb).set_params(vectorizer__stop_words=sw)
    s = cross_val_score(m, X_train, y_train, cv=cv, n_jobs=-1)
    print(label, s.mean().round(4), s.std().round(4), s.round(4))

# print(rand_gb.best_params_)

res.to_csv("models/gb_ct_cv.csv", index=False)


# print(best_gb.named_steps['gb'].feature_importances_)

joblib.dump(best_gb, 'models/gb_tree.joblib')

vec = best_gb.named_steps['vectorizer']
sel = best_gb.named_steps['top_k']
imp = best_gb.named_steps['gb'].feature_importances_
names = vec.get_feature_names_out()[sel.get_support()]

top = np.argsort(imp)[::-1][:5]
for n, v in zip(names[top], imp[top]):
    print(f"{n}: {v:.4f}", "(stopword)" if n in STOPWORDS else "")
