# Twitter Bot Detection Using Machine Learning and Network Features

This project focuses on identifying bot accounts on Twitter by combining **natural language processing (NLP) techniques** with **graph-based network features** to improve classification performance.

The goal is to build a robust bot detection system that captures both **linguistic patterns in tweets** and **structural relationships between accounts**.

---

## Dataset

- Source: Hugging Face: `hf://datasets/airt-ml/twitter-human-bots/twitter_human_bots_dataset.csv`
- Labeled Twitter accounts classified as **human** or **bot**
- Includes tweet text and account-related attributes

---

## Text Preprocessing and Exploratory Analysis

- Text cleaned and normalized using **NLTK**:
  - Lowercasing
  - Removal of punctuation and special characters
  - Stopword removal
  - Tokenization
- Generated **WordClouds** for human and bot tweets to visualize differences in language

---

## Feature Engineering

### Word Embeddings

- Trained **Word2Vec** on tweet corpus
- Converted each tweet into dense vector representations
- Aggregated embeddings into fixed-length feature vectors per account

### Graph-Based Network Features

- Constructed similarity graph between users
- Calculated **centrality measures**:
  - Degree Centrality
  - Betweenness Centrality
  - Closeness Centrality
- Added these features to the dataset, enhancing model performance

---

## Models Trained

- Bernoulli Naive Bayes (BNB)
- Gaussian Naive Bayes (GNB)
- Random Forest
- XGBoost (**final model**)

---

## Results

- **Accuracy:** 82.78%
- **Precision:** 84.52%
- **F1 Score:** 88.90%

The combination of **Word2Vec embeddings** and **centrality-based network features** contributed to the improved performance of XGBoost.

---

## Tech Stack

- Python
- Pandas, NumPy
- NLTK
- Gensim (Word2Vec)
- Scikit-learn
- XGBoost
- NetworkX
- Matplotlib / Seaborn
- Google Colab

---

## Key Learnings

- Combining **text-based features** with **network-based features** improves bot detection
- Use of **centrality measures** enhances the richness of features
- End-to-end ML pipeline: preprocessing → feature engineering → model training → evaluation

---

## Future Work

- Explore additional graph-based features
- Test other word embedding techniques or larger corpus
- Optimize model hyperparameters further
- Build a real-time inference pipeline for live Twitter data

---

## Author

**Vinay Upadhyay**  
B.E. in Computer Science and Engineering, SLIET Longowal  
Interests: Machine Learning, Data Science, Algorithms, Social Network Analysis
