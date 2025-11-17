# Fake News Detection (TF-IDF + Classical ML + Streamlit + GCP)

Live App: [https://streamlit-fakenews-520504040466.us-central1.run.app](https://streamlit-fakenews-520504040466.us-central1.run.app)

---

## Project Summary

This project implements a fake news detection system using classical machine learning algorithms trained on the LIAR dataset. The trained model is deployed via Streamlit and hosted on Google Cloud Run through a Docker container.

---

## Tech Stack

* **Language**: Python 3.11
* **NLP Preprocessing**: spaCy
* **ML Models**: SVM, Logistic Regression, Naive Bayes (Scikit-Learn)
* **Vectorization**: TF-IDF (uni-gram + bi-gram)
* **Frontend**: Streamlit
* **Deployment**: Docker + Google Artifact Registry + Google Cloud Run

---

## Dataset

**Name**: LIAR Dataset (ACL 2017)

**Labels**:

* true
* mostly-true
* half-true
* barely-true
* false
* pants-fire

**Source**: [https://www.cs.ucsb.edu/~william/data/liar_dataset.zip](https://www.cs.ucsb.edu/~william/data/liar_dataset.zip)

---

## Folder Structure

```
fakenews-ml-app/
├── app/
│   └── streamlitapp.py
├── data/
│   └── raw/
├── models/
│   ├── best_model.pkl
│   └── tfidf_vectorizer.pkl
├── src/
│   ├── data.py
│   ├── preprocessing.py
│   ├── train.py
│   └── explain.py
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## Features

* End-to-end pipeline: data loading → preprocessing → training → evaluation → prediction
* Multi-class classification using TF-IDF and SVM
* Preprocessing via spaCy (lemmatization, stopwords, etc.)
* Model interpretability with top predictive words
* Streamlit web app with user input
* Dockerized deployment on Google Cloud Run

---

## 🌐 Try the App

Visit the deployed site:
**[https://streamlit-fakenews-520504040466.us-central1.run.app](https://streamlit-fakenews-520504040466.us-central1.run.app)**

Enter any political or social statement to get a predicted truth rating.

---

## Run Locally

### Clone and Install

```bash
git clone <repo-url>
cd fakenews-ml-app
pip install -r requirements.txt
```

### Prepare Dataset

* Place `train.tsv`, `test.tsv`, `valid.tsv` from LIAR dataset into `data/raw/`

### Run Training

```bash
python -m src.train
```

### Explain Model

```bash
python -m src.explain
```

### Launch UI

```bash
streamlit run app/streamlitapp.py
```

---

## Build Docker Image

```bash
docker build -t streamlit-fakenews .
```

## Deploy to Google Cloud Run

### Authenticate Docker

```bash
gcloud auth configure-docker us-central1-docker.pkg.dev
```

### Tag & Push

```bash
docker tag streamlit-fakenews us-central1-docker.pkg.dev/fakenews-ml-app/streamlit-repo/streamlit-fakenews:latest

docker push us-central1-docker.pkg.dev/fakenews-ml-app/streamlit-repo/streamlit-fakenews:latest
```

### Deploy

```bash
gcloud run deploy streamlit-fakenews \
  --image=us-central1-docker.pkg.dev/fakenews-ml-app/streamlit-repo/streamlit-fakenews:latest \
  --platform=managed \
  --region=us-central1 \
  --allow-unauthenticated
```

---

## Output Examples

### Accuracy (Validation): ~25% (Multi-class baseline)

### Top Predictive Words:

* **true**: compensation, average wage, family year
* **false**: million illegal, debunk, repeal amendment
* **pants-fire**: muslim, protest, stimulus create

---

## Author

**Anushka Maheshwari**
Machine Learning | NLP | Cloud Deployment

---

## Show Support

* Give a star on GitHub
* Share your feedback
* Deploy your own version using this template
