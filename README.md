# 📊 Financial Sentiment Analysis

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](COLAB_LINK)
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange?logo=scikitlearn)
![License](https://img.shields.io/badge/License-MIT-green.svg)
[![CI](https://github.com/halukcansarioz/Financial-Sentiment-Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/halukcansarioz/Financial-Sentiment-Analysis/actions/workflows/ci.yml)

---

This project focuses on **Financial Sentiment Analysis** using Machine Learning and Transformer-based NLP models. The goal is to classify financial texts into **Positive**, **Neutral**, and **Negative** sentiment categories.

![Financial Sentiment Analysis Preview](Financial-Sentiment-Analysis.png)

🚀 **Live Demo:** [haluk-financial-sentiment.streamlit.app](https://haluk-financial-sentiment.streamlit.app/)

---

# 📑 Table of Contents

- [About the Project](#about-the-project)
- [Features](#features)
- [Technologies & Methods Used](#technologies--methods-used)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Results](#results)
- [Contributing](#contributing)
- [Contact](#contact)
- [License](#license)

---

# 📖 About the Project

Financial sentiment plays a crucial role in investment decisions and market forecasting.

This project combines multiple financial sentiment datasets and evaluates both traditional machine learning approaches and transformer-based language models.

### Dataset Sources

- Financial PhraseBank
- Twitter Financial News Sentiment
- FiQA Sentiment Classification

### Objectives

- Financial text classification
- NLP preprocessing
- Feature engineering
- Machine Learning model comparison
- FinBERT fine-tuning
- Explainable AI analysis

## Pipeline Architecture

Financial text preprocessing -> FinBERT / ML classification -> Explainability (XAI / LIME) -> Streamlit demo interface.

```mermaid
flowchart LR
    A[Financial Text Datasets] --> B[Text Preprocessing & TF-IDF]
    B --> C[ML Classification Models]
    B --> D[FinBERT Transformer]
    C --> E[Sentiment Prediction]
    D --> E
    E --> F[LIME Explainable AI XAI]
```

---


---

# ✨ Features

✅ Financial Text Cleaning

✅ Sentiment Classification

✅ TF-IDF Feature Extraction

✅ KeyBERT Keyword Extraction

✅ VADER Sentiment Scoring

✅ Machine Learning Models

✅ FinBERT Fine-Tuning

✅ Hyperparameter Optimization

✅ LIME Explainability

✅ Data Visualization

---

# 🛠 Technologies & Methods Used

| Technology | Purpose |
|------------|---------|
| Python | Core Programming Language |
| Pandas | Data Analysis |
| NumPy | Numerical Computing |
| NLTK | NLP Preprocessing |
| Scikit-Learn | Machine Learning |
| PyTorch | Deep Learning |
| Hugging Face Transformers | FinBERT Training |
| KeyBERT | Keyword Extraction |
| VADER | Sentiment Features |
| Optuna | Hyperparameter Optimization |
| LIME | Explainable AI |
| Matplotlib | Visualization |
| Seaborn | Statistical Visualization |

---

# ⚙️ Installation

### Clone Repository 

```bash
git clone https://github.com/halukcansarioz/Financial-Sentiment-Analysis.git
cd Financial-Sentiment-Analysis
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🚀 Usage

Run the notebook in Google Colab:

```bash
Finansal_Metinlerde_Duygu_Analizi.ipynb
```



---

# 🌐 Interactive Web Demo

You can run the interactive **FinBERT & LIME** Streamlit web demo locally or deploy it for free on **Streamlit Community Cloud** or **Hugging Face Spaces**.

### Run Locally

```bash
pip install -r requirements-demo.txt
streamlit run app.py
```

### Deploy for Free

- **Streamlit Community Cloud:**
  1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
  2. Click **New app**, select `halukcansarioz/Financial-Sentiment-Analysis` (`main` branch), and set **Main file path** to `app.py`.
  3. Click **Deploy!** (specify `requirements-demo.txt` or copy its dependencies to `requirements.txt`).

- **Hugging Face Spaces:**
  1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) and select **Streamlit** as the Space SDK.
  2. Upload `app.py` and `requirements-demo.txt` (rename to `requirements.txt` in the Space).
  3. The app will build and launch automatically.

---

# 📂 Project Structure

```text
Financial-Sentiment-Analysis/
│
├── .github/workflows/
├── .gitignore
├── CHANGELOG.md
├── Financial-Sentiment-Analysis.png
├── Finansal_Metinlerde_Duygu_Analizi.ipynb
├── LICENSE
├── README.md
├── app.py
├── requirements-demo.txt
└── requirements.txt
```

---

# 📈 Results

The project evaluates:

- Logistic Regression
- Linear SVM
- Voting Classifier
- FinBERT

Metrics used:

- Accuracy
- Precision
- Recall
- F1 Score

Additional analysis:

- Confusion Matrix
- Error Analysis
- LIME Explanations
- t-SNE Visualization

---

# 🤝 Contributing

Contributions, bug reports and feature requests are welcome.

1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to your branch
5. Open a Pull Request

---

## Author & Contact

- **Haluk Can Sarıöz** — System & Test Engineer @ TÜBİTAK BİLGEM
- **Portfolio:** [halukcansarioz.github.io](https://halukcansarioz.github.io/)
- **LinkedIn:** [halukcan-sarıöz](https://www.linkedin.com/in/halukcan-sar%C4%B1%C3%B6z/)
- **GitHub:** [@halukcansarioz](https://github.com/halukcansarioz)
- **X:** [@OzHalukcan](https://x.com/OzHalukcan)
- **Email:** [halukcansarioz19@gmail.com](mailto:halukcansarioz19@gmail.com)

---

# 📜 License

This project is licensed under the MIT License.

 
