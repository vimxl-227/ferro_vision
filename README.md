# FerroVision 🔧🤖

### Deep Learning for Predictive Maintenance & Industrial Visual Quality Inspection

FerroVision is an industrial deep-learning project that combines **Remaining Useful Life (RUL) prediction** with **automated casting defect detection**. It explores both sensor-based prognostics and image-based manufacturing quality inspection.

The project includes tabular regression using an Artificial Neural Network (ANN), sequence modeling with SimpleRNN and LSTM, and image classification using a custom CNN and transfer-learning models.

---

## 📌 Project Objectives

- Estimate an engine's Remaining Useful Life (RUL) from sensor and operational data.
- Use sequence models to learn degradation patterns across operating cycles.
- Detect defective vs. normal cast components from images.
- Compare model performance using appropriate evaluation metrics.
- Save trained models for potential integration into an application.

## 🧠 Project Tracks

### 1. RUL Regression — ANN

A feed-forward Artificial Neural Network predicts RUL from a per-cycle sensor snapshot and operational settings.

**Metrics:** MAE, MSE, RMSE, and R².

### 2. RUL Time-Series Forecasting — RNN & LSTM

Sensor records are grouped by engine and converted into sliding windows of historical cycles. SimpleRNN and LSTM models predict RUL from these sequences.

**Metrics:** MAE, MSE, RMSE, and R².

### 3. Casting Defect Classification — CNN & Transfer Learning

Images of cast components are classified into **Defective** and **Normal** categories. Three models are trained and compared:

- Custom CNN built from convolution, pooling, batch-normalization, and dense layers
- VGG16 transfer-learning model
- MobileNet transfer-learning model

**Metrics:** Accuracy, Precision, Recall (and visualized training curves/confusion matrix where generated in the notebook).

---

## 📂 Datasets

### Turbofan Engine Degradation Dataset

Multivariate run-to-failure engine sensor data recorded over operating cycles. Each engine degrades over time, and the target is Remaining Useful Life (RUL).

- Approximate project brief size: 60,000+ rows × 27 columns
- Fields include engine ID, cycle, operational settings, sensor readings, and RUL target
- Used for ANN regression and RNN/LSTM sequence prediction

### Casting Product Image Dataset

Top-view images of cast components categorized as defective or normal.

| Split | Images | Normal | Defective |
|---|---:|---:|---:|
| Training | 5,306 | 2,300 | 3,006 |
| Validation | 1,327 | 575 | 752 |
| Test | 715 | 262 | 453 |
| **Total** | **7,348** | **3,137** | **4,211** |

The original training data was divided into training and validation subsets. The test set was reserved for final evaluation.

> **Dataset note:** The datasets are not included in this repository. Obtain them from their original sources and place them in the appropriate local folders. Check licensing and usage requirements before redistributing data.

---

## 🛠️ Technologies

- Python
- TensorFlow / Keras
- NumPy, Pandas
- Scikit-learn
- Matplotlib, Seaborn
- Jupyter Notebook
- CNN, ANN, SimpleRNN, LSTM
- Transfer Learning (VGG16, MobileNet)
- Streamlit (application work/integration)
- Git & GitHub

---

## 📊 Results

### RUL Prediction

Results below are taken from the uploaded ANN/RNN/LSTM notebook evaluation outputs.

| Model | MAE ↓ | MSE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|---:|
| ANN | 42.3151 | 3,082.4756 | 55.5200 | 0.6082 |
| SimpleRNN | 44.6452 | 3,384.3479 | 58.1751 | 0.5022 |
| LSTM | **39.0232** | **2,745.6558** | **52.3990** | 0.5962 |

**Result:** LSTM achieved the lowest MAE, MSE, and RMSE among the three reported model evaluations. ANN achieved the highest reported R². These metrics should be interpreted together rather than treating one model as best on every metric.

### Image Classification

Test-set metrics from the CNN notebook:

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| Custom CNN | 88.11% | 98.68% | 82.34% |
| VGG16 | **99.44%** | **100.00%** | 99.12% |
| MobileNet | **99.44%** | 99.34% | **99.78%** |

**Result:** VGG16 and MobileNet tied on test accuracy in the recorded evaluation. VGG16 had the highest precision, while MobileNet had the highest recall. The preferred model depends on the inspection objective—for example, recall is important when minimizing missed defective items.

> Results are from the uploaded notebook outputs and can vary with dataset splits, training configuration, preprocessing, and hardware. Re-run the notebooks to reproduce them. These are experimental results, not production guarantees.

---

## 🗂️ Repository Structure

A suggested repository layout for organizing the notebooks, datasets, saved models, and app code:

```text
FerroVision/
├── README.md
├── requirements.txt
├── notebooks/
│   ├── ANN_and_RNN_LSTM.ipynb
│   └── CNN.ipynb
├── data/                         # Keep datasets out of Git if large/private
│   ├── turbofan/
│   └── casting/
│       ├── train/
│       ├── validation/
│       └── test/
├── models/                        # Export/copy trained model artifacts here
│   ├── ann_model.h5
│   ├── custom_cnn_model.h5
│   ├── vgg16_model.h5
│   └── mobilenet_model.keras
├── app/                            # Optional application implementation
│   └── streamlit_app.py
└── .gitignore
```

This is a recommended organization; notebook paths and model export locations may need to be updated to match it.

---

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/FerroVision.git
cd FerroVision
```

### 2. Create and activate a virtual environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

If you are running the notebooks in Google Colab, install the dependencies in a Colab cell as needed and configure your dataset paths.

### 4. Configure dataset paths

The notebooks currently use Google Colab/Drive-style paths in places. Update the path variables to match your local environment or mount your Google Drive in Colab.

### 5. Open the notebooks

```bash
jupyter notebook
```

Run the notebooks in order, ensuring the datasets are available and the paths are correctly configured.

---

## 📓 Notebooks

| Notebook | Purpose |
|---|---|
| `ANN_and_RNN_LSTM.ipynb` | Data loading, preprocessing, ANN-based RUL regression, sequence preparation, RNN and LSTM training, and evaluation |
| `CNN.ipynb` | Casting-image preprocessing and augmentation, custom CNN training, VGG16 and MobileNet transfer learning, test evaluation, and model saving |

---

## 💾 Model Artifacts

The CNN notebook exports the following models in its current implementation:

- `custom_cnn_model.h5`
- `vgg16_model.h5`
- `mobilenet_model.keras`

The ANN notebook saves an ANN model as `ann_model.h5`. Review the notebooks for the current export paths and save additional RNN/LSTM artifacts if needed before app integration.

---

## 📈 Evaluation Approach

- **Regression:** MAE, MSE, RMSE, and R² to assess RUL prediction error and fit.
- **Image classification:** Accuracy, Precision, and Recall; confusion-matrix visualization is included in the CNN notebook workflow.
- Training and validation curves are used to monitor model learning and generalization.
- Keep the test set separate from training and validation for final model evaluation.

---

## 🚀 Application / Deployment

The project brief proposes a Streamlit interface for exploring data and making predictions. Application integration can expose:

- RUL prediction from engine operating and sensor inputs
- Image upload and defective/normal classification
- Model evaluation and exploratory visualizations

The uploaded notebooks contain Streamlit-related code/work, but this README does not claim a complete, production-ready multi-page application unless the application files are added and tested in the repository.

---

## 🔮 Future Improvements

- Add a reproducible data-preparation pipeline and centralized configuration.
- Save and version all trained models, including RNN and LSTM checkpoints.
- Tune sequence length, model architectures, and learning rates systematically.
- Add class-wise metrics, F1-score, and robust confusion-matrix reporting for image models.
- Investigate generalization, data leakage, and threshold selection for defect detection.
- Build and test a complete multi-page Streamlit application.
- Add automated tests, experiment tracking, and model-version documentation.
- Document dataset sources, licenses, and exact preprocessing choices.

---

## 👩‍💻 Author

### **VIMALRAJ S** 
Deep Learning | Predictive Maintenance | Computer Vision | Industrial Analytics

> Update the author name, repository URL, dataset-source links, and any app instructions before publishing this README to GitHub.

---

## ⭐ If you find this project useful

Feel free to star the repository and explore the notebooks. Contributions, suggestions, and feedback are welcome!
