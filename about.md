# About This Project — MNIST Digit Classifier

Author: Aditya Raj (hex), B.Tech CSE — 1st Year

Hi! This is my mini project to learn ML/DL by building a handwritten digit classifier on the classic MNIST dataset. The goal is simple: look at a 28×28 grayscale image (a digit 0–9) and predict the correct number with high accuracy.

What I built
- A clean, end-to-end pipeline in a single Jupyter notebook.
- Starts from loading the dataset, does EDA, preprocessing, trains a baseline MLP, then a small CNN.
- Evaluates with accuracy, confusion matrix, and shows some misclassified digits.
- Saves the best model and all reports/figures into organized folders.

Why MNIST?
- MNIST is the “hello world” of deep learning. It’s small, clean, and perfect to learn the steps of a typical vision workflow:
  data → EDA → preprocessing → baseline → CNN → evaluation → saving artifacts.

Dataset
- 60,000 training images and 10,000 testing images.
- Each image is 28×28 pixels, grayscale.
- Labels are integers 0–9.

How it works (quick view)
1) Load MNIST from Keras.
2) EDA: sample grid + class counts.
3) Preprocess: normalize pixels to [0,1], add channel dimension (28,28,1).
4) Baseline: a tiny MLP to get a starting accuracy number.
5) CNN: small architecture with EarlyStopping + ModelCheckpoint.
6) Evaluate: test accuracy, confusion matrix, misclassified gallery.
7) Save:
   - Best model → models/mnist_cnn_best.keras
   - Metrics → reports/final_metrics.json
   - Figures → reports/figures/

Results snapshot
- Test accuracy (latest run): ~0.9908 (≥ 98% target met)
- Full precision/recall/F1 are stored in reports/classification_report.txt
- Figures saved in reports/figures/:
  - sample_grid.png
  - training_curves.png
  - confusion_matrix.png
  - misclassified_gallery.png
  - class_counts.csv

Repository layout
- data/                (empty placeholder for optional data)
- notebooks/
  - 01_mnist_baseline.ipynb
- models/
  - mnist_cnn_best.keras
  - label_map.json
- reports/
  - final_metrics.json
  - classification_report.txt
  - history.json
  - figures/
    - sample_grid.png
    - training_curves.png
    - confusion_matrix.png
    - misclassified_gallery.png
    - class_counts.csv
- README.md
- about.md (this file)

How to run (local)
1) Create and activate a virtual environment:
   - python -m venv .venv
   - .venv\Scripts\activate  (Windows)
2) Install dependencies:
   - pip install --upgrade pip
   - pip install -r requirements.txt
3) Launch Jupyter and run:
   - jupyter notebook
   - open notebooks/01_mnist_baseline.ipynb and run all cells in order

Notes and tips (from hex)
- Shapes matter! CNNs expect (N, 28, 28, 1).
- Use integer labels for sparse categorical cross-entropy (no one-hot needed).
- Always normalize pixel values by dividing by 255.0.
- EarlyStopping + ModelCheckpoint help prevent overfitting and save the best model automatically.
- Set random seeds to make runs more reproducible.

Future ideas
- Try BatchNorm, small augmentations, or a slightly deeper CNN.
- Explore Fashion-MNIST or EMNIST next.
- Convert the final model to a small demo app (e.g., Streamlit).
