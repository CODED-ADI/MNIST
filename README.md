# MNIST Digit Classifier — by Aditya Raj (hex)

hi! I’m a 1st year b.tech student and this is my small project to teach myself ML/DL. I’m building a model that looks at a 28×28 grayscale image of a handwritten digit (0–9) and tries to guess the number. I tried to keep it simple, clean, and something I can actually explain to my friends.

what this does (in plain words)
- loads the MNIST dataset (60k train, 10k test, images are 28×28 gray).
- shows some sample images so we get a feel of the data.
- normalizes pixel values (0–255 → 0–1) and adds a channel dimension for CNNs.
- trains a very basic baseline (like logistic regression / tiny MLP) just to see a starting accuracy.
- then trains a small CNN (2 conv blocks + dense layers) to get ~98–99% accuracy.
- saves the model + some plots (like confusion matrix, a few mistakes, and training curves).

why I’m doing this
- MNIST is like “hello world” for deep learning. It’s not too hard and helps me learn the steps: data → EDA → preprocessing → baseline → CNN → results.
- I want a neat notebook that I can run top to bottom without errors.

how to run (local only)
- create a virtual environment (recommended):
  - python -m venv .venv
  - .venv\Scripts\activate
  - pip install --upgrade pip
  - pip install -r requirements.txt
- launch jupyter and run the notebook:
  - jupyter notebook
  - open notebooks/01_mnist_baseline.ipynb and run cells in order

alternative (anaconda)
- conda create -n mnist python=3.10 -y
- conda activate mnist
- pip install -r requirements.txt
- jupyter notebook
- open notebooks/01_mnist_baseline.ipynb

project folders (simple and small)
- data/                (empty; for any extra data if needed)
- notebooks/           (main place I work in)
  - 01_mnist_baseline.ipynb
- models/              (saved model files)
- reports/
  - figures/           (plots like sample images, confusion matrix, etc.)
- README.md            (this file)
- about.md             (a bit more detail on what/why)

notes from me
- I set a random seed to try to keep things reproducible (so results are similar each run).
- I tried to comment things in the notebook the way I think about them.
- if something breaks, I usually check:
  - shapes: CNNs want (N, 28, 28, 1)
  - labels: integers for sparse categorical cross-entropy
  - normalization: divide by 255.0

target
- test accuracy around 98–99% with the small CNN.
- save a few helpful outputs: training curves, confusion matrix, a gallery of mistakes.

that’s it. it’s not fancy, just my clean attempt. if you find issues or have tips, I’m happy to learn :)
