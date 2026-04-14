# Intel Image Classification with CNN

This project implements a complete image classification pipeline for the
Intel Image Classification dataset using two deep learning frameworks:
PyTorch and TensorFlow.

## Dataset

Download the Intel Image Classification dataset from Kaggle:
https://www.kaggle.com/datasets/puneet6060/intel-image-classification

## Features

- **PyTorch CNN model:** custom CNN1 architecture with 3 convolutional blocks.
- **TensorFlow CNN model:** equivalent Sequential architecture.
- **Web interface:** Flask web application to classify images using either model.
- **GPU support:** automatically uses CUDA when available.
- **CLI configuration:** adjust learning rate, epochs, and model via command-line arguments.

## Installation

**Prerequisite:** ensure you have Python 3.12+ and Conda installed.

1. **Create a Conda environment** (done only once):
```bash
   conda create --name aims_cv python=3.12
```

2. **Activate the environment** (needed every time):
```bash
   conda activate aims_cv
```

3. **Install dependencies** (done only once):
```bash
   pip install -r requirements.txt
```

## Usage

### Train the PyTorch model
```bash
python main.py --mode train --epochs 10 --lr 0.001 --cuda
```

### Evaluate the PyTorch model
```bash
python main.py --mode eval --cuda
```

### Train the TensorFlow model
```bash
python tf_model.py
```

### Launch the web application
```bash
python app.py
```

Then open your browser at: http://127.0.0.1:5000

## Results

| Model      | Train Accuracy | Test Accuracy |
|------------|---------------|---------------|
| PyTorch    | 84.39%        | 84.63%        |
| TensorFlow | 92.62%        | 82.50%        |

## Author

**Fatoumata BAH**
AIMS Senegal — Master in Computer Security
April 2026