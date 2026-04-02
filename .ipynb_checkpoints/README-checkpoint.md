Village Image Classification ML Project
Overview

This project implements an end-to-end machine learning solution for classifying field check-in images collected by the Raising The Village program. The project includes:

Task 1: Data Exploration & Preprocessing
Task 2: Model Building, Training & Evaluation
Task 3: RESTful API for Image Prediction
Task 4 (Optional): Docker Deployment

The dataset contains 9 categories of images with class imbalance, simulating real-world conditions.

Project Structure
project/
├── data/                  # Raw images in 9 category folders
├── notebooks/             # Task 1 & 2 notebooks
│   └── image_classification.ipynb
├── model/                 # Trained model weights
│   └── best_model.pth
├── app/                   # Task 3 API code
│   ├── main.py            # FastAPI server
│   ├── predict.py         # Model inference
│   ├── model_loader.py    # Model loading
│   └── utils.py           # Image preprocessing helpers
├── requirements.txt       # Python dependencies
├── Dockerfile             # Optional container deployment
└── README.md              # Project documentation
Setup & Installation
Clone the repository:
git clone https://github.com/username/village-image-classifier.git
cd village-image-classifier
Create a conda environment (recommended for Windows):
conda create -n ml_env python=3.10
conda activate ml_env
Install dependencies:
conda install numpy pandas matplotlib scikit-learn pillow -c conda-forge
conda install pytorch torchvision torchaudio cpuonly -c pytorch
pip install fastapi uvicorn

Note: If you encounter build errors (e.g., pyradiomics), use:

conda install -c conda-forge pyradiomics
Running Tasks
Task 1: Data Exploration & Pipeline
Open the notebook:
jupyter notebook notebooks/image_classification.ipynb
Perform:
Dataset exploration (class balance, missing files)
Train / Validation / Test split
Data augmentation
Preprocessing pipeline
Task 2: Model Training & Evaluation
Run the training cells in the same notebook or a separate script.
The model used: ResNet18 (pretrained=False)
Training includes:
Cross-entropy loss
Adam optimizer
Data augmentation (Resize, RandomFlip, ToTensor)
Model checkpoint saved in: model/best_model.pth
Evaluation outputs:
Accuracy, Confusion Matrix, Qualitative Examples
Task 3: REST API
Navigate to project root:
cd village-image-classifier
Run the FastAPI server:
uvicorn app.main:app --reload
Open the API in your browser:
http://127.0.0.1:8000/docs
Upload an image to get predictions.
Sample response:
{
  "category": "poultry-house",
  "confidence": 0.84,
  "status": "success"
}
Assumptions & Design Decisions
Dataset is imbalanced; used data augmentation to improve model generalization.
Chose ResNet18 for a good balance between performance and training speed.
API built with FastAPI for production-ready deployment with automatic documentation.
Model checkpointing allows resuming training or serving predictions without retraining.
Docker used for containerized deployment, optional for CI/CD pipeline in production.
All code is structured for modularity: notebooks for experimentation, scripts for production API.
Further Notes
Future improvements:
Handle GPU training for faster model convergence.
Implement class-weighting or oversampling to mitigate imbalance.
Add CI/CD pipeline for automated testing and deployment.
Monitor API performance and implement logging.