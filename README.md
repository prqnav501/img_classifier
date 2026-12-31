# Image Classifier (PyTorch ResNet-18)

A local end-to-end image classification and batch-sorting pipeline built with PyTorch and transfer learning (ResNet-18).

## Project Structure

img_classifier/
├── data/
│   ├── train/          # Labeled training images (e.g., cats/, dogs/)
│   └── val/            # Labeled validation images (same class folders)
├── inbox/              # Drop unsorted images here for batch classification
├── sorted_out/         # Auto-populated output (cats/, dogs/, uncertain/)
├── check_images.py     # Validates images before training
├── train.py            # Two-stage ResNet-18 training (frozen backbone -> fine-tune)
├── predict.py          # Single-image inference
├── sort_inbox.py       # Batch inference with confidence threshold
├── model.pt            # Saved model weights (gitignored)
├── .gitignore
└── requirements.txt    # Optional environment snapshot


ResNet-18 (Residual Network, 18 layers) is a convolutional neural network (CNN) architecture designed to recognize images without losing signal as the network gets deeper. In your img_classifier project, it acts as the visual feature extractor behind train.py, predict.py, and sort_inbox.py
