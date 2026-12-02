# IoT Attack Classification Using InceptionV3 Fine-Tuning

## Overview
This project builds a multi-class classification model for an IoT attack dataset using TensorFlow/Keras and transfer learning with **InceptionV3** pretrained on ImageNet. The notebook loads a sample of 100,000 records, preprocesses the features, converts each feature vector into a small image representation, and trains a classifier to predict the dataset's `label`.

> **Important:** This notebook treats tabular feature vectors as images so they can be processed by InceptionV3. This is an experimental representation; InceptionV3 was originally designed for image data, so its suitability for tabular IoT traffic features should be evaluated against tabular baselines.

## Workflow
1. **Load data:** Read `/content/train.csv` and sample 100,000 rows with `random_state=42`.
2. **Separate features and labels:** Use every column except `label` as input features and `label` as the target.
3. **Pad features:** Add three zero-valued columns. The code expects the resulting feature vector to contain 49 values, which can be reshaped into a `7 × 7` grid.
4. **Encode labels:** Apply `LabelEncoder` and convert labels to one-hot vectors.
5. **Split data:** Create an 80% training / 20% test split with `random_state=42`.
6. **Scale features:** Fit `MinMaxScaler` on the training features and apply the same scaler to the test features.
7. **Convert vectors to images:** Reshape each 49-feature vector into `7 × 7 × 1`, resize to `299 × 299`, convert grayscale to three channels, and apply InceptionV3 preprocessing.
8. **Build the model:** Load InceptionV3 with ImageNet weights and without its original classification head.
9. **Fine-tune:** Freeze the first 249 InceptionV3 layers, allow later layers to train, and freeze all Batch Normalization layers.
10. **Add classifier head:** Global Average Pooling, Batch Normalization, Dense(256, ReLU), Batch Normalization, Dropout(0.3), Dense(128, ReLU), Batch Normalization, Dropout(0.3), and a final softmax layer.
11. **Train:** Use Adam (`learning_rate=0.0001`) and categorical cross-entropy for up to 40 epochs. Reduce the learning rate when validation loss plateaus and stop early if it does not improve.
12. **Review curves:** Plot training/validation accuracy and loss.
13. **Save model:** Save the trained model as `iot_fineTune.keras`.

## Model Architecture
- **Base:** InceptionV3 (`weights='imagenet'`, `include_top=False`, input shape `299 × 299 × 3`)
- **Pooling:** Global Average Pooling 2D
- **Classifier:** Dense layers with 256 and 128 ReLU units
- **Regularization:** Batch Normalization and Dropout (0.3)
- **Output:** Softmax with one unit per class in the dataset

## Requirements
The notebook uses:
- Python
- pandas
- NumPy
- TensorFlow / Keras
- scikit-learn
- Matplotlib

Install the core dependencies with:

```bash
pip install pandas numpy tensorflow scikit-learn matplotlib
```

## Dataset Setup
The notebook expects a CSV file at `/content/train.csv`, which is a typical Google Colab path. Upload or mount your dataset at that location, or update the path in the first data-loading cell.

The CSV must:
- Contain a column named `label`.
- Contain numeric feature columns that can be converted to `float32`.
- Have a feature count that, after adding three padding columns, equals 49 (that is, 46 original feature columns), because the notebook reshapes the vector to `7 × 7`.

## Run the Notebook
1. Open the notebook in Google Colab or Jupyter with the dependencies installed.
2. Make the dataset available at `/content/train.csv` (or update the path).
3. Run the cells in order.
4. Review the accuracy and loss plots.
5. The trained model is saved as `iot_fineTune.keras`.

## Training Configuration
| Setting | Value |
|---|---|
| Sample size | 100,000 rows |
| Train/test split | 80% / 20% |
| Random state | 42 |
| Image input size | 299 × 299 × 3 |
| Batch size | 64 |
| Optimizer | Adam |
| Initial learning rate | 0.0001 |
| Loss | Categorical cross-entropy |
| Maximum epochs | 40 |
| Dropout | 0.3 |
| Saved model | `iot_fineTune.keras` |

## Notes and Limitations
- The notebook uses the test split as `validation_data` during training. For a rigorous final evaluation, create a separate validation set and keep an untouched test set for final reporting.
- No final test metrics, confusion matrix, precision, recall, or F1-score are computed in the notebook; the plots show training and validation accuracy/loss only.
- The expected input feature count is fixed by the `7 × 7` reshape. Update padding/reshaping if the dataset has a different number of feature columns.
- The exact IoT attack classes and dataset source are not specified in the notebook; refer to the dataset documentation for label meanings.
- Consider comparing this image-based transfer-learning approach with standard tabular models such as Random Forest, XGBoost/LightGBM, or a fully connected neural network.

## Future Improvements
- Add a separate validation set and reserve the test set for final evaluation.
- Report accuracy, precision, recall, F1-score, and a confusion matrix.
- Save the fitted `LabelEncoder` and `MinMaxScaler` alongside the model for consistent inference.
- Add a prediction/inference example that applies exactly the same preprocessing used during training.
- Benchmark against tabular classification baselines.

## License
No license is specified in the notebook. Add a license file if you intend to publish or distribute the project.
