# src

One script per task. `python run_all.py` runs them all in order. Add your roll number to the first line of each script.

- `common.py`: seeds, features, pipeline, plots and the experiment log
- `project_make_dataset.py`: the original project's data generator, copied without changes
- `task1_data.py`: Steps 1.5 and 1.6, and the checksum for Step 3.1
- `task2_eda.py`: Steps 2.1 to 2.4

- Step 3.1: Seal the test set (SHA-256) | `task3_prep.py`
- Step 3.2: Impute and treat outliers | `task3_prep.py`
- Step 3.3: Encode and scale | `task3_prep.py`
- Step 3.4: New features and binning | `task3_prep.py`
- Step 3.5: Pipeline with ColumnTransformer | `task3_prep.py`
- Step 3.6: Show a leak changes the score | `task3_prep.py`
- Step 4.1: Dummy model | `task4_scratch.py`
- Step 4.2: How the model predicts and learns, on paper | explained in the report; the work on paper is yours to do
- Step 4.3: Model in NumPy | `task4_scratch.py`
- Step 4.4: Learning evidence | `task4_scratch.py`
- Step 4.5: Compare with scikit-learn | `task4_scratch.py`
- Step 4.6: Score both versions | `task4_scratch.py`
- Step 5.1: Fit in the pipeline and report metrics | `task5_evaluate.py`
- Step 5.2: Residuals, or hand-built confusion matrix and curves | `task5_evaluate.py`
- Step 5.3: Vary the model settings | `task5_evaluate.py`
- Step 5.4: Interpret the model | `task5_evaluate.py`
- Step 6.1: Single split against 5-fold CV | `task6_tuning.py`
- Step 6.2: Validation curve and learning curve | `task6_tuning.py`
- Step 6.3: Grid search and random search | `task6_tuning.py`
- Step 6.4: Tuning outside the pipeline; final model | `task6_tuning.py`
- Step 7.1: k-Means, k = 2 to 8 | `task7_unsupervised.py`
- Step 7.2: Cluster label as a feature | `task7_unsupervised.py`
- Step 7.3: PCA and t-SNE | `task7_unsupervised.py`
- Step 7.4: DBSCAN | `task7_unsupervised.py`
- Step 8.1: Keras network | `task8_keras.py`
- Step 8.2: Dropout and learning rates | `task8_keras.py`
- Step 8.3: Same network in PyTorch | `task8_torch.py`
- Step 8.4: Network against assigned model | `task8_torch.py`
- Step 8.5: Load Fashion-MNIST, five classes | `task8_cnn.py`
- Step 8.6: Define the CNN, shapes on paper | `task8_cnn.py`; the shapes on paper are yours to do
- Step 8.7: Train the CNN on the laptop | `task8_cnn.py`
- Step 8.8: Train on Colab GPU | `notebooks/step8_8_colab_gpu.ipynb`, still to be run on Colab
- Step 8.9: Transfer learning with ResNet18 | `task8_cnn.py`
- Step 8.10: Test results and mistakes | `task8_cnn.py`
- Step 9.1: Score the test set once | `task9_test.py`
- Step 9.2: Error analysis | `task9_test.py`
- Step 9.3: Limits, ethics, deployment | in the report
