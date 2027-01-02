# ASUB — Histopathologic Cancer Detection

Predict whether the centre 32×32 region of a 96×96 lymph-node tile contains tumour tissue.
Data: [Kaggle competition](https://www.kaggle.com/competitions/histopathologic-cancer-detection)
(220,025 training and 57,458 test tiles).

## 1. Get the code

```
git clone https://github.com/djurgec/asub-projekt.git
cd asub-projekt
conda create -n asub python=3.11 -y
conda activate asub
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy pandas pyarrow pillow opencv-python-headless scikit-learn "albumentations<2" timm h5py tqdm matplotlib jupyterlab
```

## 2. Train on Kaggle


1. Push your changes to `main`. The notebook downloads the code from there.
2. Accept the rules on the competition page.
3. Import `notebooks/kaggle_train.ipynb` into Kaggle.
4. **Add Input**: ASUB projekt dataset.
5. Set **Accelerator** to GPU T4 x2 and **Internet** to on.
6. Create an API token in your Kaggle settings. Add it under **Add-ons → Secrets** as
   `KAGGLE_API_TOKEN` and tick its checkbox.
7. **Save Version → Save & Run All (Commit)**.

## 3. Save the results

From the finished version's **Output** tab:

1. Download `results.zip` and extract it directly into the `asub-projekt` folder. It fills `results/` and `runs/`.
2. Commit and push `results/` and `runs/`. Git skips the trained models (`best.pt`); share those through the shared drive.

## Work locally (optional)

1. Download our Kaggle dataset and place the files like this:

   ```
   data/
     train_labels.csv
     memmap/
       train_images.npy
       train_index.parquet
       test_images.npy
       test_index.parquet
   ```

2. Train a model. The results are written to `runs/`.

   ```
   python src/train.py --model resnet18 --fold 0 --epochs 8
   ```

The folds are in `splits/folds.csv`. All tiles of one slide are in the same fold.
The packed files were made from the competition images with `scripts/repack.py`.
