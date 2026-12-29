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

## 2. Prepare the data (once)

Skip this step if you only train on Kaggle and the team's Kaggle dataset (step 3) already exists.

1. Download the competition data and unzip it into `data/`:

   ```
   data/
     train/
     test/
     train_labels.csv
   ```

2. Pack the images. It must end with `ALL OK`; after that you can delete `data/train/` and `data/test/`.

   ```
   python scripts/repack.py
   ```

3. Only for the notebooks `01` and `02`:

   ```
   python scripts/image_features.py
   ```

The folds are already in `splits/folds.csv`. All tiles of one slide are in the same fold.

## 3. Create the Kaggle dataset (one person, once)

1. On Kaggle, create a new **private dataset** and upload these five files:

   ```
   data/memmap/train_images.npy
   data/memmap/train_index.parquet
   data/memmap/test_images.npy
   data/memmap/test_index.parquet
   data/train_labels.csv
   ```

2. Share it with the team in the dataset's settings.

## 4. Train on Kaggle

1. Push your changes to `main`. The notebook downloads the code from there.
2. Accept the rules on the competition page.
3. Import `notebooks/kaggle_train.ipynb` into Kaggle.
4. **Add Input**: the dataset from step 3.
5. Set **Accelerator** to GPU T4 x2 and **Internet** to on.
6. Create an API token in your Kaggle settings. Add it under **Add-ons → Secrets** as
   `KAGGLE_API_TOKEN` and tick its checkbox.
7. **Save Version → Save & Run All (Commit)**.

## 5. Save the results

From the finished version's **Output** tab:

1. Unzip `results.zip` into `results/`, then commit and push.
2. Download `asub-projekt/runs/<run>/best.pt` (the trained model) to the shared drive.

## Train locally (optional)

```
python src/train.py --model resnet18 --fold 0 --epochs 8
```

The results are written to `runs/`.
