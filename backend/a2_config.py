import config

# ---- output folders (all inside the project folder) ----
OUT_DIR = config.PROJECT_DIR / "outputs"
WEIGHTS_DIR = OUT_DIR / "weights"
PRED_DIR = OUT_DIR / "predictions"
FIG_DIR = OUT_DIR / "figures"
RESULTS_FILE = OUT_DIR / "results.csv"
SUMMARY_FILE = OUT_DIR / "technical_summary.md"

# ---- training (fixed seed => same result every run) ----
SEED = config.SEED
PRESET = "basic"            # preprocessing preset used everywhere
BATCH_SIZE = 16

BASELINE_EPOCHS = 15        # ResNet18 good/defect classifier (+ defect-type head)
BASELINE_LR = 3e-4

AE_EPOCHS = 60              # Convolutional Autoencoder (trained on GOOD images only)
AE_LR = 1e-3
AE_LATENT = 64
AE_SCORE_FRAC = 0.005       # image score = mean of the top 0.5% pixels of the anomaly map

PATCHCORE_RATIO = 0.10      # coreset size = 10% of all patches ...
PATCHCORE_MAX_BANK = 10000  # ... but never more than this many patches
MAP_SIGMA = 4               # gaussian smoothing of anomaly maps

# ---- decision logic ----
PRIMARY = "patchcore"       # "patchcore" | "ae" | "ensemble"  (the model that decides good/defect)
REVIEW_CONFIDENCE = 0.60    # decision confidence below this  -> human review (was 0.75: 61% of the images went to a human;
                            # check the value with a2_pipeline.review_sweep(), it prints the review rate for several values)
TYPE_REVIEW_CONFIDENCE = 0.50  # defect-type confidence below this -> human review
