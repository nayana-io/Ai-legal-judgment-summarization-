# Outcome prediction (optional module)

NyayaSaar uses pretrained models for everything except this one optional feature: predicting whether an appeal or
petition is **allowed** or **dismissed**.

1. Get ILDC (see `../docs/DATA.md`). You need the CSV of documents with labels.
2. Fine-tune on a GPU (free Colab or Kaggle is enough):

   ```bash
   pip install -r ../backend/requirements-ml.txt
   python finetune_outcome.py --csv ILDC_single.csv --text-col text --label-col label --split-col split \
          --output-dir ../backend/var/outcome-model --epochs 3 --batch-size 8
   ```

   Try `--max-docs 200 --epochs 1` first to confirm everything runs.
3. Enable it for the backend (`.env`):

   ```
   PREDICTOR_ENABLED=true
   PREDICTOR_MODEL_PATH=./var/outcome-model
   ```

   The web app then shows an **Outcome** tab on each judgment, with the sentences that moved the prediction most.

## Things to say honestly in your report

* Published ILDC results are roughly 60-78% accuracy. Report your own document-level numbers from `metrics.json`.
* The API predicts from the text **before** the written decision: it removes the operative paragraph first
  (`blind=true`), because a model that can read "the appeal is dismissed" is not predicting anything.
* Explanations come from occlusion (delete a sentence, re-score). They show what the model reacted to, not
  what a court would find persuasive.
* Check the label convention of your copy of the dataset (the script assumes 1 = accepted) before training.
* This script was written against the Hugging Face `Trainer` API but could not be run in the environment where
  the project was generated (no GPU and no model downloads), so run the `--max-docs` smoke test first.
