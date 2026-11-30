# Streamlit-Signature-App

Offline signature verification web app (Streamlit + PyTorch ConvNeXt-Tiny).

Self-contained Streamlit app for offline signature verification. It compares up to
**2 reference** signatures (known genuine) with up to **4 test** signatures, so up to
**8 pairs** are scored at once, and reports the result for each pair.

Two global scoring modes are available in the sidebar:

* **deep** - cosine similarity of the two 512-d L2-normalized embeddings
  (adjustable threshold, default **0.82**).
* **fused** - a weighted blend of the deep score and eight handcrafted
  geometric/structural features (ink-zone layout, stroke orientation, projection
  profiles and slant). The weights and the decision threshold are read from
  `fusion.json`; the current config is `0.6 * deep + 0.4 * hand` at threshold
  **0.8471**, and the sidebar starts from that value.

Both scores are always shown for every pair; the selected mode drives the
per-pair decision and the score/decision matrices.

This folder can be pushed on its own; it has no imports from the wider project.

## Contents

| Path | Purpose |
|---|---|
| `streamlit_app.py` | The app (entry point). |
| `model.py` | Inference-only ConvNeXt-Tiny encoder (`SiameseSignatureModel`). |
| `preprocessing/signature_preprocessing.py` | Grayscale Stage 2.2 preprocessing. |
| `scoring/fusion.py` | Fusion config + `FusionScorer` (weighted / logistic / min rules). |
| `scoring/handcrafted_features.py` | The eight geometric/structural pair features (zone layout, orientation, projections, slant). |
| `scoring/metrics.py` | FAR / FRR / EER helpers used by the fusion code. |
| `fusion.json` | Fitted fusion weights, features and decision threshold. |
| `best_model.pt` | Trained weights (~114 MB, tracked with Git LFS). |
| `requirements.txt` | Runtime dependencies. |
| `.streamlit/config.toml` | Theme, upload size, headless server settings. |
| `.gitattributes` | Keeps `best_model.pt` in Git LFS. |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open the printed URL (default http://localhost:8501) and upload a reference image
and a test image.

## Deploy (Streamlit Community Cloud)

1. Push this folder as its own repository (Git LFS must be enabled so
   `best_model.pt` is uploaded as real weights, not a pointer).
2. On https://share.streamlit.io create an app, select the repository, and set
   **Main file path** to `streamlit_app.py`.
3. Deploy. Streamlit installs `requirements.txt` and reads `.streamlit/config.toml`.

If the logs show an LFS/JSON error for `best_model.pt`, run
`git lfs install && git lfs pull` locally, commit the resolved file, and redeploy.
The app detects an un-downloaded LFS pointer and shows a clear error.

Note: the folder name contains a space. If a hosting tool rejects the path, rename
the folder (for example to `streamlit_app`) or set the main file path with the
space quoted.

## What the app reports

- **One row per pair** - each `(reference, test)` pair is an always-open card
  showing the two signature images (preprocessed, so all rows are uniform) plus:
  - **Match percentage** - the active score x 100 (a presentation of the score,
    not a calibrated probability).
  - **Cosine similarity** - the deep cosine similarity of the two embeddings.
  - **Threshold** - the active decision threshold.
  - **Mode** - `deep` or `fused`.
  - the decision (`MATCH` / `NO MATCH`, colour-coded) and, in fused mode, the
    fused score.
- **Summary** - scoring mode, threshold, pairs matched, and the grid size.
- **Model details** - checkpoint metadata (phase, epoch, embedding dim, loss).

For 2 references x 4 tests this is 8 open rows. Both thresholds are adjustable in
the sidebar. Validate them on your own data before production use; the scores are
not probabilities.

## Provenance

`model.py` and `preprocessing/signature_preprocessing.py` are copies of the
corresponding modules in the main project
(`training/stage3_metric_learning.py` and
`preprocessing/signature_preprocessing.py`). The `scoring/` package is a copy of
the main project's `scoring/` package, and `fusion.json` is the fitted fusion
config. Only the inference paths are needed, so the app does not pull in the
training code or its dependencies (no scikit-learn at runtime).

`fusion.json` stores an out-of-fold decision threshold (`0.8471`) calibrated to a **3%
false-accept budget on skilled forgeries** over the validation signers, and the sidebar's
fused slider starts from it. Lower it to trade false accepts for fewer false rejects, or
raise it to be stricter. Validate the threshold on your own data: the 0.8471 value assumes
the same preprocessing, reference count (1) and score distribution the config was fitted
with. **0.80** remains the code fallback for a config that stores no threshold.
