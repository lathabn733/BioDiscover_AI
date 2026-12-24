# BioDiscover AI
Offline Streamlit biodiversity screening prototype with nine pages, SQLite observation storage, synthetic demo features, audio and image feature extraction, heuristic novelty screening, DBSCAN grouping, evidence fusion, review and CSV export.

## Windows / PyCharm (Python 3.11)
Open this folder as a project. In the PyCharm terminal:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed in the terminal. Load demo observations in the sidebar, then visit the dashboard. Demo records are synthetic and can be cleared without deleting uploads. For MP3 decoding, install FFmpeg if your audio decoder reports an error; WAV is recommended.

## Demo workflow
1. Load demo observations; view dashboard and analytics.
2. Upload a WAV and a JPG/PNG in their respective pages; analyze and save.
3. Fuse the latest audio and image results, checking time/location independently.
4. Run unknown clustering and review observations in the investigation centre.
5. Export the ledger as CSV.

## Limitations
This is a working baseline, not a trained species identification system. Scores are heuristic, not calibrated probabilities. It does not identify known species, prove novelty, detect animals reliably, or implement BirdNET/self-supervised models. Demo records are synthetic feature vectors, not recordings or camera-trap images. DBSCAN clusters are calculated on demand per modality and are not persisted. Uploaded file contents are not retained; only extracted features and results are stored. The audio analysis uses at most 30 seconds. Validate with labelled data and qualified researchers before scientific use.
