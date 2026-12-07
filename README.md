# Is Taylor Swift Musically Ironic?

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![pandas](https://img.shields.io/badge/pandas-2.x-150458)
An exploratory data analysis asking whether Taylor Swift pairs sad lyrics with upbeat production, and whether that pattern shifts across her discography. Lyric sentiment (NLP) is set against Spotify audio features for **149 songs across 14 albums**, *Taylor Swift* (2006) through *The Tortured Poets Department* (2024).

![Irony score by album](outputs/05_irony_by_album.png)

## TL;DR

- **Album-level irony is a real, stable signal.** *1989* is the most ironic album and *Midnights* the least, and that ranking holds up under a stricter standardized metric (Spearman ρ = 0.95 between the two).
- **The catalog-wide headline needs a caveat.** The raw metric labels 91.9% of songs "ironic," but it is mostly measuring how upbeat the music is (r = 0.90). On a standardized scale, about **half** of songs lean ironic and **23.5%** are strongly ironic.
- **No single production choice explains it.** None of danceability, energy, valence, tempo, loudness or liveness correlates significantly with lyrical sentiment (all |r| < 0.10, p > 0.2).

## Approach

| Step | What it does |
|---|---|
| **Lyrical sentiment** | [`TextBlob`](https://textblob.readthedocs.io/) polarity (-1 to +1) for every lyric line, averaged per song |
| **Musical positivity** | Mean of Spotify's `valence` and `energy` per song (0 to 1) |
| **Irony score** | `musical_positivity - lyrical_sentiment`. A positive score means the music is more upbeat than the words. |
| **Robustness check** | `z(musical_positivity) - z(lyrical_sentiment)`: the same idea with both sides on a common scale, so each song is compared with the catalog average |

## Findings

### 1. Lyrics skew slightly positive, with little spread
The mean song-level sentiment is **+0.045** (SD 0.08). TextBlob scores most lyric lines near neutral, which matters for finding 3.

![Sentiment distribution](outputs/01_sentiment_distribution.png)

### 2. No single audio feature tracks lyrical sentiment

| Feature | r with sentiment | p |
|---|---|---|
| valence | -0.099 | 0.23 |
| danceability | -0.094 | 0.25 |
| loudness | -0.073 | 0.38 |
| tempo | -0.055 | 0.50 |
| energy | -0.044 | 0.60 |
| liveness | -0.017 | 0.84 |

Every correlation is slightly negative, which points in the "ironic" direction, but none is distinguishable from zero at n = 149. Production and lyrical mood look largely independent.

![Correlation heatmap](outputs/02_correlation_heatmap.png)

### 3. Raw irony: 91.9% of songs, with a caveat
On the raw metric, 137 of 149 songs (91.9%) score above the 0.2 "ironic" threshold, and the mean irony is 0.439. The most ironic songs are *Picture To Burn*, *Mean* and *Shake It Off*: high-energy tracks with negative-leaning lyrics.

![Irony scatter and top 10](outputs/03_irony_analysis.png)

**Why the caveat:** valence and energy sit on a 0 to 1 scale with a mean near 0.5, while TextBlob polarity clusters tightly around 0. Subtracting one from the other gives a score that correlates **r = 0.90 with musical positivity alone**, so almost any reasonably upbeat song gets labelled "ironic." The standardized version corrects for this:

| Metric | Share of songs "ironic" |
|---|---|
| Raw irony > 0.2 | 91.9% |
| Standardized irony > 0 | 49.0% |
| Standardized irony > 1 SD | 23.5% |

### 4. Irony varies by era, and this result holds up
*1989* and *Speak Now (Taylor's Version)* lead on both metrics. *Midnights* and *The Tortured Poets Department* sit at the bottom, which fits their moodier, lower-energy production. The album ranking barely moves between the raw and standardized metrics (ρ = 0.95), so the between-album story is the most defensible result here.

![Standardized irony by album](outputs/06_standardized_irony_by_album.png)

## Limitations

- **TextBlob is a general-purpose lexicon.** It scores words, not meaning, so it misses sarcasm, metaphor and narrative context. Lyric-specific or transformer-based models would likely score some songs differently.
- **Spotify's `valence` is a black-box score.** It is a proprietary estimate of "musical positiveness," not ground truth.
- **Coverage is partial.** Only songs matched exactly between both sources are included (149), and some albums have few songs (*1989 (Taylor's Version)* has n = 4), so album means for small albums are noisy.
- **Re-recordings collapse by title.** Songs are grouped by title alone, so an original and its "(Taylor's Version)" share one row. See the note in `01_build_song_level_dataset.py`.
- **This is correlation, not intent.** A sentiment/production gap is consistent with deliberate irony but does not prove it.

## Repo structure

```
├── notebook/
│   ├── 01_build_song_level_dataset.py         # merge + sentiment pipeline (needs raw data, see below)
│   ├── 02_irony_analysis.py                   # full analysis, runs as-is
│   └── 03_DataPresentation-TSMusicalIrony.ipynb  # original class presentation notebook
├── data/
│   └── song_level_sentiment.csv               # derived per-song scores (149 songs, no lyric text)
├── outputs/                                   # charts regenerated by 02_irony_analysis.py
└── requirements.txt
```

## Running the analysis

```bash
git clone https://github.com/idaroselm/ts-musical-irony.git
cd ts-musical-irony
pip install -r requirements.txt
python notebook/02_irony_analysis.py
```

This regenerates every chart in `outputs/` and prints the statistics quoted above. No corpus downloads or API keys are needed.

## Why the raw lyrics aren't in this repo

Song lyrics are copyrighted. `01_build_song_level_dataset.py` documents exactly how the raw lyrics-by-line dataset and the Spotify audio-features dataset were merged and scored, but neither raw file is bundled here, and the pipeline never writes lyric text back out — only the resulting per-song aggregate scores. `data/song_level_sentiment.csv` is a derived, transformative dataset (numeric sentiment/audio scores per song title), not a reproduction of the underlying copyrighted text.

## Data sources

Neither raw file is included here. To reproduce the pipeline or run the presentation notebook, you'll need to assemble them yourself:

| File | Source | Columns used |
|---|---|---|
| `taylor_swift_lyrics_full.csv` | Started from PromptCloud's [Taylor Swift Song Lyrics from all the albums](https://www.kaggle.com/datasets/PromptCloudHQ/taylor-swift-song-lyrics-from-all-the-albums) (Kaggle; covers the debut album through *reputation*), then extended by me in the same one-row-per-lyric-line format through *The Life of a Showgirl* (2025), including the Taylor's Version re-recordings | `artist, album, track_title, track_n, lyric, line, year` |
| `Taylor Swift Spotify Data 11-24-2024.csv` | Pulled from the [Spotify Web API](https://developer.spotify.com/documentation/web-api) on 2024-11-24: Taylor Swift's album tracks plus their audio features | `track_name, album_name, danceability, energy, loudness, liveness, valence, tempo` |

Place both files in `data/` with those exact names. Then either:

- point `LYRICS_PATH` / `AUDIO_FEATURES_PATH` in `01_build_song_level_dataset.py` at them and run it to regenerate `data/song_level_sentiment.csv`, or
- open `notebook/03_DataPresentation-TSMusicalIrony.ipynb` from the `notebook/` folder (it reads `../data/...`).

Because the Spotify pull predates *The Life of a Showgirl*, that album's lyrics have no audio features to match and it drops out of the analysis.

Note: Spotify deprecated the audio-features endpoint for new API apps in November 2024, so a fresh pull may not return `valence`, `energy`, etc.

## Skills demonstrated

Data wrangling and joining messy real-world sources · lexicon-based NLP sentiment scoring · feature engineering · correlation and significance testing · robustness checks on a derived metric · data visualization · reproducible, copyright-aware data handling

## Origin

Originally built as a data presentation for DS 5610 (Exploratory Data Analysis), Vanderbilt MSDS program, Fall 2025.
