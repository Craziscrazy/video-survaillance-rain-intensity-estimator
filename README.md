::: {align="center"}
# 🌧️ SARID --- Smart Rainfall Analysis

### AI-Powered Rainfall Intensity & Density Estimation Using Audio and Video

**Listen to the rain. Estimate its intensity. Understand its density.**

`<br/>`{=html}

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/Deep%20Learning-PyTorch-ee4c2c?logo=pytorch)
![Audio](https://img.shields.io/badge/Input-Audio%20%2B%20Video-7b61ff)
![Status](https://img.shields.io/badge/Project-Research%20Prototype-16a085)
:::

------------------------------------------------------------------------

## 🌦️ About the Project

**SARID** is a rainfall analysis project that uses deep learning to
estimate how intensely it is raining from recorded environmental audio.

The system analyses rain sounds in short **4-second segments**, predicts
rainfall intensity in **millimetres per hour (mm/h)**, and converts the
estimate into an easy-to-understand rain-density category.

It can accept an audio file directly or a video file containing an audio
track. For video input, the audio is extracted and passed to the
rainfall prediction model.

> **Important:** Rainfall prediction is audio-based. Video is used for
> visual inspection, audio extraction when needed, and an exploratory
> visual-signal check; video features are not fused into the final
> prediction.

## 🎯 What Does It Do?

  -----------------------------------------------------------------------
  Feature                             What happens
  ----------------------------------- -----------------------------------
  🎧 Audio analysis                   Reads audio and divides it into
                                      4-second segments

  🎬 Video support                    Extracts the audio track from
                                      supported video files

  🔊 Feature extraction               Generates MFCC-128 or Mel-128 audio
                                      features

  🧠 Rainfall prediction              Uses a Transformer model to
                                      estimate rain intensity

  🔧 Model fine-tuning                Adapts the released model to the
                                      available dataset

  🔇 Noise analysis                   Studies interference from wind,
                                      vehicles, people and other sounds

  🚦 Noise gate                       Reduces the influence of noisy
                                      audio segments

  🌧️ Density classification           Classifies rain as Light, Moderate,
                                      Heavy or Violent

  📊 Visual reports                   Generates prediction plots,
                                      timelines and spectrograms
  -----------------------------------------------------------------------

## ⚙️ How the System Works

``` text
       🎧 AUDIO FILE          🎬 VIDEO FILE
             │                     │
             │                Extract Audio
             │                     │
             └──────────┬──────────┘
                        ▼
               Audio Preprocessing
                 22.05 kHz, Mono
                        │
                        ▼
                Divide into 4-sec
                    Segments
                        │
                        ▼
              Feature Extraction
                MFCC-128 / Mel-128
                        │
                        ▼
                Transformer Model
                 Rainfall Prediction
                        │
                        ▼
                 Background Noise
                    Gate (if fitted)
                        │
                        ▼
               Combine Segment Results
                  at Clip Level
                        │
              ┌─────────┴─────────┐
              ▼                   ▼
       Rain Intensity       Rain Density Class
          (mm/hour)       Light / Moderate /
                            Heavy / Violent
              │                   │
              └─────────┬─────────┘
                        ▼
                 Results & Plots
```

## 🧠 Deep Learning Model

The project uses a **Transformer-based regression model** to predict
continuous rainfall intensity.

  Component                    Configuration
  ---------------------------- ---------------------------------
  Model                        RainTransformer
  Transformer encoder layers   4
  Model dimension              128
  Attention heads              4
  Feed-forward dimension       512
  Output                       Single rainfall intensity value
  Optimizer                    AdamW
  Loss function                Smooth L1 Loss

### 🔬 Training Strategy

Three experiments are performed:

1.  **Zero-shot evaluation:** Evaluate the released checkpoint without
    additional training.
2.  **Training from scratch:** Train the same architecture using the
    available dataset.
3.  **Fine-tuning:** Warm up the prediction head with the encoder
    frozen, then unfreeze and train the full model. The full-model
    learning rate is selected using validation performance.

SpecAugment-style time and frequency masking is used during training.

## 🔇 Background-Noise Handling

Real-world recordings may contain sounds other than rain, such as:

-   🚗 Passing vehicles
-   🌬️ Wind
-   🗣️ People talking
-   🐦 Animals and other environmental sounds

The project uses `audio_background.csv` to identify annotated noise
intervals and measure how much of each 4-second segment is affected.

A lightweight **Logistic Regression noise gate** is trained using pooled
audio features (mean and standard deviation).

It estimates the probability that a segment is noisy. Noisy segments
receive lower weights when calculating the final clip-level rainfall
estimate.

**Weighted estimation:**

\[ `\hat{R}`{=tex} = `\frac{\sum_i w_i p_i}{\sum_i w_i}`{=tex}
`\qquad`{=tex} w_i = 1-P(`\text{noisy}`{=tex})\_i \]

This helps reduce the influence of noisy segments without changing the
Transformer model's learned weights.

## 🌧️ Rainfall Density Classification

The predicted rainfall intensity is converted into one of four
categories using the thresholds implemented in the notebook.

  Category          Rainfall intensity
  ------------- ----------------------
  🟢 Light                  ≤ 0.4 mm/h
  🟡 Moderate      \> 0.4 to 1.24 mm/h
  🟠 Heavy        \> 1.24 to 2.49 mm/h
  🔴 Violent              \> 2.49 mm/h

The categories are based on the project's configured class boundaries.

## 🧪 Experimental Evaluation

The notebook evaluates two data-splitting approaches:

**1. Official Split** - Uses the authors' pre-cut training and testing
segments. - A validation subset is selected by recording from the
training portion. - Helps compare results with the original research
setup. - May contain neighbouring segments from the same recording
across train and test.

**2. Grouped Split** - Creates 4-second segments from recordings. -
Splits data by recording, rather than randomly by segment. - Uses a
70/15/15 train/validation/test split. - Provides a more realistic
evaluation on unseen recordings.

The notebook reports MAE, MSE, RMSE and R², along with prediction plots,
learning curves, density-class confusion matrices and noise analysis.

## 📂 Project Structure

``` text
SARID/
│
├── audio/                       # Original audio recordings
├── video/                       # Surveillance video recordings
├── split/
│   ├── *_train                  # Official training segments
│   └── *_test                   # Official testing segments
│
├── audio_background.csv         # Annotated background-noise intervals
│
├── SARID_density_audio_video.ipynb
│                                # Main project notebook
│
└── work/                        # Generated outputs
    ├── sarid_bundle.pt          # Model + feature configuration + noise gate
    ├── finetuned_*.ckpt         # Fine-tuned checkpoints
    ├── test_metrics_*.csv       # Evaluation metrics
    ├── scatter_*.png            # Prediction scatter plots
    └── curves_*.png             # Training and evaluation curves
```

*The `work/` folder and its contents are generated during execution.*

## 🚀 Getting Started

### 1. Install dependencies

``` bash
pip install numpy pandas matplotlib librosa soundfile
pip install scikit-learn scipy tqdm joblib pillow
pip install torch imageio-ffmpeg
```

FFmpeg is also required for extracting audio and video information. The
notebook can use `imageio-ffmpeg` to locate an FFmpeg executable.

### 2. Prepare the dataset

Download or prepare the SARID dataset with the following folders:

-   `audio/`
-   `video/`
-   `split/`
-   `audio_background.csv` (if available)

### 3. Configure the dataset path

Open the notebook and update the `ROOT` variable to the folder
containing your dataset.

``` python
ROOT = r"path/to/your/SARID"
```

### 4. Run the notebook

Open `SARID_density_audio_video.ipynb` in Jupyter Notebook or Google
Colab and execute the cells in order.

The notebook handles data inspection, preprocessing, feature extraction,
model training, evaluation, noise analysis and inference-script
generation.

## 🎧 Analyse Your Own Audio or Video

After training and creating the model bundle, the notebook generates a
standalone script named `sarid_infer.py`.

Run it from the terminal:

``` bash
python sarid_infer.py rain_recording.mp3 --bundle work/sarid_bundle.pt --plot result.png
```

For a video:

``` bash
python sarid_infer.py rain_video.mp4 --bundle work/sarid_bundle.pt --plot result.png
```

The analyser provides:

-   Estimated rainfall intensity (mm/h).
-   A 95% spread across segment predictions.
-   Rain-density category.
-   Per-segment prediction timeline.
-   Noisy-window indicators, when a noise gate is available.
-   Spectrogram visualisation.
-   Video frame strip for video inputs.

## 🛠️ Technologies Used

  Technology               Purpose
  ------------------------ ----------------------------------------
  Python                   Main programming language
  PyTorch                  Transformer model and training
  Librosa                  Audio loading and feature extraction
  NumPy & Pandas           Data processing and analysis
  Scikit-learn             Metrics, data splitting and noise gate
  Matplotlib               Charts and visualisations
  FFmpeg                   Audio extraction and video inspection
  Jupyter / Google Colab   Development and experimentation

## 📌 Important Notes

-   The final rainfall prediction is generated from audio, not visual
    video features.
-   The noise gate is optional and is only available when it can be
    trained successfully.
-   The official and grouped evaluation protocols should be interpreted
    separately.
-   For a fair evaluation, use recordings that were not included in
    training.
-   Model results depend on dataset quality, recording conditions and
    background noise.
-   Load only model bundles that you created or otherwise trust, because
    PyTorch bundle loading can execute pickle-based deserialisation.

------------------------------------------------------------------------

::: {align="center"}
### 🌧️ From Rain Sounds to Rainfall Insights

**SARID --- Listen • Analyse • Predict**

*An experimental deep-learning research project.*
:::
