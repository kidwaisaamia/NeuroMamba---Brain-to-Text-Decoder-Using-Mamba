# NeuroMamba: Bidirectional Brain-to-Text Speech Decoding

Imagine losing the ability to speak while your mind remains sharp. This is the reality for many around the world who are unable to communicate with loved ones because of severe paralysis, such as ALS. Brain-Computer Interfaces—specifically Speech BCIs—fill the gap between intended speech and actual text or audio by translating electrical brain signals directly into words.

In order to understand the code required for Speech BCIs, I built and replicated a bidirectional Mamba brain-to-text decoder based on the Brain-to-Text '24 pipeline. Most modern AI decoders rely on Transformers, which become slow and memory-heavy when dealing with large amounts of continuous data, decreasing efficiency. By contrast, Mamba (a Selective State Space Model) processes sequential data in linear time, making it fast, efficient, and well-suited for real-time neural decoding.

## How the System Works
The pipeline takes raw intracortical neural recordings and translates them into phonemes and English characters through four stages:

1. **Neural Signal Preprocessing:** Using Stanford's Brain-to-Text '24 dataset, the system reads spike power (`spikePow`) recorded across 256 microelectrode channels in 20-millisecond time bins. Each recording block is normalized using median and Median Absolute Deviation (MAD) filtering to clip off abnormal electrical outliers without stripping away true neural activity.
2. **Temporal Feature Extraction:** Because raw neural recordings fire every 20 milliseconds across 256 microelectrode channels, there are too many raw details for the main AI to read all at once. First, a lightweight convolutional filter scans across short windows of brain activity to spot local patterns, such as a cluster of neurons firing together. Next, a Highway Network acts as a gatekeeper—passing important speech signals forward while filtering out background brain noise. This shrinks the raw data into a clean, compact summary ideal for the Mamba decoder.
3. **Bidirectional Mamba Sequence Modeling:** A 56.7-million-parameter Mamba encoder-decoder processes the neural recordings both forwards and backwards, capturing surrounding context appearing both before and after each attempted sound.
4. **Dual-Stream CTC Decoding:** Using Connectionist Temporal Classification (CTC) loss, the model predicts both English characters and ARPAbet phonemes without needing frame-by-frame alignment between brain waves and letters.

## What My Build Required
Because Mamba's custom CUDA/Triton kernels require an NVIDIA GPU and Linux environment that isn't available on my Windows 11 laptop, I offloaded training to a cloud NVIDIA T4 GPU on Google Colab. To fix compatibility issues with Colab's default Python 3.13 / CUDA 13 runtime, I provisioned an isolated Python 3.11 + PyTorch 2.6 environment using `uv` and installed pre-compiled binary wheels for `causal-conv1d` and `mamba-ssm`.

For codebase debugging, I updated deprecated `mamba-ssm` v1 module imports, bypassed dead external Google Drive links, and configured single-process data loading (`num_workers=0`) to prevent CPU subprocess deadlocks.

Because I had limited free GPU runtime, after training on one session I exported the model checkpoint, TensorBoard event logs, and validation trials to an offline bundle. I then built a local Gradio + Matplotlib web app (`demo_app.py`) that runs in VS Code using only my laptop's CPU, displaying visualizations of the 256-channel motor-cortex spectrograms alongside ground-truth sentences and model outputs.

## Results, Limitations, and Future Steps
* **Results:** Across 10 epochs on real human motor-cortex data, training loss dropped steadily from over `4.0` down to `0.561`, confirming that the convolutional + bidirectional Mamba architecture successfully captured patterns from neural spike power.
* **Limitations:** Due to upload bandwidth and free cloud GPU time limits, this prototype was trained on one recording session (~150 sentences) rather than all 24 recording days (~10,000 sentences). As a result, the greedy CTC decoder exhibited early blank-collapse—outputting high-frequency tokens like `'ph'` and `'al'` rather than full words—and has not yet learned to generalize across daily electrode drift.
* **Future Steps:**
  1. **Multi-Day Scaling & KenLM Decoding:** Train across all 24 days of neural recordings and pair the decoder with a 4-gram KenLM language model to snap phonetic sequences into accurate English words.
  2. **Context-Aware Confidence Scoring:** Add a probability mechanism that evaluates how likely each decoded word is based on surrounding sentence context—flagging uncertain words where a single mistranslation could drastically change a person's intended meaning.

## Run the Local Demo
```bash
pip install -r requirements.txt
python demo_app.py
```
## Credits & Acknowledgments
* **Base Model Architecture (`B2T_Model`):** Training loop (`train.py`), data preprocessing (`prepare_data.py`, `src/data.py`), model definition (`src/model.py`, `config/model/b1.yaml`), and bidirectional Mamba wrapper (`src/modules/mamba.py`) are adapted from the open-source `B2T_Model` repository built for the Brain-to-Text '24 competition.
* **Dataset:** Intracortical motor-cortex recordings (`spikePow`, `sentenceText`, and `blockIdx` in `.mat` format) come from the [Brain-to-Text '24 dataset on Dryad](https://datadryad.org "Stanford Brain-to-Text 24 Dryad dataset doi 10.5061/dryad.x69p8czpq").
* **Core Libraries & Frameworks:** Built with [PyTorch](https://pytorch.org "PyTorch official website"), PyTorch Lightning, Hydra, OmegaConf, [mamba-ssm (state-spaces/mamba)](https://github.com "state-spaces mamba GitHub repository"), `causal-conv1d` (Dao-AILab), `transformers`, `phonemizer`, `uv`, Gradio, and Matplotlib.
* **Modifications & Demo Tooling:** Environment setup (Python 3.11 + CUDA 12.4 pre-built wheels), `mamba-ssm` v2 import patches, single-session subsetting, checkpoint export (`demo_trials.pt`), and the offline CPU viewer (`demo_app.py`) were developed with AI coding assistance and configured, debugged, and run for this TKS Build.

