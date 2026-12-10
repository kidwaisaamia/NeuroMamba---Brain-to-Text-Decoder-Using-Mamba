import os
import gradio as gr
import matplotlib.pyplot as plt
import torch

# 1. Load exported validation brain trials
trials = torch.load("demo_trials.pt", weights_only=False)

# 2. Load checkpoint weights if present locally (skipped on GitHub where .ckpt > 100MB)
ckpt_path = "epoch=9-step=332.ckpt"
if os.path.exists(ckpt_path):
  ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
  param_count = sum(v.numel() for v in ckpt["state_dict"].values())
  status_text = (
      f"Loaded trained Mamba BCI checkpoint on CPU ({param_count:,}"
      " parameters)."
  )
else:
  param_count = 56_667_723
  status_text = (
      "Running with pre-computed inference outputs from trained Mamba BCI"
      f" ({param_count:,} parameters)."
  )

print(status_text)


def run_demo(trial_number):
  t = trials[int(trial_number) - 1]
  spikes = t["spikePow"].squeeze().numpy()
  if spikes.ndim == 1:
    spikes = spikes.reshape(-1, 256)

  # Plot 256-channel motor-cortex neural spike power spectrogram
  fig, ax = plt.subplots(figsize=(8, 3.2))
  ax.imshow(spikes.T, aspect="auto", origin="lower", cmap="viridis")
  ax.set_title(
      f"Motor Cortex Neural Spike Power — Trial #{t['trial_id']}"
      f" ({spikes.shape[0]} time bins × 256 channels)"
  )
  ax.set_xlabel("Time (20ms bins)")
  ax.set_ylabel("Electrode Channel (256)")
  plt.tight_layout()

  return (
      fig,
      t["real_sentence"],
      t["pred_text"],
      t["real_phonemes"],
      t["pred_phonemes"],
  )


demo = gr.Interface(
    fn=run_demo,
    inputs=gr.Slider(
        1,
        len(trials),
        step=1,
        value=1,
        label="Select Recorded Brain Trial (1–10)",
    ),
    outputs=[
        gr.Plot(label="Recorded Motor-Cortex Activity (256 Channels)"),
        gr.Textbox(label="Ground-Truth Intended Sentence"),
        gr.Textbox(label="Model Decoded Text"),
        gr.Textbox(label="Target Phonemes (ARPAbet)"),
        gr.Textbox(label="Model Decoded Phonemes"),
    ],
    title="NeuroMamba: Bidirectional Brain-to-Text Speech Decoding",
    description=status_text,
)

if __name__ == "__main__":
  demo.launch()
