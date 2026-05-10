# OmniVoice Audio Generator

Recreates audio using OmniVoice TTS with grammar-corrected transcription, voice cloning, and natural speech speed.

## Overview

This script takes an existing audio file, transcribes it with Whisper, cleans up the transcription (removing filler words), and regenerates the audio using OmniVoice with voice cloning to match the original speaker.

## Features

- **Grammar-Corrected Transcription**: Removes filler words and cleans up speech
- **Voice Cloning**: Uses the original audio as a reference to clone the voice
- **Natural Speech Speed**: No artificial stretching or compressing
- **Silence Gaps**: Preserves natural pauses between sentences
- **Volume Normalization**: Matches the original audio level

## Requirements

- CUDA GPU
- Python 3.10+
- PyTorch 2.8+

## Setup

```bash
# Install OmniVoice from source
git clone https://github.com/k2-fsa/OmniVoice.git
pip install -e OmniVoice/

# Install other dependencies
pip install -r requirements.txt
```

## Usage

1. Place your input audio in the `audio/` folder
2. Edit the `INPUT_AUDIO` path in `generate_audio.py`
3. Run:

```bash
python generate_audio.py
```

Output audio is saved to `output_audio/final_output.wav`.

## License

MIT
