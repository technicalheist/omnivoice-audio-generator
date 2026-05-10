#!/usr/bin/env python3
"""
Recreate audio using OmniVoice with:
1. Grammar-corrected transcription (no filler words)
2. Single consistent voice using voice cloning from reference
3. Natural speech speed - no stretching/compressing
4. Silence gaps for natural holds/pauses
5. Volume normalization to match original audio level
"""

import os
import torch
import torchaudio
import whisper
import numpy as np
from pydub import AudioSegment
from pydub.effects import normalize
from omnivoice import OmniVoice

# Paths
INPUT_AUDIO = "audio/input_audio.mp3"
OUTPUT_DIR = "output_audio"
FINAL_OUTPUT = "output_audio/final_output.wav"
REF_AUDIO = f"{OUTPUT_DIR}/reference_voice.wav"
CHUNK_DIR = f"{OUTPUT_DIR}/chunks"
CHUNK_DURATION = 30  # seconds

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHUNK_DIR, exist_ok=True)

# Step 1: Get original audio duration and extract reference
print("=" * 60)
print("STEP 1: Loading original audio")
print("=" * 60)
original = AudioSegment.from_mp3(INPUT_AUDIO)
original_duration = len(original) / 1000.0
print(f"Original duration: {original_duration:.2f} seconds")

# Extract first 15 seconds as reference for voice cloning
ref_segment = original[:15000]
ref_segment.export(REF_AUDIO, format="wav")
print(f"Reference audio saved to: {REF_AUDIO}")

# Step 2: Transcribe with Whisper (for reference text only)
print("\n" + "=" * 60)
print("STEP 2: Transcribing audio with Whisper")
print("=" * 60)
whisper_model = whisper.load_model(
    "large-v3", device="cuda", download_root=".cache/whisper"
)
result = whisper_model.transcribe(INPUT_AUDIO, verbose=False)
print(f"Number of segments: {len(result['segments'])}")

# Step 3: Grammar-corrected transcription with proper timing
print("\n" + "=" * 60)
print("STEP 3: Building clean transcription (no filler words)")
print("=" * 60)

corrected_segments = [
    {
        "start": 0.0,
        "end": 6.5,
        "text": "Hello, this is Verize Agent, and we are going to demonstrate the Verize Agent dashboard.",
    },
    {"start": 6.5, "end": 9.0, "text": "First, I will walk you through the dashboard."},
    {
        "start": 9.0,
        "end": 15.0,
        "text": "The sidebar is showing the file manager, where all the reports will be saved.",
    },
    {
        "start": 15.0,
        "end": 20.0,
        "text": "And this is a dropdown where all the test cases will be listed.",
    },
    {
        "start": 20.0,
        "end": 23.5,
        "text": "Today we are going to demonstrate the Jira image compare test.",
    },
    {"start": 23.5, "end": 25.0, "text": "We will select this test."},
    {
        "start": 25.0,
        "end": 28.0,
        "text": "As we select the test, the agents will be listed here.",
    },
    {
        "start": 28.0,
        "end": 35.0,
        "text": "Basically, we are going to use five agents, and all five agents will complete this task.",
    },
    {
        "start": 35.0,
        "end": 39.0,
        "text": "The first agent is the manager, which is using Claude.",
    },
    {
        "start": 39.0,
        "end": 43.0,
        "text": "The second agent is the Jira agent, which will fetch the Jira ticket.",
    },
    {"start": 43.0, "end": 44.5, "text": "It is using MiniMax."},
    {
        "start": 44.5,
        "end": 52.0,
        "text": "Similarly, the browser agent and the image analyzer agent are also there, and then the report agent.",
    },
    {
        "start": 52.0,
        "end": 58.0,
        "text": "So let us run this test case, and then I will explain all the steps.",
    },
    {
        "start": 62.0,
        "end": 68.0,
        "text": "As we click on the run test, the manager will take place and it delegates the task to the Jira agent.",
    },
    {
        "start": 68.0,
        "end": 75.0,
        "text": "The Jira agent will fetch the ticket from Jira.",
    },
    {
        "start": 80.0,
        "end": 88.0,
        "text": "All the ticket names are already provided inside the Jira agent.",
    },
    {"start": 88.0, "end": 92.0, "text": "So we can see the test case."},
    {"start": 92.0, "end": 97.0, "text": "Once the ticket is fetched, it is saved."},
    {
        "start": 97.0,
        "end": 101.0,
        "text": "We can see there is one ticket, which is 1023.",
    },
    {"start": 101.0, "end": 102.0, "text": "This is the ticket ID."},
    {"start": 102.0, "end": 105.0, "text": "If we click this, we can see the ticket."},
    {
        "start": 105.0,
        "end": 108.0,
        "text": "I will just give the summary of this ticket.",
    },
    {
        "start": 108.0,
        "end": 115.0,
        "text": "Basically, the summary is: we have given two URLs, and we need to compare the two web pages.",
    },
    {
        "start": 120.0,
        "end": 127.0,
        "text": "Each section of the Jira agent is separated by the page number.",
    },
    {
        "start": 127.0,
        "end": 135.0,
        "text": "So if there is an error, we can say one kind of error was found, or another error was found.",
    },
    {
        "start": 135.0,
        "end": 142.0,
        "text": "And if the user is affected, that can be verified by the Jira agent.",
    },
    {
        "start": 142.0,
        "end": 150.0,
        "text": "The pipeline manager will verify all the tasks completed by its sub-agents.",
    },
    {
        "start": 150.0,
        "end": 158.0,
        "text": "And if the task is completed, it will invoke the next agent.",
    },
    {
        "start": 158.0,
        "end": 165.0,
        "text": "The next agent is our image analyzer agent.",
    },
    {"start": 165.0, "end": 170.0, "text": "This agent will analyze the images."},
    {
        "start": 170.0,
        "end": 178.0,
        "text": "In this, we are verifying those images in two ways.",
    },
    {
        "start": 178.0,
        "end": 185.0,
        "text": "The first one is programmatically, and the second one is using vision AI.",
    },
    {
        "start": 185.0,
        "end": 192.0,
        "text": "So first, we are going to run the Python code which will compare these images.",
    },
    {
        "start": 192.0,
        "end": 198.0,
        "text": "And according to that, the agent will create the report.",
    },
    {"start": 203.0, "end": 210.0, "text": "We can see some images are generated."},
    {
        "start": 210.0,
        "end": 220.0,
        "text": "These images are overlay, heatmap, side-by-side, and grid overlay.",
    },
    {
        "start": 220.0,
        "end": 230.0,
        "text": "I can show you here. Using this image, we can compare the exact changes.",
    },
    {
        "start": 230.0,
        "end": 240.0,
        "text": "The vision AI will also compare the images.",
    },
    {"start": 248.0, "end": 255.0, "text": "Let us come back to our live output."},
    {
        "start": 255.0,
        "end": 265.0,
        "text": "Now the agent is using vision AI to compare the images, and based on that, it will create the report.",
    },
    {"start": 270.0, "end": 280.0, "text": "Here we can see the report is created."},
    {
        "start": 280.0,
        "end": 290.0,
        "text": "The report will be divided into two parts.",
    },
    {
        "start": 290.0,
        "end": 300.0,
        "text": "The first one is pixel-level comparison. This is basically the programmatically compared result.",
    },
    {"start": 305.0, "end": 315.0, "text": "And the second one is vision AI analysis."},
    {
        "start": 315.0,
        "end": 325.0,
        "text": "The final report will be created by the report agent.",
    },
    {
        "start": 325.0,
        "end": 335.0,
        "text": "And this is the first analysis of vision AI.",
    },
    {"start": 340.0, "end": 350.0, "text": "Let us see the console."},
    {
        "start": 390.0,
        "end": 400.0,
        "text": "Perfect. So the image analyzing task is completed here.",
    },
    {
        "start": 400.0,
        "end": 410.0,
        "text": "And the task is now again delegated to the pipeline manager.",
    },
    {
        "start": 410.0,
        "end": 420.0,
        "text": "The manager will delegate to the report agent.",
    },
    {
        "start": 430.0,
        "end": 440.0,
        "text": "It seems Anthropic is throwing some error.",
    },
    {
        "start": 445.0,
        "end": 455.0,
        "text": "To handle this kind of situation, I have added a retry mechanism.",
    },
    {
        "start": 455.0,
        "end": 465.0,
        "text": "Sometimes the API fails. We have no control over it.",
    },
    {
        "start": 465.0,
        "end": 475.0,
        "text": "So a retry mechanism after a certain number of seconds will be helpful here.",
    },
    {
        "start": 480.0,
        "end": 490.0,
        "text": "In the meantime, we can review this report.",
    },
    {"start": 490.0, "end": 500.0, "text": "Let us complete the process."},
    {
        "start": 500.0,
        "end": 516.78,
        "text": "Okay, so now we can see that the final report is also created here as a second file. And in this way, our test case is completed. The vision AI has created the report. The report says it is element by element. Each and every input is compared here. And in this way, the image analysis or the design analysis can work. Thank you.",
    },
]

# Build chunks from corrected segments
chunks = []
current_chunk_start = 0.0
current_chunk_text = []
chunk_idx = 0

for seg in corrected_segments:
    seg_start = seg["start"]
    seg_text = seg["text"].strip()

    if seg_start - current_chunk_start >= CHUNK_DURATION and current_chunk_text:
        chunk_text = " ".join(current_chunk_text).strip()
        chunk_duration = seg_start - current_chunk_start
        chunks.append(
            {
                "idx": chunk_idx,
                "text": chunk_text,
                "start": current_chunk_start,
                "target_duration": chunk_duration,
            }
        )
        print(f"Chunk {chunk_idx}: {chunk_duration:.1f}s - '{chunk_text[:60]}...'")
        chunk_idx += 1
        current_chunk_start = seg_start
        current_chunk_text = []

    current_chunk_text.append(seg_text)

if current_chunk_text:
    chunk_text = " ".join(current_chunk_text).strip()
    remaining_duration = original_duration - current_chunk_start
    if remaining_duration > 0:
        chunks.append(
            {
                "idx": chunk_idx,
                "text": chunk_text,
                "start": current_chunk_start,
                "target_duration": remaining_duration,
            }
        )
        print(f"Chunk {chunk_idx}: {remaining_duration:.1f}s - '{chunk_text[:60]}...'")

print(f"\nTotal chunks: {len(chunks)}")

# Step 4: Load OmniVoice model
print("\n" + "=" * 60)
print("STEP 4: Loading OmniVoice model")
print("=" * 60)
omni_model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16
)
print("OmniVoice model loaded successfully")

# Step 5: Create voice clone prompt from reference
print("\n" + "=" * 60)
print("STEP 5: Creating voice clone prompt")
print("=" * 60)

ref_result = whisper_model.transcribe(REF_AUDIO)
ref_text = ref_result["text"].strip()
print(f"Reference text: {ref_text}")

voice_prompt = omni_model.create_voice_clone_prompt(
    ref_audio=REF_AUDIO,
    ref_text=ref_text,
)
print("Voice clone prompt created successfully")

# Step 6: Generate audio at NATURAL speed (no duration forcing)
print("\n" + "=" * 60)
print("STEP 6: Generating audio chunks at natural speed")
print("=" * 60)

generated_audios = []
for chunk in chunks:
    chunk_file = f"{CHUNK_DIR}/chunk_{chunk['idx']:03d}.wav"

    if os.path.exists(chunk_file):
        print(f"Chunk {chunk['idx']} already exists, loading from disk...")
        waveform, sr = torchaudio.load(chunk_file)
        generated_audios.append(waveform)
        continue

    print(f"\nGenerating chunk {chunk['idx']}/{len(chunks) - 1}:")
    print(f"  Text: '{chunk['text'][:100]}...'")

    # Generate WITHOUT duration parameter - natural speed
    audio = omni_model.generate(
        text=chunk["text"],
        voice_clone_prompt=voice_prompt,
        num_step=32,
        guidance_scale=2.0,
    )

    torchaudio.save(chunk_file, audio[0], 24000)
    generated_audios.append(audio[0])

    actual_duration = audio[0].shape[1] / 24000.0
    print(f"  Natural duration: {actual_duration:.2f}s")

# Step 7: Combine chunks with silence gaps for natural holds
print("\n" + "=" * 60)
print("STEP 7: Combining chunks with natural silence gaps")
print("=" * 60)

sample_rate = 24000
total_samples = int(original_duration * sample_rate)
final_audio = torch.zeros(1, total_samples)

for i, chunk in enumerate(chunks):
    audio = generated_audios[i]
    chunk_samples = audio.shape[1]
    chunk_start_sample = int(chunk["start"] * sample_rate)
    actual_end = chunk_start_sample + chunk_samples

    if actual_end > total_samples:
        final_audio[0, chunk_start_sample:total_samples] = audio[
            0, : total_samples - chunk_start_sample
        ]
    else:
        final_audio[0, chunk_start_sample:actual_end] = audio[0]

    actual_dur = chunk_samples / sample_rate
    gap_before = chunk["start"] - (
        sum(generated_audios[j].shape[1] for j in range(i)) / sample_rate
        if i > 0
        else 0
    )
    print(
        f"Chunk {i}: placed at {chunk['start']:.1f}s, speech duration {actual_dur:.2f}s"
    )

# Step 8: Normalize volume
print("\n" + "=" * 60)
print("STEP 8: Normalizing audio volume")
print("=" * 60)

final_audio_np = final_audio.numpy().squeeze()
final_audio_int16 = np.clip(final_audio_np * 32767, -32768, 32767).astype(np.int16)
final_pydub = AudioSegment(
    data=final_audio_int16.tobytes(),
    sample_width=2,
    frame_rate=sample_rate,
    channels=1,
)

normalized = normalize(final_pydub, headroom=0.1)

normalized_samples = (
    np.array(normalized.get_array_of_samples(), dtype=np.float32) / 32767.0
)
final_tensor = torch.from_numpy(normalized_samples).unsqueeze(0)

torchaudio.save(FINAL_OUTPUT, final_tensor, sample_rate)
print(f"Final audio saved to: {FINAL_OUTPUT}")

final_check = AudioSegment.from_wav(FINAL_OUTPUT)
final_dur = len(final_check) / 1000.0
print(f"Final audio duration: {final_dur:.2f}s")
print(f"Original audio duration: {original_duration:.2f}s")
print(f"Difference: {abs(final_dur - original_duration):.2f}s")

print("\n" + "=" * 60)
print("DONE!")
print("=" * 60)
