import sounddevice as sd
import numpy as np
import time

RATE = 44100
BLOCK_SIZE = 2048       # larger buffer = smoother
PITCH_SHIFT = 2         # keep small for natural sound

prev_audio = np.zeros(BLOCK_SIZE)

def pitch_shift_smooth(audio, shift):
    factor = 2 ** (shift / 12.0)

    indices = np.linspace(0, len(audio) - 1, int(len(audio) / factor))
    indices = indices.astype(np.int32)

    shifted = audio[indices]

    # Interpolate to original length
    shifted = np.interp(
        np.linspace(0, len(shifted), len(audio)),
        np.arange(len(shifted)),
        shifted
    )

    return shifted

def callback(indata, outdata, frames, time_info, status):
    global prev_audio

    audio = indata[:, 0]

    shifted = pitch_shift_smooth(audio, PITCH_SHIFT)

    # Crossfade to reduce robotic artifacts
    fade = np.linspace(0, 1, len(audio))
    smooth = shifted * fade + prev_audio * (1 - fade)

    prev_audio = smooth
    outdata[:, 0] = smooth

print(" Voice changer running (improved quality)")
print(" Press Ctrl+C to stop")

try:
    with sd.Stream(
        samplerate=RATE,
        blocksize=BLOCK_SIZE,
        channels=1,
        dtype='float32',
        callback=callback
    ):
        while True:
            time.sleep(1)

except KeyboardInterrupt:
    print("\n Stopped")
