# Frame generation with its convolutions on the Neural Engine

[netal-ane-fg.patch](netal-ane-fg.patch) adds an optional Neural Engine path to [Netal](https://github.com/nschlaepfer/Netal), an experimental frame generation runtime for macOS. It applies to Netal's `main` at `bc50c7f4`. It has not been submitted there.

Two blocks of plain 3x3 convolutions make up about four fifths of that runtime's GPU time. The patch moves only those two blocks. The GPU keeps the rest.

Measured offline on one M3 Max, 1920x1080 output, 30 generated frames per second against a constant GPU load of 14.9 ms per frame. Mean of four alternating runs:

| Convolutions run on | GPU time taken per generated frame | Delay until the frame is ready |
|---|---:|---:|
| GPU | 2.51 ms | 21.8 ms |
| Neural Engine | 0.93 ms | 14.7 ms |
| For comparison: Apple's MetalFX frame interpolation | 0.88 ms | 6.3 ms |

So on this Mac the patch makes Netal cheaper on the GPU, but not cheaper than what macOS already ships.

The Neural Engine computes in 16-bit floats, which costs some precision. Against Netal's own reference mode:

| Synthetic scene | GPU, accelerated mode | Neural Engine |
|---|---:|---:|
| Camera pan | 55.3 dB | 51.1 dB |
| Moving wire | 68.2 dB | 58.0 dB |

Not tested: inside a game, on another Mac, over long sessions. Nothing was compared with an NVIDIA GPU here.

## What is not included

No model weights. Netal needs model files that each user supplies from their own copy, under the terms that come with it. The script in the patch converts those files on the user's Mac. Keep the converted models private too. `--synthetic` builds the same models with random weights for speed tests.

## Origin

The layer sizes and weight order follow Netal's published source. The patch quotes a few lines of that source as context: MIT License, Copyright (c) Nicolas W Schlaepfer.
