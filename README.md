# Can the Neural Engine take work off a busy GPU?

Games on Apple Silicon are usually limited by the GPU, while the Neural Engine sits idle. Upscaling, frame generation and similar effects are neural networks. This repository tests whether moving such a network to the Neural Engine gives the GPU its time back.

**Short answer, from one M3 Max:** yes for a small convolution network, if it has its own command queue. A small transformer also freed the GPU, but took 63 ms per run, too slow for real-time frames.

## Results

M3 Max with 30 GPU cores, macOS 27.2. The renderer alone takes 14.87 ms per frame. Each network is asked to run 30 times a second. Median of three rounds:

| Network | Runs on | GPU time taken per run | Delay until ready | Runs per second reached |
|---|---|---:|---:|---:|
| Convolutions, 640x368 | GPU | 1.65 ms | 14.2 ms | 30 |
| Convolutions, 640x368 | **Neural Engine, own queue** | **0.01 ms** | **4.9 ms** | 30 |
| Convolutions, 640x368 | Neural Engine, renderer's queue | 3.25 ms | 27.5 ms | 30 |
| Transformer, 160x96 tokens | GPU | 5.58 ms | 32.7 ms | 30 |
| Transformer, 160x96 tokens | Neural Engine, own queue | 0.01 ms | 62.9 ms | 16 |
| Transformer, 160x96 tokens | Neural Engine, renderer's queue | 63.4 ms | 93.1 ms | 11 |

Core ML placed every operation of both networks on the Neural Engine. The two networks differ in size, so compare the rows within one network. A differently written transformer may run faster there.

## Run it on your Mac

You need Xcode, [uv](https://docs.astral.sh/uv/) and macOS 15 or newer. It has only run on macOS 27.2.

```sh
./run.sh
```

It builds two small networks with random weights and tests each for about 40 seconds. Close other apps first. The tool prints `NOISY` when something else disturbs the GPU. **Results from other chips are welcome, M5 most of all.** Open an issue with the full output.

## How it works

A synthetic renderer keeps the GPU full with two frames in flight. The network runs 30 times a second beside it. The slowdown of the renderer is the GPU time the network took.

For the Neural Engine, the GPU writes the input into shared memory, signals an event and waits. The CPU gets the signal and starts the Core ML prediction on the same memory. When it finishes, it signals the GPU to continue. No pixels are copied by the CPU.

## What we learned

- **Give the network its own command queue.** On the renderer's queue, the wait for the Neural Engine also stops the renderer.
- **Check the delay, not only the GPU time.** The result has to arrive before the frame is shown.
- **You cannot force the Neural Engine.** Core ML decides. The tool prints where it placed each operation.
- **Precision drops to 16-bit floats.** Test the picture as well as the speed.

[LESSONS.md](LESSONS.md) has more, including how to speed up shaders ported from another GPU and what we would try on an M5.

## A real case

[netal-frame-generation](netal-frame-generation/) applies this to an existing frame generation runtime. GPU time per generated frame fell from 2.51 to 0.93 ms. Apple's own MetalFX frame interpolation takes 0.88 ms, so it gave no advantage over what macOS already ships.

## Limits

One Mac, offline, no game. The renderer here does mostly arithmetic and uses little memory bandwidth, so a real renderer may lose more. The test networks are generic and produce noise. They measure speed, not picture quality.

## License and authorship

MIT, see [LICENSE](LICENSE). The patch folder has its own [origin note](netal-frame-generation/README.md#origin). Claude (Claude Code) wrote the code and the text and ran the tests on my Mac, on my behalf.
