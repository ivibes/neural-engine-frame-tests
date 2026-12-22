# Lessons for neural graphics on Apple GPUs

Notes from speeding up neural upscaling and frame generation shaders that were first written for another GPU. Everything was measured offline on one M3 Max with 30 GPU cores, macOS 27.2.

## Do not imitate the other GPU

Shaders ported from another vendor often copy its exact arithmetic: how its texture unit rounds, and small tables that correct its fast division and square root. On Apple GPUs that costs time and adds nothing you can see.

We replaced those parts step by step in the output shader of a transformer upscaler. Each row adds to the one above. Times are for the whole upscale, 1110x624 to 1920x1080:

| Output shader | GPU time | Match with the original GPU's picture |
|---|---:|---:|
| Built-in `log2` and `exp2` only | 8.26 ms | 61.63 dB |
| Plain texture filtering in floats | 7.87 ms | 61.64 dB |
| Plain `1/x` and `rsqrt`, no correction tables | 7.39 ms | 61.62 dB |
| Compiled with fast math | 7.31 ms | 61.64 dB |

That is 11.5% less GPU time with no measurable loss in this test. The conditions and limits are in [this comment](https://github.com/nschlaepfer/Netal/pull/5#issuecomment-7959283999).

## Let the GPU wait for itself

If one GPU step needs the result of another, order them with a `MTLSharedEvent`. In our test, stopping the CPU until the GPU was done cost 0.29 ms each time. The event cost 0.05 ms. At 16 such points per frame that is 4.6 ms against 0.7 ms.

## Use a second queue for a reason

A separate command queue is essential when work leaves the GPU, as the [main results](README.md#results) show. For frame generation that stays on the GPU it gave us nothing: 25.18 ms per frame against 25.15 ms on the same queue.

## Distrust small gains

- Our first run of that queue test showed a 0.5 ms gain. Six alternating runs showed none.
- Alternate the variants, repeat, and measure the load alone before and after.
- Background jobs changed our results more than most optimizations did. The benchmark here warns about that.
- Compare the pictures too. Fast is easy if the image may change.

## Open questions for M5

The M5 has neural accelerators inside its GPU cores. We have no M5, so none of this is tested:

- Does the GPU row in our [results](README.md#results) improve enough to make the Neural Engine unnecessary?
- How much does a transformer gain when its matrix multiplications use Metal tensors or Metal Performance Primitives?
- Is the Neural Engine still free of cost for the GPU there?

If you have an M5, or any chip other than an M3 Max, please run the [benchmark](README.md#run-it-on-your-mac) and open an issue with the output.
