# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["coremltools==9.0", "numpy"]
# ///
"""Builds two small test networks with random weights as Core ML packages in models/.

conv:       a plain encoder-decoder of 3x3 convolutions, 640x368 in and out
attention:  a plain window transformer on a 160x96 grid (8x8 windows, 128 channels, 4 heads)

They are our own generic networks. They produce noise. Only their speed means anything.
"""
import shutil
from pathlib import Path

import coremltools as ct
import numpy as np
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

HALF = np.float16
rng = np.random.default_rng(0)


def random(*shape):
    return (rng.standard_normal(shape) * 0.05).astype(HALF)


def conv(x, inputs, outputs, size=3):
    return mb.conv(x=x, weight=random(outputs, inputs, size, size), bias=random(outputs), pad=[size // 2] * 4, pad_type='custom')


def conv_network(x):
    layer = lambda x, i, o: mb.leaky_relu(x=conv(x, i, o), alpha=HALF(0.01))
    down = lambda x: mb.avg_pool(x=x, kernel_sizes=[2, 2], strides=[2, 2], pad_type='valid')
    up = lambda x: mb.upsample_bilinear(x=x, scale_factor_height=2, scale_factor_width=2, align_corners=False)
    x = down(layer(down(layer(down(layer(x, 8, 48)), 48, 64)), 64, 96))
    for _ in range(4):
        x = mb.add(x=layer(layer(x, 96, 96), 96, 96), y=x)
    x = up(layer(up(layer(x, 96, 96)), 96, 64))
    return conv(up(layer(x, 64, 48)), 48, 8)


def attention_network(x, blocks=6, channels=128, heads=4, window=8, height=96, width=160):
    rows, columns, head = height // window, width // window, channels // heads
    count, tokens = rows * columns, window * window

    def attention(x):
        q, k, v = mb.split(x=conv(x, channels, 3 * channels, 1), num_splits=3, axis=1)

        def windows(t):   # 1, C, H, W -> heads * windows, tokens, head channels
            t = mb.reshape(x=t, shape=[heads * head, rows, window, columns * window])
            t = mb.reshape(x=t, shape=[heads * head * rows, window, columns, window])
            t = mb.reshape(x=mb.transpose(x=t, perm=[0, 2, 1, 3]), shape=[heads, head, count, tokens])
            return mb.transpose(x=t, perm=[0, 2, 3, 1])

        q, k, v = windows(q), windows(k), windows(v)
        weights = mb.softmax(x=mb.mul(x=mb.matmul(x=q, y=k, transpose_y=True), y=HALF(head ** -0.5)), axis=-1)
        t = mb.transpose(x=mb.matmul(x=weights, y=v), perm=[0, 3, 1, 2])
        t = mb.reshape(x=t, shape=[heads * head * rows, columns, window, window])
        t = mb.reshape(x=mb.transpose(x=t, perm=[0, 2, 1, 3]), shape=[1, channels, height, width])
        return conv(t, channels, channels, 1)

    x = conv(x, 8, channels, 1)
    for _ in range(blocks):
        x = mb.add(x=x, y=attention(x))
        x = mb.add(x=x, y=conv(mb.relu(x=conv(x, channels, 4 * channels, 1)), 4 * channels, channels, 1))
    return conv(x, channels, 8, 1)


if __name__ == '__main__':
    out = Path(__file__).parent / 'models'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    for name, network, height, width in (('conv', conv_network, 368, 640), ('attention', attention_network, 96, 160)):
        @mb.program(input_specs=[mb.TensorSpec(shape=(1, 8, height, width), dtype=types.fp16)], opset_version=ct.target.iOS18)
        def program(x):
            return mb.identity(x=network(x), name='y')
        model = ct.convert(program, convert_to='mlprogram', compute_precision=ct.precision.FLOAT16,
                           minimum_deployment_target=ct.target.iOS18, skip_model_load=True)
        model.save(str(out / f'{name}.mlpackage'))
        print('wrote', out / f'{name}.mlpackage')
