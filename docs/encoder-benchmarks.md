# Speed and size of the encoder

Unless it says something else, none of these pictures and videos were used to choose settings while the
encoder was developed.

## Photos

There are 12 scans of film and 14 pictures from digital cameras.

At the default speed, encoding takes about 5 seconds per megapixel on one thread, and 7 if the color
planes have the full size (4:4:4), which is the default for AVIF images. The table compares this with
the encoder of AVM 1.0.0, the reference software of AV2, at its speed 6 and as libavif uses it. It also
has one thread. Each row shows how much smaller our files are with the same score. The photos have
384x256 pixels here, and both encoders write 10 bits per sample.

| Color planes | Our speed | Time | Same SSIMULACRA2 | Same Butteraugli | Same PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4:2:0 | 6 | 0.016 times | -7.7 % | -2.1 % | +5.3 % |
| 4:2:0 | 2 | 0.039 times | -12.9 % | -7.6 % | -1.5 % |
| 4:2:0 | 0 | 0.15 times | -14.5 % | -9.4 % | -3.6 % |
| 4:4:4 | 6 | 0.023 times | -5.6 % | -10.6 % | +8.0 % |
| 4:4:4 | 2 | 0.050 times | -10.9 % | -15.5 % | +1.0 % |
| 4:4:4 | 0 | 0.17 times | -12.8 % | -17.3 % | -1.1 % |

SSIMULACRA2 and Butteraugli (3-norm) measure how different pictures look to people. PSNR measures the
mean squared error of red, green and blue. The numbers are averages over a range of qualities (BD-rate).

AVM is there to test what is possible, not for everyday use. That is why it takes about 230 seconds per
megapixel. It aims at a high PSNR. Our encoder aims at pictures that look good: it spends more bits on
smooth and dark areas, where people see errors best, and fewer on texture.

The next table shows how much smaller AVIF images are than those from
[av1-tracer](https://github.com/Xzpy909/av1-tracer) 0.2.0, both in 4:4:4 with 8 bits and with their
default speed. Encoding takes 4.4 times as long for the scans, and 2.4 times for the others.

| Photos | Same SSIMULACRA2 | Same Butteraugli | Same PSNR |
| --- | ---: | ---: | ---: |
| 12 scans with 0.4 megapixels | -6.0 % | -8.6 % | -10.0 % |
| 14 digital photos with 1.6 megapixels | -10.0 % | -15.1 % | -12.1 % |

With 10 instead of 8 bits per sample (`--bits 10`), the scans are another 5 % smaller with the same
score, and half of the other photos more than 8 %, although all of them only have 8 bits. This helps
smooth pictures the most, because 8 bits are not enough there for a high quality.

Compared with the default speed, the other levels need this much time on one thread, and make files
with this size at the same quality:

| Speed | 4:4:4 | | 4:2:0 | |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3.1 times | -2.2 % | 4.2 times | -1.9 % |
| 1 | 1.4 times | -1.1 % | 1.6 times | -0.8 % |
| 2 | 1 | | 1 | |
| 3 | 0.72 times | +1.6 % | 0.70 times | +1.9 % |
| 4 | 0.66 times | +1.9 % | 0.64 times | +2.3 % |
| 5 | 0.47 times | +5.0 % | 0.46 times | +5.1 % |
| 6 | 0.42 times | +6.2 % | 0.39 times | +6.3 % |
| 7 | 0.38 times | +8.7 % | 0.31 times | +9.1 % |
| 8 | 0.34 times | +10.3 % | 0.26 times | +9.8 % |
| 9 | 0.30 times | +13.4 % | 0.23 times | +13.1 % |

The sizes are averages for the three scores from above, at qualities from 40 to 80.

The higher the quality is, the more there is to encode, except for 100. For 6 of the scans in 4:4:4,
one thread of a server needs this many seconds per megapixel:

| Quality | Speed 2 | Speed 5 | Speed 7 | Speed 9 |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 5.2 | 2.9 | 2.5 | 2.1 |
| 60 | 7.2 | 3.6 | 2.7 | 2.2 |
| 80 | 8.4 | 4.0 | 2.9 | 2.2 |
| 90 | 10.3 | 4.6 | 3.2 | 2.5 |
| 96 | 12.5 | 5.3 | 3.3 | 2.4 |
| 100 | 3.1 | 2.4 | 2.3 | 2.2 |

With 4 threads, it takes half as long for photos of this size, and 0.39 times for one with 1.6
megapixels.

Nothing gets lost with a quality of 100. The 12 scans are 7 % smaller then than those from av1-tracer,
and 20 % smaller than PNG files. Lossless WebP is better at this: its files are 10 % smaller.

## Screenshots and drawings

These are 8 pictures with 1280x700 pixels: an article, code, a dashboard, a drawing, a page with
photos, pixel art, a table and a terminal. This shows how much smaller our files are with the same
score, in 4:4:4 and at the default speed. AVM has 10 bits per sample here, and so have our files that
are compared with it.

| Compared with | Time | Same SSIMULACRA2 | Same Butteraugli | Same PSNR |
| --- | ---: | ---: | ---: | ---: |
| av1-tracer 0.2.0 | 2.5 times | -20.1 % | -19.0 % | -22.9 % |
| AVM 1.0.0, speed 6 | 0.06 times | -34.9 % | -40.5 % | -37.4 % |

One thread needs about 7 seconds per megapixel.

If nothing may get lost (`--lossless`), the 8 files together have this size:

| | Kilobytes |
| --- | ---: |
| av2-tracer with `--bits 10` | 796 |
| av2-tracer | 921 |
| av1-tracer | 1258 |
| PNG | 2272 |
| WebP | 758 |

## Videos

These are 8 clips with 33 frames, 480x270 pixels and 10 bits per sample: a concert, a game, a lesson,
a music video, news, sports, a television show and somebody who talks to the camera. The table compares
our files with those from av1-tracer 0.4.0 at the same speed level. Both have one thread.

| Speed | Time | Same SSIMULACRA2 | Same Butteraugli | Same PSNR |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 1.7 times | -0.3 % | -0.7 % | -4.8 % |
| 5 | 1.5 times | +2.2 % | +2.4 % | -3.1 % |

All frames are measured. The PSNR has 6 parts for luma and one for each color plane.

So for now, most videos are about as large as with AV1. It depends on what they show. This is the size at
speed 5 with the same SSIMULACRA2. These clips were also used to choose settings of the encoder:

| Videos | Size |
| --- | ---: |
| 5 recorded screens with text, 1280x720 | -20 % |
| 23 short pieces of anime, 640x360 | -6 % |
| 4 pieces of anime that hardly move, 129 frames | -4 % |
| 16 mixed clips from cameras, games and cartoons | +0.5 % |

The worst ones are 22 % larger: one with a very fast camera, and a recorded screen that was made smaller,
so that its letters are not sharp. av1-tracer also has blocks with 128x128 samples in videos, which saved
2 to 13 % there. This encoder does not use them yet.

One thread needs about 2 seconds per megapixel at the default speed.

Compared with that, the other speed levels need this much time, and make files with this size at the same
quality. This was measured with 17 frames and small parts of the 8 clips (256x144 pixels):

| Speed | Time | Size |
| ---: | ---: | ---: |
| 0 | 3.7 times | -3.4 % |
| 1 | 1.7 times | -1.5 % |
| 2 | 1 | |
| 3 | 0.81 times | +1.2 % |
| 4 | 0.50 times | +4.1 % |
| 5 | 0.45 times | +5.2 % |
| 6 | 0.38 times | +7.7 % |
| 7 | 0.30 times | +10.0 % |
| 8 | 0.22 times | +14.1 % |
| 9 | 0.21 times | +19.2 % |
