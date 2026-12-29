# Speed and size of the encoder

The encoder only makes key frames so far, so everything here is about photos.

At the default speed, encoding takes about 5 seconds per megapixel on one thread, and 7.5 if the color
planes have the full size (4:4:4), which is the default for AVIF images. The table compares this with
the encoder of AVM 1.0.0, the reference software of AV2, which also has one thread. Each row shows how
much smaller the files are with the same score. It is for 12 photos with 384x256 pixels that were not
used while the encoder was developed.

| Compared with | Our speed | Time | Same SSIMULACRA2 | Same Butteraugli | Same PSNR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Photos (4:2:0): AVM, speed 6 | 6 | 0.005 times | +4.8 % | +6.0 % | +3.9 % |
| Photos (4:2:0): AVM, speed 6 | 2 | 0.011 times | -1.4 % | +0.4 % | -3.2 % |
| Photos (4:2:0): AVM, speed 6 | 0 | 0.040 times | -4.1 % | -2.8 % | -5.5 % |
| Photos (4:4:4): libavif with AVM, speed 6 | 2 | 0.039 times | +2.0 % | +1.0 % | -10.2 % |
| Photos (4:2:0): AVM, speed 2 | 0 | 0.007 times | +6.9 % | +6.3 % | +4.5 % |

The last row is for 6 other photos, which were also used during the development. AVM is there to test
what is possible, not for everyday use. That is why it takes 200 to 400 seconds per megapixel at speed 6,
and 2700 at speed 2. Its speeds from 7 to 9 are not faster for single pictures.

SSIMULACRA2 and Butteraugli (3-norm) measure how different pictures look to people. PSNR measures the
mean squared error: in 4:4:4 that of red, green and blue, and in 4:2:0 that of the three planes, where
luma counts six times as much as each of the others. The numbers are averages over a range of qualities
(BD-rate).

AVIF images of the same photos with their full size of 768x512 pixels are 21 % smaller than those from
[av1-tracer](https://github.com/Xzpy909/av1-tracer) 0.2.0 with the same PSNR, both with their default
speed. But with the same SSIMULACRA2 or Butteraugli score, they are 14 % larger. The reason is that
people see errors in smooth areas better than in texture, and av1-tracer spends more bits there. This
encoder treats all areas alike so far. It also takes 4 times as long.

Compared with the default speed, the other levels need this much time on one thread, and make files
with this size at the same quality:

| Speed | 4:4:4 | | 4:2:0 | |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 3.3 times | -2.7 % | 4.2 times | -2.6 % |
| 1 | 1.6 times | -1.0 % | 1.6 times | -1.1 % |
| 2 | 1 | | 1 | |
| 3 | 0.73 times | +1.7 % | 0.71 times | +1.7 % |
| 4 | 0.68 times | +1.7 % | 0.63 times | +1.8 % |
| 5 | 0.45 times | +4.6 % | 0.46 times | +4.7 % |
| 6 | 0.40 times | +6.5 % | 0.38 times | +6.7 % |
| 7 | 0.34 times | +8.3 % | 0.28 times | +8.7 % |
| 8 | 0.31 times | +9.3 % | 0.25 times | +10.3 % |
| 9 | 0.27 times | +13.3 % | 0.21 times | +14.1 % |

The sizes are averages for the three scores from above, for the 12 photos with their full size, at
qualities from 40 to 80.

The higher the quality is, the more there is to encode, except for 100. For 6 of these photos in 4:4:4,
one thread of a server needs this many seconds per megapixel:

| Quality | Speed 2 | Speed 5 | Speed 7 | Speed 9 |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 6.0 | 3.0 | 2.4 | 2.0 |
| 60 | 7.5 | 3.4 | 2.6 | 2.1 |
| 80 | 8.8 | 3.9 | 2.8 | 2.3 |
| 90 | 10.8 | 4.7 | 3.1 | 2.3 |
| 96 | 13.6 | 5.6 | 3.7 | 2.9 |
| 100 | 3.1 | 2.3 | 2.3 | 2.2 |

With 4 threads, it takes 0.38 times as long for photos of this size, and 0.32 times for one with 1.6
megapixels.

Nothing gets lost with a quality of 100. The 12 photos are 7 % smaller then than those from av1-tracer,
and 20 % smaller than PNG files. Lossless WebP is better at this: its files are 10 % smaller.
