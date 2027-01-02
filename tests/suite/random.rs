//! Random clips, to find errors that nobody thought of. Text, noise, flat squares, lines and copies of
//! other places cover each other, and move. Sizes, formats and settings are random too.

use crate::damage::Random;
use crate::videos::{decode, raw_samples};
use av2_tracer::{ChromaLayout, ColorInfo, Encoder, EncoderSettings, Frame, IvfWriter, Packet};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

/// A clip, and how to encode it. Everything only depends on its number.
pub struct Clip {
    pub number: u64,
    pub name: String,
    pub frames: Vec<Frame>,
    pub settings: EncoderSettings,
}

/// One of some values.
fn pick<T: Copy>(random: &mut Random, values: &[T]) -> T {
    values[random.below(values.len())]
}

/// A large picture with the numbers of colors.
struct Canvas {
    width: usize,
    height: usize,
    samples: Vec<u8>,
    /// Which samples of letters with 8x8 samples are not empty.
    letters: Vec<[bool; 64]>,
}

/// How many colors there are.
const COLORS: usize = 8;

/// How far frames can move on a canvas.
const MARGIN: usize = 48;

impl Canvas {
    fn new(width: usize, height: usize, random: &mut Random) -> Self {
        let (width, height) = (width + MARGIN, height + MARGIN);
        let letter = |_| std::array::from_fn(|i| i % 8 < 6 && i < 56 && random.below(5) < 2);
        let letters = (0..12).map(letter).collect();
        let mut canvas = Canvas { width, height, samples: vec![0; width * height], letters };
        for _ in 0..random.below(12) {
            canvas.add_piece(random);
        }
        canvas
    }

    /// Draws something in a random place.
    fn add_piece(&mut self, random: &mut Random) {
        let step = pick(random, &[1, 4, 8, 8, 16]);
        let mut place = |side: usize| {
            let size = 1 + random.below(side.min(180));
            let start = random.below(side - size + 1) / step * step;
            start..start + size
        };
        let (rows, columns) = (place(self.height), place(self.width));
        let from = (place(self.height).start, place(self.width).start);
        let (color, few) = (random.below(COLORS) as u8, 1 + random.below(COLORS));
        match random.below(8) {
            0 | 1 => self.write(rows, columns, color, random),
            2 | 3 => self.copy(rows, columns, from),
            4 => self.fill(rows, columns, |_, _, _| color),
            // Flat squares between very detailed ones
            5 => {
                let flat: [bool; 64] = std::array::from_fn(|_| random.below(2) == 0);
                self.fill(rows, columns, |y, x, _| match flat[y / 8 % 8 * 8 + x / 8 % 8] {
                    true => color,
                    false => random.below(few) as u8,
                });
            }
            6 => self.fill(rows, columns, |y, _, old| if y % 3 == 0 { color } else { old }),
            _ => self.fill(rows, columns, |_, _, _| random.below(few) as u8),
        }
    }

    /// Replaces samples. `color` gets their row, their column, and their color.
    fn fill(
        &mut self,
        rows: Range<usize>,
        columns: Range<usize>,
        mut color: impl FnMut(usize, usize, u8) -> u8,
    ) {
        for y in rows {
            for x in columns.clone() {
                let sample = &mut self.samples[y * self.width + x];
                *sample = color(y, x, *sample);
            }
        }
    }

    fn write(&mut self, rows: Range<usize>, columns: Range<usize>, color: u8, random: &mut Random) {
        let letters = self.letters.clone();
        let text: [usize; 64] = std::array::from_fn(|_| random.below(letters.len() + 2));
        let (top, left) = (rows.start, columns.start);
        self.fill(rows, columns, |y, x, old| {
            let (y, x) = (y - top, x - left);
            let letter = letters.get(text[(y / 8 * 7 + x / 8) % 64]);
            let is_empty = letter.map_or(true, |letter| !letter[y % 8 * 8 + x % 8]);
            if is_empty {
                old
            } else {
                color
            }
        });
    }

    /// Copies an area from another place, as far as there is one.
    fn copy(&mut self, rows: Range<usize>, columns: Range<usize>, (y, x): (usize, usize)) {
        let count = columns.len().min(self.width - x);
        for (i, row) in rows.enumerate().take(self.height - y) {
            let start = (y + i) * self.width + x;
            self.samples.copy_within(start..start + count, row * self.width + columns.start);
        }
    }
}

impl Clip {
    pub fn new(number: u64) -> Self {
        let mut random = Random((number + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let random = &mut random;
        let mut side = || match random.below(3) {
            0 => 1 + random.below(40),
            1 => pick(random, &[64, 128, 192, 256]) + random.below(21) - 10,
            _ => 40 + random.below(260),
        };
        let (mut width, mut height) = (side(), side());
        let count = pick(random, &[1, 1, 1, 2, 3, 5, 9, 18]);
        if count > 5 {
            (width, height) = (width.min(150), height.min(100));
        }
        let layouts = [ChromaLayout::Yuv420, ChromaLayout::Yuv422, ChromaLayout::Yuv444];
        let layout = match random.below(7) {
            0 => ChromaLayout::Monochrome,
            other => layouts[other % 3],
        };
        let bit_depth = pick(random, &[8, 10]);
        let transfer = pick(random, &[1, 1, 1, 16, 18]);
        let color = match transfer {
            1 => ColorInfo::default(),
            _ => ColorInfo { transfer, full_range: random.below(2) == 0, ..ColorInfo::HDR },
        };

        let max = (1 << bit_depth) - 1;
        let mut colors = [[0; 3]; COLORS];
        for color in &mut colors {
            *color = [(); 3].map(|_| {
                let any = random.below(max + 1);
                pick(random, &[0, max, max / 2, any])
            });
        }
        let mut canvas = Canvas::new(width, height, random);
        let speed = [(); 2].map(|_| pick(random, &[0, 0, 1, 2, 5]));
        let (grain, fades) = (pick(random, &[0, 0, 0, 2, 30]), random.below(5) == 0);
        let (changes, cuts) = (pick(random, &[0, 0, 1, 4]), random.below(6) == 0);
        let frames = (0..count).map(|i| {
            if cuts && i > 0 && random.below(4) == 0 {
                canvas = Canvas::new(width, height, random);
            }
            if random.below(4) < changes {
                canvas.add_piece(random);
            }
            let [top, left] = speed.map(|speed| (i * speed).min(MARGIN));
            let planes = (0..layout.planes()).map(|plane| {
                let (shift_x, shift_y) = if plane > 0 { layout.shifts() } else { (0, 0) };
                let (width, height) = ((width + shift_x) >> shift_x, (height + shift_y) >> shift_y);
                let sample = |i: usize| {
                    let (y, x) = (top + ((i / width) << shift_y), left + ((i % width) << shift_x));
                    let color = canvas.samples[y * canvas.width + x];
                    colors[usize::from(color)][plane]
                };
                (0..width * height)
                    .map(|n| {
                        let sample = match fades {
                            true => sample(n) * (count - i) / count,
                            false => sample(n),
                        };
                        (sample + random.below(grain + 1)).min(max) as u16
                    })
                    .collect()
            });
            let planes: Vec<Vec<u16>> = planes.collect();
            let planes: Vec<&[u16]> = planes.iter().map(Vec::as_slice).collect();
            Frame::new(width, height, bit_depth, layout, color, &planes).unwrap()
        });
        let frames = frames.collect();

        let mut settings = EncoderSettings::default();
        settings.quantizer = pick(random, &[1, 20, 60, 100, 100, 140, 255]);
        settings.speed = random.below(1 + usize::from(EncoderSettings::MAX_SPEED)) as u8;
        settings.bit_depth = Some(bit_depth);
        let name = format!("clip {number}, {width}x{height}, {layout:?}, {count} frames");
        Clip { number, name, frames, settings }
    }

    /// Encodes the clip, and gives the file and the raw samples that decoders should get.
    pub fn encode(&self) -> (Vec<u8>, Vec<u8>) {
        let mut encoder = Encoder::new(self.settings.clone()).unwrap();
        let mut packets: Vec<Packet> =
            self.frames.iter().flat_map(|frame| encoder.encode(frame).unwrap()).collect();
        packets.extend(encoder.finish().unwrap());
        let (width, height) = (self.frames[0].width(), self.frames[0].height());
        let mut writer = IvfWriter::new(Vec::new(), width, height, (25, 1)).unwrap();
        packets.iter().for_each(|packet| writer.write(&packet.data).unwrap());
        let samples = packets.iter().flat_map(|packet| raw_samples(&packet.frame)).collect();
        (writer.finish().unwrap(), samples)
    }
}

/// Checks some clips on several threads.
pub fn for_clips(numbers: Range<u64>, check: impl Fn(Clip) + Sync) {
    let next = AtomicU64::new(numbers.start);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| loop {
                let number = next.fetch_add(1, Ordering::Relaxed);
                if number >= numbers.end {
                    return;
                }
                check(Clip::new(number));
            });
        }
    });
}

#[test]
fn random_clips() {
    for_clips(0..100, |clip| {
        let (file, expected) = clip.encode();
        let frames = decode(&file).expect(&clip.name);
        let samples: Vec<u8> = frames.iter().flat_map(raw_samples).collect();
        assert!(samples == expected, "{}: the decoder gets something else", clip.name);
    });
}
