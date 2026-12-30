//! Takes packets and gives frames.

use crate::error::{DecodeError, Result};
use crate::frame::Frame;
use crate::header::{SequenceHeader, StreamInfo};
use crate::obu::{read_obu, ObuKind};
use crate::stream_decoder::StreamDecoder;
use crate::threads::{default_threads, Threads};

/// Decodes AV2 video.
///
/// Pass the data of each packet to [`decode`](Self::decode), in the order of the file, and call
/// [`finish`](Self::finish) after the last one. After an error, go on with the next packet.
///
/// Some videos have several versions of each picture, for example in different sizes. All of them
/// come out, and [`Frame::layer`] tells them apart.
pub struct Decoder {
    max_samples: usize,
    threads: Threads,
    /// Whether the packets are images, and not a video.
    is_image: bool,
    /// The videos in the stream with their numbers. Usually there is only one.
    streams: Vec<(u8, StreamDecoder)>,
    /// The frames to give out for this packet.
    shown: Vec<Frame>,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// A decoder that has not seen any data yet.
    pub fn new() -> Self {
        Decoder {
            max_samples: 16384 * 16384,
            threads: Threads::new(default_threads()),
            is_image: false,
            streams: Vec::new(),
            shown: Vec::new(),
        }
    }

    /// Frames with more luma samples than this give an error. The default is 16384 * 16384.
    ///
    /// A few bytes are enough to ask for a very large frame, so this keeps damaged files from
    /// using up the memory.
    pub fn set_max_samples(&mut self, max_samples: usize) {
        self.max_samples = max_samples;
    }

    /// The largest number of threads to use, by default one for each CPU core. The result does not
    /// depend on it.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = Threads::new(threads);
        for (_, stream) in &mut self.streams {
            stream.threads = self.threads;
            stream.shown.threads = self.threads;
        }
    }

    /// Prepares the decoder for the images of an AVIF file. A file whose packets have a lot of
    /// frames then gives an error, because it would only take time and memory.
    pub(crate) fn set_image(&mut self) {
        self.is_image = true;
    }

    /// Decodes a packet of a video, which is called a temporal unit. Usually this gives one
    /// frame, but frames can also come later when their order in the file is different.
    pub fn decode(&mut self, data: &[u8]) -> Result<Vec<Frame>, DecodeError> {
        for (_, stream) in &mut self.streams {
            stream.start_packet();
        }
        // Frames that were decoded before an error come with the next packet.
        self.decode_unit(data)?;
        Ok(std::mem::take(&mut self.shown))
    }

    /// Gives the frames that are still missing at the end of a video. After this, the decoder can
    /// go on with another one.
    pub fn finish(&mut self) -> Vec<Frame> {
        for (number, stream) in &mut self.streams {
            stream.finish();
            collect_frames(*number, stream, &mut self.shown);
        }
        std::mem::take(&mut self.shown)
    }

    fn decode_unit(&mut self, mut data: &[u8]) -> Result<()> {
        /// The number for OBUs that belong to all videos of the stream.
        const ALL: u8 = 31;
        while !data.is_empty() {
            let (obu, rest) = read_obu(data)?;
            data = rest;
            let is_for_all = obu.stream == ALL || obu.kind == ObuKind::TemporalDelimiter;
            if !is_for_all && self.streams.iter().all(|&(number, _)| number != obu.stream) {
                self.streams.push((obu.stream, StreamDecoder::new(self.threads)));
                self.streams.sort_by_key(|&(number, _)| number);
            }
            for (number, stream) in &mut self.streams {
                if is_for_all || *number == obu.stream {
                    let result = stream.decode(&obu, self.max_samples);
                    collect_frames(*number, stream, &mut self.shown);
                    result?;
                }
            }
            if self.is_image {
                self.check_image()?;
            }
        }
        self.streams.iter().try_for_each(|(_, stream)| stream.check_complete())
    }

    /// Checks that a packet does not have more frames than an image can need.
    fn check_image(&self) -> Result<()> {
        /// An image can have some hidden frames and layers.
        const MAX_FRAMES: usize = 64;
        const MAX_LARGE_FRAMES: usize = 8;
        let count: usize = self.streams.iter().map(|(_, stream)| stream.frame_count).sum();
        // Tiny frames take some memory too.
        let samples = self.shown.iter().map(|frame| (frame.width() * frame.height()).max(4096));
        let max_samples = self.max_samples.max(4096).saturating_mul(MAX_LARGE_FRAMES);
        if count > MAX_FRAMES || samples.sum::<usize>() > max_samples {
            return Err(DecodeError::Unsupported("images made of so many frames"));
        }
        Ok(())
    }
}

/// Moves the frames that a stream shows to those of the packet.
fn collect_frames(number: u8, stream: &mut StreamDecoder, shown: &mut Vec<Frame>) {
    shown.extend(stream.shown.frames.drain(..).map(|frame| Frame { stream: number, ..frame }));
}

/// Reads the properties of a video from the start of its data, without decoding anything.
pub fn read_info(mut data: &[u8]) -> Result<StreamInfo, DecodeError> {
    while !data.is_empty() {
        let (obu, rest) = read_obu(data)?;
        if obu.kind == ObuKind::SequenceHeader {
            return Ok(SequenceHeader::parse(obu.payload)?.info);
        }
        data = rest;
    }
    Err(DecodeError::Invalid("there is no sequence header"))
}
