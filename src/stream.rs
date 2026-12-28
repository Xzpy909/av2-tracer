//! Files that hold nothing but AV2 video.

use crate::error::{DecodeError, Result};
use crate::obu::{read_obu, ObuKind};
use std::io::{self, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Ivf,
    /// OBUs that follow each other, with their sizes in front.
    Obu,
}

/// Splits a file with bare AV2 video into the pieces that [`Decoder::decode`] takes.
///
/// The file can be in the IVF format, or a plain stream of OBUs as in Annex B of the AV2
/// specification (usually named `.obu`). MP4 and Matroska files need a demuxer instead.
///
/// [`Decoder::decode`]: crate::Decoder::decode
#[derive(Clone, Debug)]
pub struct StreamReader<'a> {
    format: Format,
    rest: &'a [u8],
    frame_rate: Option<(u32, u32)>,
}

impl<'a> StreamReader<'a> {
    /// Finds out the format of a file.
    pub fn new(data: &'a [u8]) -> Result<Self, DecodeError> {
        if data.starts_with(b"DKIF") {
            return Self::ivf(data);
        }
        match read_obu(data) {
            Ok((obu, _)) if obu.kind != ObuKind::Other => {
                Ok(StreamReader { format: Format::Obu, rest: data, frame_rate: None })
            }
            _ => Err(DecodeError::Invalid("the file format is not known")),
        }
    }

    fn ivf(data: &'a [u8]) -> Result<Self> {
        if data.len() < 32 {
            return Err(DecodeError::Invalid("the IVF header is cut off"));
        }
        if &data[8..12] != b"AV02" {
            return Err(DecodeError::Unsupported("the IVF file does not hold AV2"));
        }
        let header_size = usize::from(u16::from_le_bytes([data[6], data[7]])).max(32);
        let rest = data.get(header_size..).unwrap_or(&[]);
        let number =
            |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
        let rate = (number(16), number(20));
        let frame_rate =
            Some(rate).filter(|&(numerator, denominator)| numerator > 0 && denominator > 0);
        Ok(StreamReader { format: Format::Ivf, rest, frame_rate })
    }

    /// Frames per second as a fraction, if the file has them. They are not always right.
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        self.frame_rate
    }

    fn next_ivf(&mut self) -> Result<&'a [u8]> {
        const CUT_OFF: DecodeError = DecodeError::Invalid("an IVF frame is cut off");
        if self.rest.len() < 12 {
            return Err(CUT_OFF);
        }
        let (header, rest) = self.rest.split_at(12);
        let size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]) as usize;
        if size > rest.len() {
            return Err(CUT_OFF);
        }
        let (unit, rest) = rest.split_at(size);
        self.rest = rest;
        Ok(unit)
    }

    /// Everything up to the next temporal delimiter.
    fn next_obus(&mut self) -> Result<&'a [u8]> {
        let start = self.rest;
        let (_, mut rest) = read_obu(start)?;
        while !rest.is_empty() {
            let (obu, after) = read_obu(rest)?;
            if obu.kind == ObuKind::TemporalDelimiter {
                break;
            }
            rest = after;
        }
        self.rest = rest;
        Ok(&start[..start.len() - rest.len()])
    }
}

impl<'a> Iterator for StreamReader<'a> {
    type Item = Result<&'a [u8], DecodeError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let unit = match self.format {
            Format::Ivf => self.next_ivf(),
            Format::Obu => self.next_obus(),
        };
        if unit.is_err() {
            self.rest = &[];
        }
        Some(unit)
    }
}

/// Writes an IVF file, which holds nothing but video. [`StreamReader`] reads it again.
///
/// The packets come from an [`Encoder`](crate::Encoder).
#[derive(Debug)]
pub struct IvfWriter<W> {
    output: W,
    count: u64,
}

impl<W: Write> IvfWriter<W> {
    /// Starts a file. The frame rate is a fraction, for example `(24000, 1001)`.
    pub fn new(
        mut output: W,
        width: usize,
        height: usize,
        frame_rate: (u32, u32),
    ) -> io::Result<Self> {
        // Players take the size from the video, so it does not matter if it is too large for this.
        let [width, height] = [width, height].map(|length| length.min(0xffff) as u16);
        let mut header = b"DKIF\0\0\x20\0AV02".to_vec();
        header.extend_from_slice(&width.to_le_bytes());
        header.extend_from_slice(&height.to_le_bytes());
        header.extend_from_slice(&frame_rate.0.to_le_bytes());
        header.extend_from_slice(&frame_rate.1.to_le_bytes());
        // The number of frames, which is not known yet, and four bytes without a meaning
        header.extend_from_slice(&[0; 8]);
        output.write_all(&header)?;
        Ok(IvfWriter { output, count: 0 })
    }

    /// Adds the data of the packet for the next frame.
    pub fn write(&mut self, packet: &[u8]) -> io::Result<()> {
        let size = u32::try_from(packet.len());
        let size = size.map_err(|_| io::Error::from(io::ErrorKind::InvalidInput))?;
        self.output.write_all(&size.to_le_bytes())?;
        self.output.write_all(&self.count.to_le_bytes())?;
        self.output.write_all(packet)?;
        self.count += 1;
        Ok(())
    }

    /// Ends the file, and gives back where it was written to.
    pub fn finish(mut self) -> io::Result<W> {
        self.output.flush()?;
        Ok(self.output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn units(data: &[u8]) -> Vec<Vec<u8>> {
        StreamReader::new(data).unwrap().map(|unit| unit.unwrap().to_vec()).collect()
    }

    #[test]
    fn plain_obus() {
        let first = [1, 0x08, 3, 0x10, 1, 2];
        let second = [1, 0x08, 2, 0x10, 3, 1, 0x64];
        assert_eq!(units(&[&first[..], &second[..]].concat()), [&first[..], &second[..]]);
    }

    #[test]
    fn ivf() {
        let mut data = b"DKIF\0\0\x20\0AV02".to_vec();
        data.extend_from_slice(&[64, 0, 48, 0, 30, 0, 0, 0, 1, 0, 0, 0]);
        data.resize(32, 0);
        let mut writer = IvfWriter::new(Vec::new(), 64, 48, (30, 1)).unwrap();
        for (i, unit) in [&[1, 2, 3][..], &[4][..]].into_iter().enumerate() {
            data.extend_from_slice(&[unit.len() as u8, 0, 0, 0, i as u8, 0, 0, 0, 0, 0, 0, 0]);
            data.extend_from_slice(unit);
            writer.write(unit).unwrap();
        }
        assert_eq!(writer.finish().unwrap(), data);
        assert_eq!(units(&data), [&[1, 2, 3][..], &[4][..]]);
        assert_eq!(StreamReader::new(&data).unwrap().frame_rate(), Some((30, 1)));

        data.pop();
        let mut reader = StreamReader::new(&data).unwrap();
        assert!(reader.next().unwrap().is_ok());
        assert!(reader.next().unwrap().is_err());
        assert!(reader.next().is_none());
    }

    #[test]
    fn other_files() {
        assert!(StreamReader::new(b"").is_err());
        assert!(StreamReader::new(b"RIFF1234AVI ").is_err());
        assert!(StreamReader::new(b"DKIF").is_err());
    }
}
