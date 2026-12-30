//! Decodes an AV2 file and writes the raw samples, one frame after the other.
//!
//! Usage: `av2dec [--threads COUNT] INPUT [OUTPUT]`. The input is an `.ivf` or `.obu` file, and `-` as
//! output stands for the standard output. Samples with more than 8 bits are written as two bytes,
//! the lower one first.

#[path = "shared/version.rs"]
mod version;

use av2_tracer::{Decoder, Frame, StreamReader};
use std::error::Error;
use std::io::{BufWriter, Write};

fn main() -> Result<(), Box<dyn Error>> {
    if version::is_asked("av2dec") {
        return Ok(());
    }
    let mut decoder = Decoder::new();
    let mut arguments = std::env::args().skip(1).peekable();
    if arguments.next_if_eq("--threads").is_some() {
        let threads = arguments.next().ok_or("the number of threads is missing")?;
        decoder.set_threads(threads.parse()?);
    }
    let input = arguments.next().ok_or("usage: av2dec [--threads COUNT] INPUT [OUTPUT]")?;
    let mut output: Option<Box<dyn Write>> = match arguments.next().as_deref() {
        None => None,
        Some("-") => Some(Box::new(std::io::stdout().lock())),
        Some(path) => Some(Box::new(BufWriter::new(std::fs::File::create(path)?))),
    };

    let data = std::fs::read(input)?;
    let mut count = 0;
    let start = std::time::Instant::now();
    let mut write_all = |frames: Vec<Frame>| {
        count += frames.len();
        match &mut output {
            Some(output) => frames.iter().try_for_each(|frame| write_frame(output, frame)),
            None => Ok(()),
        }
    };
    for unit in StreamReader::new(&data)? {
        write_all(decoder.decode(unit?)?)?;
    }
    write_all(decoder.finish())?;
    eprintln!("{count} frames in {:.2} seconds", start.elapsed().as_secs_f64());
    Ok(())
}

fn write_frame(output: &mut impl Write, frame: &Frame) -> std::io::Result<()> {
    let mut bytes = Vec::new();
    for plane in frame.planes() {
        for row in plane.rows() {
            if frame.bit_depth() == 8 {
                bytes.extend(row.iter().map(|&sample| sample as u8));
            } else {
                bytes.extend(row.iter().flat_map(|sample| sample.to_le_bytes()));
            }
        }
    }
    output.write_all(&bytes)
}
