//! Weight files so a finished step can be loaded later, or committed.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;

use rand::Rng;

use crate::data::Vocab;
use crate::model::{Config, Gpt};

const MAGIC: &[u8; 4] = b"RTLM";
const VERSION: u32 = 1;

pub fn save(path: &Path, step: usize, vocab: &Vocab, model: &Gpt) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = File::create(path)?;
    file.write_all(MAGIC)?;
    write_u32(&mut file, VERSION)?;
    write_u32(&mut file, step as u32)?;
    write_u32(&mut file, model.config.block_size as u32)?;
    write_u32(&mut file, model.config.n_embd as u32)?;
    write_u32(&mut file, model.config.n_head as u32)?;
    write_u32(&mut file, model.config.n_layer as u32)?;
    let vocab_bytes: String = vocab.chars.iter().collect();
    write_u32(&mut file, vocab_bytes.len() as u32)?;
    file.write_all(vocab_bytes.as_bytes())?;
    write_u32(&mut file, model.params.len() as u32)?;
    for param in &model.params {
        write_matrix(&mut file, param.data.rows, param.data.cols, &param.data.data)?;
        write_matrix(&mut file, param.moment.rows, param.moment.cols, &param.moment.data)?;
        write_matrix(
            &mut file,
            param.velocity.rows,
            param.velocity.cols,
            &param.velocity.data,
        )?;
    }
    Ok(())
}

pub fn load(path: &Path, rng: &mut impl Rng) -> io::Result<(usize, Vocab, Gpt)> {
    let mut file = File::open(path)?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(invalid("checkpoint magic does not match"));
    }
    let version = read_u32(&mut file)?;
    if version != VERSION {
        return Err(invalid("unsupported checkpoint version"));
    }
    let step = read_u32(&mut file)? as usize;
    let config = Config {
        block_size: read_u32(&mut file)? as usize,
        n_embd: read_u32(&mut file)? as usize,
        n_head: read_u32(&mut file)? as usize,
        n_layer: read_u32(&mut file)? as usize,
        vocab: 0,
    };
    let vocab_len = read_u32(&mut file)? as usize;
    let mut vocab_bytes = vec![0u8; vocab_len];
    file.read_exact(&mut vocab_bytes)?;
    let vocab_text = String::from_utf8(vocab_bytes).map_err(|_| invalid("vocab is not utf-8"))?;
    let vocab = Vocab::from_chars(vocab_text.chars().collect());
    let mut config = config;
    config.vocab = vocab.chars.len();
    let mut model = Gpt::new(config, rng);
    let count = read_u32(&mut file)? as usize;
    if count != model.params.len() {
        return Err(invalid("checkpoint parameter count does not match the model"));
    }
    for param in &mut model.params {
        read_into(&mut file, &mut param.data.data)?;
        read_into(&mut file, &mut param.moment.data)?;
        read_into(&mut file, &mut param.velocity.data)?;
    }
    Ok((step, vocab, model))
}

fn write_matrix(file: &mut File, rows: usize, cols: usize, data: &[f32]) -> io::Result<()> {
    write_u32(file, rows as u32)?;
    write_u32(file, cols as u32)?;
    for value in data {
        file.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

fn read_into(file: &mut File, dest: &mut [f32]) -> io::Result<()> {
    let rows = read_u32(file)? as usize;
    let cols = read_u32(file)? as usize;
    if rows * cols != dest.len() {
        return Err(invalid("checkpoint matrix shape does not match"));
    }
    for slot in dest.iter_mut() {
        let mut bytes = [0u8; 4];
        file.read_exact(&mut bytes)?;
        *slot = f32::from_le_bytes(bytes);
    }
    Ok(())
}

fn write_u32(file: &mut File, value: u32) -> io::Result<()> {
    file.write_all(&value.to_le_bytes())
}

fn read_u32(file: &mut File) -> io::Result<u32> {
    let mut bytes = [0u8; 4];
    file.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn checkpoint_round_trip_keeps_weights_and_step() {
        let dir = std::env::temp_dir().join("rust-test-checkpoint");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("step.bin");
        let vocab = Vocab::from_text("ab\n");
        let config = Config {
            block_size: 4,
            n_embd: 4,
            n_head: 2,
            n_layer: 1,
            vocab: vocab.chars.len(),
        };
        let mut rng = StdRng::seed_from_u64(3);
        let mut model = Gpt::new(config, &mut rng);
        model.params[0].data.data[0] = 0.25;
        model.params[0].moment.data[1] = -0.5;
        model.params[0].velocity.data[2] = 0.125;
        save(&path, 40, &vocab, &model).unwrap();

        let mut rng = StdRng::seed_from_u64(9);
        let (step, loaded_vocab, loaded) = load(&path, &mut rng).unwrap();
        assert_eq!(step, 40);
        assert_eq!(loaded_vocab.chars, vocab.chars);
        assert_eq!(loaded.params[0].data.data[0], 0.25);
        assert_eq!(loaded.params[0].moment.data[1], -0.5);
        assert_eq!(loaded.params[0].velocity.data[2], 0.125);
        let _ = fs::remove_dir_all(&dir);
    }
}
