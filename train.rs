//! Trains the transformer on synthetic chats, saves checkpoints, then talks in the terminal.

use std::fs;
use std::io::{self, Write};
use std::path::Path;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::checkpoint::{load, save};
use crate::data::{self, Vocab, BOT, USER};
use crate::model::{Config, Gpt, Param};

const LATEST: &str = "checkpoints/latest.bin";
const DEFAULT_STEPS: usize = 200;
const SAVE_EVERY: usize = 200;

pub fn run() {
    let command = std::env::args().nth(1).unwrap_or_default();
    match command.as_str() {
        "chat" => chat_only(),
        "train-only" => train_more(false),
        "train" => train_more(true),
        "" => {
            if Path::new(LATEST).exists() {
                chat_only();
            } else {
                train_more(true);
            }
        }
        other => {
            println!("Unknown command '{other}'.");
            println!("cargo run --release --bin llm");
            println!("cargo run --release --bin llm -- train");
            println!("cargo run --release --bin llm -- chat");
        }
    }
}

fn chat_only() {
    let mut rng = StdRng::seed_from_u64(11);
    let (step, vocab, model) = load(Path::new(LATEST), &mut rng)
        .unwrap_or_else(|error| panic!("could not load {LATEST}: {error}"));
    println!("Loaded step {step} from {LATEST}.");
    chat(&model, &vocab, &mut rng);
}

fn train_more(then_chat: bool) {
    let extra_steps = std::env::args()
        .nth(2)
        .and_then(|value| value.parse().ok())
        .unwrap_or(DEFAULT_STEPS);
    let text = data::corpus();
    fs::create_dir_all("data").expect("create data directory");
    fs::write("data/conversations.txt", &text).expect("write synthetic conversations");
    let fresh_vocab = Vocab::from_text(&text);
    let mut rng = StdRng::seed_from_u64(7);

    let (done_steps, vocab, mut model) = if Path::new(LATEST).exists() {
        let (step, vocab, model) =
            load(Path::new(LATEST), &mut rng).expect("resume from latest checkpoint");
        println!("Resuming from step {step}.");
        let model = with_context(model, 128, &mut rng);
        (step, vocab, model)
    } else {
        let config = Config {
            block_size: 128,
            n_embd: 48,
            n_head: 4,
            n_layer: 2,
            vocab: fresh_vocab.chars.len(),
        };
        let model = Gpt::new(config, &mut rng);
        println!(
            "New conversational transformer\n\
             parameters: {}\n\
             vocab: {} characters\n\
             training text: {} characters",
            model.parameter_count(),
            fresh_vocab.chars.len(),
            text.len()
        );
        (0, fresh_vocab, model)
    };
    let tokens = vocab.encode(&text);
    let learning_rate = if done_steps == 0 { 2.0e-3 } else { 4.0e-4 };

    train(
        &mut model,
        &tokens,
        done_steps,
        extra_steps,
        4,
        learning_rate,
        &mut rng,
        &mut |step, loss, model| {
            if step % 10 == 0 || step == done_steps + extra_steps {
                println!("step {step:>4}  loss {loss:.4}");
            }
            if step % SAVE_EVERY == 0 || step == done_steps + extra_steps {
                let path = format!("checkpoints/step_{step:04}.bin");
                save(Path::new(&path), step, &vocab, model).expect("save step checkpoint");
                save(Path::new(LATEST), step, &vocab, model).expect("save latest checkpoint");
                println!("saved {path}");
            }
        },
    );

    if then_chat {
        chat(&model, &vocab, &mut rng);
    }
}

/// Keeps trained weights when the context window grows. New position rows stay random.
fn with_context(model: Gpt, block_size: usize, rng: &mut StdRng) -> Gpt {
    if model.config.block_size == block_size {
        return model;
    }
    println!(
        "Widening context from {} to {block_size} characters and keeping the trained weights.",
        model.config.block_size
    );
    let config = Config {
        block_size,
        ..model.config.clone()
    };
    let mut widened = Gpt::new(config, rng);
    for (dst, src) in widened.params.iter_mut().zip(&model.params) {
        copy_overlap(dst, src);
    }
    widened
}

fn copy_overlap(dst: &mut Param, src: &Param) {
    let rows = src.data.rows.min(dst.data.rows);
    let cols = src.data.cols.min(dst.data.cols);
    for row in 0..rows {
        for col in 0..cols {
            let from = row * src.data.cols + col;
            let to = row * dst.data.cols + col;
            dst.data.data[to] = src.data.data[from];
            dst.moment.data[to] = src.moment.data[from];
            dst.velocity.data[to] = src.velocity.data[from];
        }
    }
}

fn chat(model: &Gpt, vocab: &Vocab, rng: &mut StdRng) {
    println!("Chat started. Type a message, or quit to stop.");
    let stdin = io::stdin();
    loop {
        print!("You: ");
        io::stdout().flush().expect("flush prompt");
        let mut line = String::new();
        if stdin.read_line(&mut line).expect("read chat line") == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line.eq_ignore_ascii_case("quit") || line.eq_ignore_ascii_case("exit") {
            break;
        }
        // One turn at a time. The model only has 128 characters of memory, and a
        // long transcript pushes the question out of that window.
        let prompt = format!("{USER}{line}\n{BOT}");
        let answer = complete(model, vocab, &prompt, 120, 0.0, rng);
        println!("Bot: {answer}");
    }
}

fn train(
    model: &mut Gpt,
    data: &[usize],
    done_steps: usize,
    steps: usize,
    batch_size: usize,
    learning_rate: f32,
    rng: &mut StdRng,
    on_step: &mut dyn FnMut(usize, f32, &Gpt),
) -> Vec<f32> {
    let block = model.config.block_size;
    assert!(data.len() > block, "corpus is shorter than one training window");
    let mut losses = Vec::with_capacity(steps);
    for offset in 1..=steps {
        let step = done_steps + offset;
        for param in &mut model.params {
            param.grad.zero();
        }
        let mut mean_loss = 0.0;
        for _ in 0..batch_size {
            let start = rng.gen_range(0..data.len() - block);
            let tokens = &data[start..start + block];
            let targets = &data[start + 1..start + block + 1];
            let mut traced = model.loss(tokens, targets);
            mean_loss += traced.tape.get(traced.loss, 0, 0);
            traced.tape.backward(traced.loss);
            for (index, id) in traced.leaves {
                model.params[index].grad.add_from(&traced.tape.grad(id));
            }
        }
        mean_loss /= batch_size as f32;
        let inv_batch = 1.0 / batch_size as f32;
        for param in &mut model.params {
            param.grad.scale(inv_batch);
        }
        clip_gradients(model, 1.0);
        adam(model, learning_rate, step);
        losses.push(mean_loss);
        on_step(step, mean_loss, model);
    }
    losses
}

fn clip_gradients(model: &mut Gpt, max_norm: f32) {
    let mut norm_sq = 0.0;
    for param in &model.params {
        for value in &param.grad.data {
            norm_sq += value * value;
        }
    }
    let norm = norm_sq.sqrt();
    if norm > max_norm {
        let scale = max_norm / (norm + 1.0e-6);
        for param in &mut model.params {
            param.grad.scale(scale);
        }
    }
}

fn adam(model: &mut Gpt, learning_rate: f32, step: usize) {
    const BETA1: f32 = 0.9;
    const BETA2: f32 = 0.999;
    const EPS: f32 = 1.0e-8;
    let bias1 = 1.0 - BETA1.powi(step as i32);
    let bias2 = 1.0 - BETA2.powi(step as i32);
    for param in &mut model.params {
        for index in 0..param.data.data.len() {
            let grad = param.grad.data[index];
            param.moment.data[index] = BETA1 * param.moment.data[index] + (1.0 - BETA1) * grad;
            param.velocity.data[index] =
                BETA2 * param.velocity.data[index] + (1.0 - BETA2) * grad * grad;
            let moment = param.moment.data[index] / bias1;
            let velocity = param.velocity.data[index] / bias2;
            param.data.data[index] -= learning_rate * moment / (velocity.sqrt() + EPS);
        }
    }
}

fn complete(
    model: &Gpt,
    vocab: &Vocab,
    prompt: &str,
    max_new: usize,
    temperature: f32,
    rng: &mut StdRng,
) -> String {
    let mut ids = vocab.encode(prompt);
    if ids.is_empty() {
        ids.push(0);
    }
    let start_len = ids.len();
    for _ in 0..max_new {
        let start = ids.len().saturating_sub(model.config.block_size);
        let next = sample(&model.last_logits(&ids[start..]), temperature, rng);
        let ch = vocab.chars[next];
        if ch == '\n' {
            break;
        }
        ids.push(next);
        if vocab.decode(&ids[start_len..]).ends_with("User:") {
            ids.truncate(ids.len() - "User:".chars().count());
            break;
        }
    }
    vocab.decode(&ids[start_len..]).trim().to_string()
}

fn sample(logits: &[f32], temperature: f32, rng: &mut impl Rng) -> usize {
    if temperature <= 0.05 {
        return logits
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .map(|(index, _)| index)
            .unwrap_or(0);
    }
    let temperature = temperature.max(1.0e-3);
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut weights = Vec::with_capacity(logits.len());
    let mut sum = 0.0;
    for logit in logits {
        let weight = ((logit - max) / temperature).exp();
        weights.push(weight);
        sum += weight;
    }
    let mut pick = rng.gen::<f32>() * sum;
    for (index, weight) in weights.iter().enumerate() {
        pick -= weight;
        if pick <= 0.0 {
            return index;
        }
    }
    weights.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_reduces_loss_on_a_repeated_pattern() {
        let text = "abcabcabcabcabcabcabcabcabcabcabcabcabcabc";
        let vocab = Vocab::from_text(text);
        let data = vocab.encode(text);
        let config = Config {
            block_size: 6,
            n_embd: 8,
            n_head: 2,
            n_layer: 1,
            vocab: vocab.chars.len(),
        };
        let mut rng = StdRng::seed_from_u64(1);
        let mut model = Gpt::new(config, &mut rng);
        let losses = train(&mut model, &data, 0, 30, 4, 1.0e-2, &mut rng, &mut |_, _, _| {});
        assert!(losses.iter().all(|loss| loss.is_finite()));
        assert!(
            *losses.last().unwrap() < *losses.first().unwrap() * 0.7,
            "loss did not fall: first {} last {}",
            losses[0],
            losses.last().unwrap()
        );
    }
}
