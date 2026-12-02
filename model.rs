//! A decoder-only transformer, the architecture used by GPT-style language models.
//!
//! Each block is pre-norm residual attention followed by a pre-norm residual MLP.
//! The batch dimension stays outside the model: one forward consumes one token window.

use rand::Rng;

use crate::matrix::Matrix;
use crate::tape::{Id, Tape};

#[derive(Clone, Debug)]
pub struct Config {
    pub block_size: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    pub vocab: usize,
}

pub struct Param {
    pub data: Matrix,
    pub grad: Matrix,
    pub moment: Matrix,
    pub velocity: Matrix,
}

impl Param {
    fn new(data: Matrix) -> Self {
        let grad = Matrix::zeros(data.rows, data.cols);
        let moment = Matrix::zeros(data.rows, data.cols);
        let velocity = Matrix::zeros(data.rows, data.cols);
        Self {
            data,
            grad,
            moment,
            velocity,
        }
    }

    pub fn numel(&self) -> usize {
        self.data.data.len()
    }
}

struct Block {
    ln1_gamma: usize,
    ln1_beta: usize,
    query: usize,
    key: usize,
    value: usize,
    projection: usize,
    ln2_gamma: usize,
    ln2_beta: usize,
    mlp_up: usize,
    mlp_up_bias: usize,
    mlp_down: usize,
    mlp_down_bias: usize,
}

pub struct Gpt {
    pub params: Vec<Param>,
    pub config: Config,
    token_embedding: usize,
    position_embedding: usize,
    blocks: Vec<Block>,
    final_gamma: usize,
    final_beta: usize,
    lm_head: usize,
}

pub struct Traced {
    pub tape: Tape,
    pub loss: Id,
    pub leaves: Vec<(usize, Id)>,
}

impl Gpt {
    pub fn new(config: Config, rng: &mut impl Rng) -> Self {
        assert_eq!(
            config.n_embd % config.n_head,
            0,
            "embedding width must divide evenly into heads"
        );
        let mut params = Vec::new();
        let mut add = |matrix: Matrix| {
            let index = params.len();
            params.push(Param::new(matrix));
            index
        };

        let token_embedding = add(randn(config.vocab, config.n_embd, 0.02, rng));
        let position_embedding = add(randn(config.block_size, config.n_embd, 0.02, rng));
        let mut blocks = Vec::new();
        let hidden = 4 * config.n_embd;
        for _ in 0..config.n_layer {
            blocks.push(Block {
                ln1_gamma: add(Matrix::filled(1, config.n_embd, 1.0)),
                ln1_beta: add(Matrix::zeros(1, config.n_embd)),
                query: add(randn(config.n_embd, config.n_embd, 0.02, rng)),
                key: add(randn(config.n_embd, config.n_embd, 0.02, rng)),
                value: add(randn(config.n_embd, config.n_embd, 0.02, rng)),
                projection: add(randn(config.n_embd, config.n_embd, 0.02, rng)),
                ln2_gamma: add(Matrix::filled(1, config.n_embd, 1.0)),
                ln2_beta: add(Matrix::zeros(1, config.n_embd)),
                mlp_up: add(randn(config.n_embd, hidden, 0.02, rng)),
                mlp_up_bias: add(Matrix::zeros(1, hidden)),
                mlp_down: add(randn(hidden, config.n_embd, 0.02, rng)),
                mlp_down_bias: add(Matrix::zeros(1, config.n_embd)),
            });
        }
        let final_gamma = add(Matrix::filled(1, config.n_embd, 1.0));
        let final_beta = add(Matrix::zeros(1, config.n_embd));
        let lm_head = add(randn(config.n_embd, config.vocab, 0.02, rng));

        Self {
            params,
            config,
            token_embedding,
            position_embedding,
            blocks,
            final_gamma,
            final_beta,
            lm_head,
        }
    }

    pub fn parameter_count(&self) -> usize {
        self.params.iter().map(Param::numel).sum()
    }

    pub fn loss(&self, tokens: &[usize], targets: &[usize]) -> Traced {
        let mut tape = Tape::new();
        let mut leaves = Vec::new();
        let logits = self.trunk(&mut tape, &mut leaves, tokens);
        let loss = tape.cross_entropy(logits, targets);
        Traced { tape, loss, leaves }
    }

    pub fn last_logits(&self, tokens: &[usize]) -> Vec<f32> {
        let mut tape = Tape::new();
        let mut leaves = Vec::new();
        let logits = self.trunk(&mut tape, &mut leaves, tokens);
        let (rows, cols) = tape.shape(logits);
        (0..cols).map(|col| tape.get(logits, rows - 1, col)).collect()
    }

    fn trunk(&self, tape: &mut Tape, leaves: &mut Vec<(usize, Id)>, tokens: &[usize]) -> Id {
        assert!(!tokens.is_empty(), "the model needs at least one token");
        assert!(
            tokens.len() <= self.config.block_size,
            "token window is longer than the position table"
        );
        let positions: Vec<usize> = (0..tokens.len()).collect();
        let token_vectors = self.embed(tape, leaves, self.token_embedding, tokens);
        let position_vectors = self.embed(tape, leaves, self.position_embedding, &positions);
        let mut hidden = tape.add(token_vectors, position_vectors);
        for block in &self.blocks {
            hidden = self.block(tape, leaves, block, hidden);
        }
        let gamma = self.track(tape, leaves, self.final_gamma);
        let beta = self.track(tape, leaves, self.final_beta);
        let normalized = tape.layer_norm(hidden, gamma, beta);
        let head = self.track(tape, leaves, self.lm_head);
        tape.matmul(normalized, head)
    }

    fn block(&self, tape: &mut Tape, leaves: &mut Vec<(usize, Id)>, block: &Block, input: Id) -> Id {
        let ln1_gamma = self.track(tape, leaves, block.ln1_gamma);
        let ln1_beta = self.track(tape, leaves, block.ln1_beta);
        let normed = tape.layer_norm(input, ln1_gamma, ln1_beta);
        let attended = self.attention(tape, leaves, block, normed);
        let residual = tape.add(input, attended);
        let ln2_gamma = self.track(tape, leaves, block.ln2_gamma);
        let ln2_beta = self.track(tape, leaves, block.ln2_beta);
        let normed = tape.layer_norm(residual, ln2_gamma, ln2_beta);
        let up = self.track(tape, leaves, block.mlp_up);
        let up_bias = self.track(tape, leaves, block.mlp_up_bias);
        let projected = tape.matmul(normed, up);
        let biased = tape.add_bias(projected, up_bias);
        let expanded = tape.gelu(biased);
        let down = self.track(tape, leaves, block.mlp_down);
        let down_bias = self.track(tape, leaves, block.mlp_down_bias);
        let projected = tape.matmul(expanded, down);
        let mixed = tape.add_bias(projected, down_bias);
        tape.add(residual, mixed)
    }

    fn attention(
        &self,
        tape: &mut Tape,
        leaves: &mut Vec<(usize, Id)>,
        block: &Block,
        input: Id,
    ) -> Id {
        let query_weight = self.track(tape, leaves, block.query);
        let key_weight = self.track(tape, leaves, block.key);
        let value_weight = self.track(tape, leaves, block.value);
        let query = tape.matmul(input, query_weight);
        let key = tape.matmul(input, key_weight);
        let value = tape.matmul(input, value_weight);
        let head_width = self.config.n_embd / self.config.n_head;
        let scale = 1.0 / (head_width as f32).sqrt();
        let mut heads = Vec::new();
        for head in 0..self.config.n_head {
            let start = head * head_width;
            let q = tape.slice_cols(query, start, head_width);
            let k = tape.slice_cols(key, start, head_width);
            let v = tape.slice_cols(value, start, head_width);
            let key_t = tape.transpose(k);
            let raw_scores = tape.matmul(q, key_t);
            let scores = tape.scale(raw_scores, scale);
            let masked = tape.causal_mask(scores);
            let weights = tape.softmax_rows(masked);
            heads.push(tape.matmul(weights, v));
        }
        let combined = tape.concat_cols(&heads);
        let projection = self.track(tape, leaves, block.projection);
        tape.matmul(combined, projection)
    }

    fn embed(
        &self,
        tape: &mut Tape,
        leaves: &mut Vec<(usize, Id)>,
        weight: usize,
        indices: &[usize],
    ) -> Id {
        let weight = self.track(tape, leaves, weight);
        tape.embedding(weight, indices)
    }

    fn track(&self, tape: &mut Tape, leaves: &mut Vec<(usize, Id)>, index: usize) -> Id {
        let id = tape.leaf(self.params[index].data.clone());
        leaves.push((index, id));
        id
    }
}

fn randn(rows: usize, cols: usize, std: f32, rng: &mut impl Rng) -> Matrix {
    let mut data = Vec::with_capacity(rows * cols);
    for _ in 0..rows * cols {
        data.push(standard_normal(rng) * std);
    }
    Matrix::new(rows, cols, data)
}

fn standard_normal(rng: &mut impl Rng) -> f32 {
    let u: f32 = rng.gen_range(1.0e-6..1.0);
    let v: f32 = rng.gen_range(0.0..1.0);
    (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn attention_block_gradient_matches_finite_differences() {
        let config = Config {
            block_size: 4,
            n_embd: 4,
            n_head: 2,
            n_layer: 1,
            vocab: 5,
        };
        let mut model = Gpt::new(config, &mut StdRng::seed_from_u64(2));
        let tokens = [0, 1, 2];
        let targets = [1, 2, 3];
        let query = model.blocks[0].query;
        let before = model.params[query].data.clone();

        let analytic = {
            let mut traced = model.loss(&tokens, &targets);
            traced.tape.backward(traced.loss);
            let (_, id) = traced
                .leaves
                .iter()
                .find(|(index, _)| *index == query)
                .copied()
                .unwrap();
            traced.tape.grad(id)
        };

        let index = 3;
        let eps = 1.0e-3;
        let mut loss_at = |value: f32| {
            model.params[query].data.data[index] = value;
            let traced = model.loss(&tokens, &targets);
            traced.tape.get(traced.loss, 0, 0)
        };
        let numeric = (loss_at(before.data[index] + eps) - loss_at(before.data[index] - eps))
            / (2.0 * eps);
        model.params[query].data = before;
        assert!(
            (analytic.data[index] - numeric).abs() < 2.0e-2,
            "analytic {} numeric {numeric}",
            analytic.data[index]
        );
    }
}
