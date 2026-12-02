//! Reverse-mode autodiff for the small set of operations a transformer needs.
//!
//! Every forward call pushes a node. Nodes only point at earlier nodes, so walking
//! the tape backwards is a valid topological order.

use crate::matrix::Matrix;

#[derive(Clone, Copy, Debug)]
pub struct Id(pub usize);

#[derive(Clone, Debug)]
enum Op {
    Leaf,
    Add(Id, Id),
    AddBias(Id, Id),
    Scale(Id, f32),
    MatMul(Id, Id),
    Transpose(Id),
    Gelu(Id),
    SoftmaxRows(Id),
    CausalMask(Id),
    LayerNorm { x: Id, gamma: Id, beta: Id, eps: f32 },
    Embedding { weight: Id, indices: Vec<usize> },
    SliceCols { src: Id, start: usize, width: usize },
    ConcatCols(Vec<Id>),
    CrossEntropy { logits: Id, targets: Vec<usize> },
}

struct Node {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
    grad: Vec<f32>,
    op: Op,
}

pub struct Tape {
    nodes: Vec<Node>,
}

impl Tape {
    pub fn new() -> Self {
        Self { nodes: Vec::new() }
    }

    pub fn leaf(&mut self, matrix: Matrix) -> Id {
        self.push(matrix.rows, matrix.cols, matrix.data, Op::Leaf)
    }

    pub fn add(&mut self, left: Id, right: Id) -> Id {
        let (rows, cols) = self.shape(left);
        assert_eq!(self.shape(right), (rows, cols), "add shape mismatch");
        let data = self.zip(left, right, |a, b| a + b);
        self.push(rows, cols, data, Op::Add(left, right))
    }

    pub fn add_bias(&mut self, value: Id, bias: Id) -> Id {
        let (rows, cols) = self.shape(value);
        assert_eq!(self.shape(bias), (1, cols), "bias must be 1 x cols");
        let mut data = self.nodes[value.0].data.clone();
        let bias_row = &self.nodes[bias.0].data;
        for row in 0..rows {
            for col in 0..cols {
                data[row * cols + col] += bias_row[col];
            }
        }
        self.push(rows, cols, data, Op::AddBias(value, bias))
    }

    pub fn scale(&mut self, value: Id, factor: f32) -> Id {
        let (rows, cols) = self.shape(value);
        let data = self.nodes[value.0].data.iter().map(|v| v * factor).collect();
        self.push(rows, cols, data, Op::Scale(value, factor))
    }

    pub fn matmul(&mut self, left: Id, right: Id) -> Id {
        let (m, k) = self.shape(left);
        let (k2, n) = self.shape(right);
        assert_eq!(k, k2, "matmul inner dimension mismatch");
        let a = &self.nodes[left.0].data;
        let b = &self.nodes[right.0].data;
        let mut data = vec![0.0; m * n];
        for i in 0..m {
            for t in 0..k {
                let aik = a[i * k + t];
                let b_row = t * n;
                let c_row = i * n;
                for j in 0..n {
                    data[c_row + j] += aik * b[b_row + j];
                }
            }
        }
        self.push(m, n, data, Op::MatMul(left, right))
    }

    pub fn transpose(&mut self, value: Id) -> Id {
        let (rows, cols) = self.shape(value);
        let src = &self.nodes[value.0].data;
        let mut data = vec![0.0; rows * cols];
        for row in 0..rows {
            for col in 0..cols {
                data[col * rows + row] = src[row * cols + col];
            }
        }
        self.push(cols, rows, data, Op::Transpose(value))
    }

    pub fn gelu(&mut self, value: Id) -> Id {
        let (rows, cols) = self.shape(value);
        let data = self.nodes[value.0].data.iter().copied().map(gelu).collect();
        self.push(rows, cols, data, Op::Gelu(value))
    }

    pub fn softmax_rows(&mut self, value: Id) -> Id {
        let (rows, cols) = self.shape(value);
        let mut data = vec![0.0; rows * cols];
        for row in 0..rows {
            let src = self.row(value, row);
            let probs = softmax(src);
            data[row * cols..(row + 1) * cols].copy_from_slice(&probs);
        }
        self.push(rows, cols, data, Op::SoftmaxRows(value))
    }

    /// Sets strictly-upper-triangle entries to a large negative number so a later
    /// row softmax cannot attend to future positions.
    pub fn causal_mask(&mut self, value: Id) -> Id {
        let (rows, cols) = self.shape(value);
        assert_eq!(rows, cols, "causal mask expects a square score matrix");
        let mut data = self.nodes[value.0].data.clone();
        for row in 0..rows {
            for col in (row + 1)..cols {
                data[row * cols + col] = -1.0e9;
            }
        }
        self.push(rows, cols, data, Op::CausalMask(value))
    }

    pub fn layer_norm(&mut self, x: Id, gamma: Id, beta: Id) -> Id {
        let (rows, cols) = self.shape(x);
        assert_eq!(self.shape(gamma), (1, cols));
        assert_eq!(self.shape(beta), (1, cols));
        let eps = 1.0e-5;
        let mut data = vec![0.0; rows * cols];
        for row in 0..rows {
            let (mean, std) = mean_std(self.row(x, row), eps);
            for col in 0..cols {
                let normalized = (self.get(x, row, col) - mean) / std;
                let g = self.get(gamma, 0, col);
                let b = self.get(beta, 0, col);
                data[row * cols + col] = g * normalized + b;
            }
        }
        self.push(
            rows,
            cols,
            data,
            Op::LayerNorm {
                x,
                gamma,
                beta,
                eps,
            },
        )
    }

    pub fn embedding(&mut self, weight: Id, indices: &[usize]) -> Id {
        let (vocab, cols) = self.shape(weight);
        let rows = indices.len();
        let mut data = vec![0.0; rows * cols];
        for (row, &index) in indices.iter().enumerate() {
            assert!(index < vocab, "token {index} is outside vocab {vocab}");
            let src = self.row(weight, index);
            data[row * cols..(row + 1) * cols].copy_from_slice(src);
        }
        self.push(
            rows,
            cols,
            data,
            Op::Embedding {
                weight,
                indices: indices.to_vec(),
            },
        )
    }

    pub fn slice_cols(&mut self, src: Id, start: usize, width: usize) -> Id {
        let (rows, cols) = self.shape(src);
        assert!(start + width <= cols, "column slice is out of range");
        let mut data = vec![0.0; rows * width];
        for row in 0..rows {
            for col in 0..width {
                data[row * width + col] = self.get(src, row, start + col);
            }
        }
        self.push(rows, width, data, Op::SliceCols { src, start, width })
    }

    pub fn concat_cols(&mut self, parts: &[Id]) -> Id {
        assert!(!parts.is_empty(), "concat needs at least one matrix");
        let rows = self.shape(parts[0]).0;
        let mut cols = 0;
        for part in parts {
            let (part_rows, part_cols) = self.shape(*part);
            assert_eq!(part_rows, rows, "concat row mismatch");
            cols += part_cols;
        }
        let mut data = vec![0.0; rows * cols];
        let mut start = 0;
        for part in parts {
            let part_cols = self.nodes[part.0].cols;
            for row in 0..rows {
                for col in 0..part_cols {
                    data[row * cols + start + col] = self.get(*part, row, col);
                }
            }
            start += part_cols;
        }
        self.push(rows, cols, data, Op::ConcatCols(parts.to_vec()))
    }

    /// Mean negative log-likelihood of `targets` under a row-wise softmax of `logits`.
    pub fn cross_entropy(&mut self, logits: Id, targets: &[usize]) -> Id {
        let (rows, cols) = self.shape(logits);
        assert_eq!(targets.len(), rows, "one target is required per logit row");
        let mut loss = 0.0;
        for (row, &target) in targets.iter().enumerate() {
            assert!(target < cols, "target {target} is outside vocab {cols}");
            let (max, sum_exp) = log_sum_exp_parts(self.row(logits, row));
            let log_z = max + sum_exp.ln();
            loss += log_z - self.get(logits, row, target);
        }
        loss /= rows as f32;
        self.push(
            1,
            1,
            vec![loss],
            Op::CrossEntropy {
                logits,
                targets: targets.to_vec(),
            },
        )
    }

    pub fn backward(&mut self, loss: Id) {
        self.nodes[loss.0].grad[0] = 1.0;
        for index in (0..self.nodes.len()).rev() {
            self.backward_node(index);
        }
    }

    pub fn shape(&self, id: Id) -> (usize, usize) {
        (self.nodes[id.0].rows, self.nodes[id.0].cols)
    }

    pub fn get(&self, id: Id, row: usize, col: usize) -> f32 {
        let node = &self.nodes[id.0];
        node.data[row * node.cols + col]
    }

    pub fn grad(&self, id: Id) -> Matrix {
        let node = &self.nodes[id.0];
        Matrix::new(node.rows, node.cols, node.grad.clone())
    }

    #[cfg(test)]
    pub fn value(&self, id: Id) -> Matrix {
        let node = &self.nodes[id.0];
        Matrix::new(node.rows, node.cols, node.data.clone())
    }

    fn push(&mut self, rows: usize, cols: usize, data: Vec<f32>, op: Op) -> Id {
        let id = Id(self.nodes.len());
        self.nodes.push(Node {
            rows,
            cols,
            data,
            grad: vec![0.0; rows * cols],
            op,
        });
        id
    }

    fn row(&self, id: Id, row: usize) -> &[f32] {
        let node = &self.nodes[id.0];
        let start = row * node.cols;
        &node.data[start..start + node.cols]
    }

    fn zip(&self, left: Id, right: Id, op: impl Fn(f32, f32) -> f32) -> Vec<f32> {
        self.nodes[left.0]
            .data
            .iter()
            .zip(&self.nodes[right.0].data)
            .map(|(a, b)| op(*a, *b))
            .collect()
    }

    fn backward_node(&mut self, index: usize) {
        let op = self.nodes[index].op.clone();
        let grad = self.nodes[index].grad.clone();
        let rows = self.nodes[index].rows;
        let cols = self.nodes[index].cols;
        match op {
            Op::Leaf => {}
            Op::Add(left, right) => {
                add_grad(&mut self.nodes[left.0].grad, &grad);
                add_grad(&mut self.nodes[right.0].grad, &grad);
            }
            Op::AddBias(value, bias) => {
                add_grad(&mut self.nodes[value.0].grad, &grad);
                for row in 0..rows {
                    for col in 0..cols {
                        self.nodes[bias.0].grad[col] += grad[row * cols + col];
                    }
                }
            }
            Op::Scale(value, factor) => {
                let dst = &mut self.nodes[value.0].grad;
                for (slot, upstream) in dst.iter_mut().zip(&grad) {
                    *slot += factor * upstream;
                }
            }
            Op::MatMul(left, right) => {
                let (m, k) = (self.nodes[left.0].rows, self.nodes[left.0].cols);
                let n = self.nodes[right.0].cols;
                let a = self.nodes[left.0].data.clone();
                let b = self.nodes[right.0].data.clone();
                let grad_a = &mut self.nodes[left.0].grad;
                for i in 0..m {
                    for t in 0..k {
                        let mut acc = 0.0;
                        for j in 0..n {
                            acc += grad[i * n + j] * b[t * n + j];
                        }
                        grad_a[i * k + t] += acc;
                    }
                }
                let grad_b = &mut self.nodes[right.0].grad;
                for t in 0..k {
                    for j in 0..n {
                        let mut acc = 0.0;
                        for i in 0..m {
                            acc += a[i * k + t] * grad[i * n + j];
                        }
                        grad_b[t * n + j] += acc;
                    }
                }
            }
            Op::Transpose(value) => {
                let (src_rows, src_cols) = (cols, rows);
                let dst = &mut self.nodes[value.0].grad;
                for row in 0..src_rows {
                    for col in 0..src_cols {
                        dst[row * src_cols + col] += grad[col * src_rows + row];
                    }
                }
            }
            Op::Gelu(value) => {
                let src = self.nodes[value.0].data.clone();
                let dst = &mut self.nodes[value.0].grad;
                for ((slot, x), upstream) in dst.iter_mut().zip(src).zip(&grad) {
                    *slot += gelu_derivative(x) * upstream;
                }
            }
            Op::SoftmaxRows(value) => {
                let probs = self.nodes[index].data.clone();
                let dst = &mut self.nodes[value.0].grad;
                for row in 0..rows {
                    let mut dot = 0.0;
                    for col in 0..cols {
                        dot += grad[row * cols + col] * probs[row * cols + col];
                    }
                    for col in 0..cols {
                        let y = probs[row * cols + col];
                        dst[row * cols + col] += y * (grad[row * cols + col] - dot);
                    }
                }
            }
            Op::CausalMask(value) => {
                let dst = &mut self.nodes[value.0].grad;
                for row in 0..rows {
                    for col in 0..=row {
                        dst[row * cols + col] += grad[row * cols + col];
                    }
                }
            }
            Op::LayerNorm { x, gamma, beta, eps } => {
                let x_data = self.nodes[x.0].data.clone();
                let gamma_data = self.nodes[gamma.0].data.clone();
                for row in 0..rows {
                    let offset = row * cols;
                    let (mean, std) = mean_std(&x_data[offset..offset + cols], eps);
                    let mut dxhat = vec![0.0; cols];
                    let mut xhat = vec![0.0; cols];
                    for col in 0..cols {
                        xhat[col] = (x_data[offset + col] - mean) / std;
                        dxhat[col] = grad[offset + col] * gamma_data[col];
                        self.nodes[gamma.0].grad[col] += grad[offset + col] * xhat[col];
                        self.nodes[beta.0].grad[col] += grad[offset + col];
                    }
                    let n = cols as f32;
                    let mean_dxhat = dxhat.iter().sum::<f32>() / n;
                    let mean_dxhat_xhat = dxhat.iter().zip(&xhat).map(|(d, h)| d * h).sum::<f32>() / n;
                    let dst = &mut self.nodes[x.0].grad;
                    for col in 0..cols {
                        dst[offset + col] +=
                            (dxhat[col] - mean_dxhat - xhat[col] * mean_dxhat_xhat) / std;
                    }
                }
            }
            Op::Embedding { weight, indices } => {
                let dst = &mut self.nodes[weight.0].grad;
                for (row, index) in indices.iter().enumerate() {
                    for col in 0..cols {
                        dst[index * cols + col] += grad[row * cols + col];
                    }
                }
            }
            Op::SliceCols { src, start, width } => {
                let src_cols = self.nodes[src.0].cols;
                let dst = &mut self.nodes[src.0].grad;
                for row in 0..rows {
                    for col in 0..width {
                        dst[row * src_cols + start + col] += grad[row * width + col];
                    }
                }
            }
            Op::ConcatCols(parts) => {
                let mut start = 0;
                for part in parts {
                    let part_cols = self.nodes[part.0].cols;
                    let dst = &mut self.nodes[part.0].grad;
                    for row in 0..rows {
                        for col in 0..part_cols {
                            dst[row * part_cols + col] += grad[row * cols + start + col];
                        }
                    }
                    start += part_cols;
                }
            }
            Op::CrossEntropy { logits, targets } => {
                let (n_rows, vocab) = self.shape(logits);
                let saved = self.nodes[logits.0].data.clone();
                let inv = 1.0 / n_rows as f32;
                let dst = &mut self.nodes[logits.0].grad;
                for (row, &target) in targets.iter().enumerate() {
                    let probs = softmax(&saved[row * vocab..(row + 1) * vocab]);
                    for col in 0..vocab {
                        let mut signal = probs[col];
                        if col == target {
                            signal -= 1.0;
                        }
                        dst[row * vocab + col] += signal * inv;
                    }
                }
            }
        }
    }
}

fn add_grad(dst: &mut [f32], src: &[f32]) {
    for (slot, value) in dst.iter_mut().zip(src) {
        *slot += *value;
    }
}

fn softmax(row: &[f32]) -> Vec<f32> {
    let (max, sum_exp) = log_sum_exp_parts(row);
    row.iter().map(|v| (v - max).exp() / sum_exp).collect()
}

fn log_sum_exp_parts(row: &[f32]) -> (f32, f32) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp = row.iter().map(|v| (v - max).exp()).sum::<f32>();
    (max, sum_exp)
}

fn mean_std(row: &[f32], eps: f32) -> (f32, f32) {
    let n = row.len() as f32;
    let mean = row.iter().sum::<f32>() / n;
    let var = row.iter().map(|v| {
        let d = v - mean;
        d * d
    }).sum::<f32>() / n;
    (mean, (var + eps).sqrt())
}

fn gelu(x: f32) -> f32 {
    const K: f32 = 0.7978845608; // sqrt(2 / pi)
    let inner = K * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

fn gelu_derivative(x: f32) -> f32 {
    const K: f32 = 0.7978845608;
    let x2 = x * x;
    let inner = K * (x + 0.044715 * x2 * x);
    let tanh = inner.tanh();
    let d_inner = K * (1.0 + 3.0 * 0.044715 * x2);
    0.5 * (1.0 + tanh) + 0.5 * x * (1.0 - tanh * tanh) * d_inner
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finite_difference(loss_at: impl Fn(f32) -> f32, x: f32) -> f32 {
        let eps = 1.0e-3;
        (loss_at(x + eps) - loss_at(x - eps)) / (2.0 * eps)
    }

    #[test]
    fn matmul_matches_a_known_product() {
        let mut tape = Tape::new();
        let left = tape.leaf(Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]));
        let right = tape.leaf(Matrix::new(2, 2, vec![5.0, 6.0, 7.0, 8.0]));
        let product = tape.matmul(left, right);
        assert_eq!(tape.value(product).data, vec![19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn matmul_gradient_matches_finite_differences() {
        let left0 = Matrix::new(2, 3, vec![0.2, -0.4, 0.6, 0.1, 0.3, -0.2]);
        let right0 = Matrix::new(3, 2, vec![0.5, -0.1, 0.3, 0.7, -0.6, 0.4]);
        let mut tape = Tape::new();
        let left = tape.leaf(left0.clone());
        let right = tape.leaf(right0.clone());
        let product = tape.matmul(left, right);
        let summed = tape.scale(product, 1.0);
        // Sum every output by giving each element an upstream gradient of 1.
        tape.nodes[summed.0].grad = vec![1.0; 4];
        for index in (0..tape.nodes.len()).rev() {
            tape.backward_node(index);
        }
        let grad_left = tape.grad(left);

        for index in 0..left0.data.len() {
            let numeric = finite_difference(
                |replacement| {
                    let mut perturbed = left0.clone();
                    perturbed.data[index] = replacement;
                    let mut check = Tape::new();
                    let a = check.leaf(perturbed);
                    let b = check.leaf(right0.clone());
                    check.matmul(a, b).0;
                    check.nodes.last().unwrap().data.iter().sum()
                },
                left0.data[index],
            );
            assert!(
                (grad_left.data[index] - numeric).abs() < 1.0e-2,
                "left grad {index}: analytic {} numeric {numeric}",
                grad_left.data[index]
            );
        }
    }

    #[test]
    fn gelu_layer_norm_and_cross_entropy_gradients_match_finite_differences() {
        let input = Matrix::new(2, 3, vec![0.4, -0.2, 0.8, -0.5, 0.1, 0.3]);
        let gamma = Matrix::new(1, 3, vec![1.1, 0.8, 1.3]);
        let beta = Matrix::new(1, 3, vec![0.1, -0.2, 0.05]);

        let analytic = {
            let mut tape = Tape::new();
            let x = tape.leaf(input.clone());
            let g = tape.leaf(gamma.clone());
            let b = tape.leaf(beta.clone());
            let normalized = tape.layer_norm(x, g, b);
            let hidden = tape.gelu(normalized);
            let loss = tape.cross_entropy(hidden, &[1, 0]);
            tape.backward(loss);
            tape.grad(x)
        };

        for index in 0..input.data.len() {
            let numeric = finite_difference(
                |replacement| {
                    let mut perturbed = input.clone();
                    perturbed.data[index] = replacement;
                    let mut tape = Tape::new();
                    let x = tape.leaf(perturbed);
                    let g = tape.leaf(gamma.clone());
                    let b = tape.leaf(beta.clone());
                    let normalized = tape.layer_norm(x, g, b);
                    let hidden = tape.gelu(normalized);
                    let loss = tape.cross_entropy(hidden, &[1, 0]);
                    tape.get(loss, 0, 0)
                },
                input.data[index],
            );
            assert!(
                (analytic.data[index] - numeric).abs() < 2.0e-2,
                "index {index}: analytic {} numeric {numeric}",
                analytic.data[index]
            );
        }
    }

    #[test]
    fn embedding_gradient_lands_on_the_used_rows() {
        let mut tape = Tape::new();
        let weight = tape.leaf(Matrix::new(3, 2, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]));
        let looked_up = tape.embedding(weight, &[2, 0, 2]);
        tape.nodes[looked_up.0].grad = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        tape.backward_node(looked_up.0);
        let grad = tape.grad(weight);
        assert_eq!(
            grad.data,
            vec![
                0.0, 1.0, // row 0 used once
                0.0, 0.0, // row 1 unused
                2.0, 1.0, // row 2 used twice
            ]
        );
    }
}
