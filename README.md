# Seq2Seq Language Models for Wikipedia Title Generation

 The project implements and compares recurrent sequence-to-sequence models for generating a concise Wikipedia title from an article body.

## Overview

Given an article body as the source sequence, the model generates the corresponding title as the target sequence. This is a Seq2Seq problem because the source and target are variable-length token sequences, and the output must be generated autoregressively rather than selected from a fixed class set.

The implementation uses an encoder-decoder pipeline: an encoder converts the article into a context representation, and a GRU-based decoder generates the title token by token. The experiments compare a BiGRU baseline with pretrained embeddings, hierarchical encoding, a deeper decoder, and alternative decoding procedures.

## Key Features

- Non-ASCII normalization, tokenization, lowercasing, stopword removal, and WordNet lemmatization
- Document-frequency vocabulary construction with special padding, beginning-of-sequence, end-of-sequence, and unknown tokens
- Bidirectional GRU encoder and GRU decoder
- Teacher forcing during training
- Optional 300-dimensional GloVe initialization for encoder embeddings
- Hierarchical word-level BiGRU and sentence-level GRU encoder
- Optional two-layer GRU decoder
- Greedy decoding and length-penalized beam search
- ROUGE-1, ROUGE-2, ROUGE-L F1, and exact-match accuracy evaluation
- Epoch-wise loss/accuracy logging and per-variant training-time comparison
- Optional decoder embedding/output weight tying in the comparison models

## Dataset

The notebooks read `train.csv` and `test.csv`. The source column is `text` and the target column is `title`.

- 5,000 rows are sampled from `train.csv` with seed 42.
- The sampled data is split into 4,500 training examples and 500 validation examples.
- The provided `test.csv` contains 100 examples in the recorded run.
- Source articles are inputs; article titles are generation targets.

The CSV files and external GloVe file are not included in this repository. The notebook paths point to the original execution environment, so those paths must be adapted before running elsewhere.

## Preprocessing

For both article text and titles, the implemented pipeline is:

1. Normalize Unicode text to ASCII and discard non-ASCII characters.
2. Lowercase the text.
3. Extract tokens matching the notebook's alphanumeric/apostrophe regular expression, which removes punctuation and other unmatched characters.
4. Remove English stopwords and tokens of length one or less.
5. Lemmatize tokens with NLTK's `WordNetLemmatizer`.
6. Build the vocabulary from training documents only, retaining tokens appearing in at least 1% of training documents. With 4,500 training examples, the recorded document-frequency threshold is 45.

Sequences are truncated to 400 source tokens and 24 target tokens. Target sequences receive beginning- and end-of-sequence markers; padding is added per batch.

## Model Architecture

### 1. Basic Seq2Seq

The baseline uses a 300-dimensional embedding, a 300-unit bidirectional GRU encoder, and a 300-unit unidirectional GRU decoder. The final forward and backward encoder states are concatenated and projected to initialize the decoder.

```text
Article
  |
Tokenization
  |
Embedding
  |
BiGRU Encoder
  |
Context Representation
  |
GRU Decoder
  |
Generated Title
```

During teacher-forced training, the decoder receives the target sequence one step at a time. During inference, it can feed back its own prediction.

### 2. GloVe-enhanced Model

The GloVe variant loads a subset of 300-dimensional GloVe vectors for tokens in the vocabulary and copies them into the encoder embedding matrix. The embeddings remain trainable in the comparison configuration. This provides pretrained lexical representations while the model adapts them to title generation.

### 3. Hierarchical Encoder

The hierarchical encoder first applies a word-level BiGRU. It groups the resulting word representations into sentence representations and processes those representations with a sentence-level GRU. Sentence boundaries are supplied by the sentence-tokenization preprocessing used for the B2 dataset.

### 4. Two-Layer Decoder

The two-layer decoder applies one GRU to the embedded input and passes its output to a second GRU before projecting to vocabulary logits. Both decoder states are initialized from the encoder context.

### 5. Beam Search

Greedy decoding selects the highest-probability next token at each step. The implemented B2 decoder also supports beam search with length-penalty ranking. The end-to-end comparison passes **beam width 4** in code. Some notebook/report display text labels the resulting table as `k=5`; this README follows the executable comparison configuration (`beam_width=4`).

### 6. Combined Model

`all_improvements` combines the hierarchical encoder, two-layer decoder, trainable GloVe initialization, and decoder weight tying. Beam decoding is applied at evaluation time.

## Experimental Setup

The table below describes the recorded 15-epoch B2 comparison, which produced the project result tables.

| Setting | Value |
|---|---|
| Training samples | 4,500 |
| Validation samples | 500 |
| Test samples | 100 |
| Embedding dimension | 300 |
| Hidden dimension | 300 |
| Batch size | 16 |
| Learning rate | `1e-3` |
| Optimizer | Adam |
| Epochs | 15 per comparison variant |
| Teacher forcing | Enabled during training (`teacher_forcing=True`); no ratio is implemented in the comparison loop |
| Gradient clipping | Maximum norm `1.0` |
| Beam width | `4` in the B2 comparison code |
| Loss | Cross-entropy with padding ignored |
| Device | Selected dynamically with PyTorch; the stored comparison run reports CUDA |

The earlier standalone B1 training cell uses 3 epochs and is separate from the 15-epoch end-to-end comparison.

## Model Variants

| Variant | Encoder | Decoder | Embeddings | Decoding |
|---|---|---|---|---|
| `basic_rnn` | BiGRU | 1-layer GRU | Random initialization | Greedy / beam evaluation |
| `glove_only` | BiGRU | 1-layer GRU | 300d GloVe | Greedy / beam evaluation |
| `hier_encoder_only` | Word-level BiGRU + sentence-level GRU | 1-layer GRU | Random initialization | Greedy / beam evaluation |
| `decoder2_only` | BiGRU | 2-layer GRU | Random initialization | Greedy / beam evaluation |
| `beam_only` | BiGRU | 1-layer GRU | Random initialization | Greedy / beam evaluation |
| `all_improvements` | Hierarchical encoder | 2-layer GRU | 300d GloVe + decoder weight tying | Greedy / beam evaluation |

The `beam_only` name identifies the comparison row whose architecture is otherwise basic; beam search is selected during its final evaluation, as it is for the other rows.

## Results

The following values are the stored final comparison outputs. Accuracy is exact sequence match on the 100-example test set. Training time is the recorded total for training each variant.

### Greedy decoding

| Variant | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Accuracy | Training time (s) |
|---|---:|---:|---:|---:|---:|
| `basic_rnn` | 0.5585 | 0.2340 | 0.5585 | 0.28 | 172.28 |
| `glove_only` | **0.5846** | **0.2880** | **0.5788** | **0.31** | 176.20 |
| `hier_encoder_only` | 0.4576 | 0.1583 | 0.4576 | 0.24 | 692.63 |
| `decoder2_only` | 0.5411 | 0.2257 | 0.5411 | 0.28 | 187.77 |
| `beam_only` | 0.5262 | 0.2013 | 0.5193 | 0.26 | 178.32 |
| `all_improvements` | 0.4353 | 0.1063 | 0.4333 | 0.18 | 707.59 |

### Beam decoding (`beam_width=4` in code)

| Variant | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | Accuracy | Training time (s) |
|---|---:|---:|---:|---:|---:|
| `basic_rnn` | 0.5585 | 0.2340 | 0.5585 | 0.28 | 172.28 |
| `glove_only` | **0.5846** | **0.2880** | **0.5788** | **0.31** | 176.20 |
| `hier_encoder_only` | 0.4597 | 0.1583 | 0.4597 | 0.24 | 692.63 |
| `decoder2_only` | 0.5443 | 0.2342 | 0.5443 | 0.28 | 187.77 |
| `beam_only` | 0.5312 | 0.2013 | 0.5243 | 0.26 | 178.32 |
| `all_improvements` | 0.4302 | 0.1063 | 0.4282 | 0.18 | 707.59 |

`glove_only` was the best-performing variant in the recorded experiments across the reported ROUGE scores and exact-match accuracy. It improved over the baseline with only a small recorded increase in training time. Beam search made small changes for most variants and did not improve exact-match accuracy in this comparison.

## Analysis

- **GloVe:** The GloVe variant performs best, consistent with pretrained lexical representations helping when the supervised training sample is limited. The comparison does not establish that GloVe is universally better, but it is the strongest observed configuration here.
- **Decoder depth:** The two-layer decoder is close to the baseline and slightly improves the beam-evaluated ROUGE scores, while increasing training time from 172.28 s to 187.77 s.
- **Hierarchical encoding:** The standalone hierarchical encoder scores below the baseline and takes 692.63 s. Its additional sentence-level processing did not translate into better scores in this run.
- **Beam search:** With the code's width of 4, beam search gives modest ROUGE changes. It improves the hierarchical and two-layer rows slightly, but reduces ROUGE for the combined model and leaves exact-match accuracy unchanged across the rows.
- **Combined model:** Combining all changes gives the lowest scores and the highest training time. The result shows that combining individually motivated components did not help under this training setup; it should not be interpreted as a general claim about the architecture family.

## Computational Cost

The basic model is the fastest recorded comparison at 172.28 s. GloVe adds approximately 3.92 s, and the two-layer decoder adds approximately 15.49 s. The hierarchical encoder is substantially more expensive at 692.63 s, about four times the baseline. The combined model is the slowest at 707.59 s, reflecting the cost of hierarchical encoding together with the deeper decoder and GloVe setup.

## Project Structure

```text
.
├── taskA.ipynb       # Sampling, preprocessing, and statistics
├── taskB.ipynb       # Seq2Seq models, training, decoding, and evaluation
├── report.pdf        # Project report
└── README.md         # Project documentation
```

## Reproducibility Notes

Run the notebooks in an environment with PyTorch, pandas, NumPy, NLTK, and the required NLTK corpora. The B2 notebook also expects a local 300-dimensional GloVe file and the two CSV files. Update the paths near the runtime setup cells before execution. The notebooks seed Python, NumPy, and PyTorch with seed 42, but recorded training times and GPU availability remain environment-dependent.
