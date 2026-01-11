# Nanochat GPT Learning Guide

**A comprehensive guide to understanding the nanochat codebase - a minimal, hackable ChatGPT-like LLM implementation**

> Author: Andrej Karpathy | Your Learning Path Created: January 2026

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Prerequisites](#prerequisites)
3. [Recommended Learning Path](#recommended-learning-path)
4. [Detailed File Reading Guide](#detailed-file-reading-guide)
5. [Understanding the Complete Pipeline](#understanding-the-complete-pipeline)
6. [Key Concepts to Master](#key-concepts-to-master)
7. [Hands-On Learning Exercises](#hands-on-learning-exercises)
8. [Architecture Deep Dive](#architecture-deep-dive)

---

## Project Overview

**nanochat** is a full-stack implementation of an LLM training and serving system. It covers the entire pipeline from raw text to a deployed ChatGPT-like web interface.

**What makes it special:**
- Complete end-to-end implementation (~8,000 lines of code)
- Runs on modest budgets ($100-$1000)
- Educational clarity without sacrificing performance
- Single 8xH100 GPU node training
- No framework bloat - pure PyTorch

**Core Pipeline:**
```
Raw Text → Tokenization → Pretraining → Midtraining → Fine-tuning → RL → Web Serving
```

---

## Prerequisites

Before diving into the code, you should understand:

1. **Python Fundamentals**
   - Object-oriented programming
   - Generators and iterators
   - Context managers
   - Type hints (dataclasses)

2. **Deep Learning Basics**
   - PyTorch tensor operations
   - Automatic differentiation
   - Gradient descent and backpropagation
   - Neural network layers (Linear, LayerNorm, etc.)

3. **Transformer Architecture**
   - Self-attention mechanism
   - Multi-head attention
   - Positional encodings
   - Feed-forward networks
   - Read: "Attention is All You Need" paper (recommended)

4. **LLM Concepts**
   - Autoregressive generation
   - Tokenization (BPE)
   - Causal masking
   - Temperature sampling

5. **Distributed Training (helpful but not required)**
   - Data parallelism
   - Gradient accumulation
   - Multi-GPU synchronization

---

## Recommended Learning Path

Follow this order to build understanding progressively from simple to complex:

### Phase 1: Core Concepts (Start Here!)

**Goal:** Understand the fundamental building blocks

1. **`nanochat/tokenizer.py`** (30 min)
   - How text becomes numbers
   - BPE algorithm
   - Special tokens for chat format
   - **Key takeaway:** The model sees tokens, not characters

2. **`nanochat/gpt.py`** (1-2 hours)
   - The neural network architecture
   - Transformer blocks
   - Attention mechanism with KV cache
   - **Key takeaway:** How the model processes and generates text

3. **`nanochat/engine.py`** (30 min)
   - How generation works token-by-token
   - KV cache optimization
   - Calculator tool integration
   - **Key takeaway:** Efficient inference through caching

### Phase 2: Training Pipeline (Core Learning)

**Goal:** Understand how models are trained

4. **`nanochat/dataloader.py`** (45 min)
   - How training data flows
   - Distributed data loading
   - Tokenization during training
   - **Key takeaway:** Efficient data streaming for large datasets

5. **`nanochat/dataset.py`** (20 min)
   - Where pretraining data comes from
   - Download and caching logic
   - **Key takeaway:** Managing 100B token datasets

6. **`scripts/base_train.py`** (2-3 hours) **[CRITICAL FILE]**
   - The main training loop
   - Loss calculation
   - Gradient accumulation
   - Distributed training setup
   - **Key takeaway:** Complete pretraining from scratch

7. **`nanochat/adamw.py`** (30 min)
   - Distributed optimizer
   - ZeRO-2 style sharding
   - **Key takeaway:** Memory-efficient optimization

8. **`nanochat/muon.py`** (30 min)
   - Alternative optimizer for matrix parameters
   - Newton-Schulz orthogonalization
   - **Key takeaway:** Specialized optimizers for different parameter types

### Phase 3: Fine-tuning & Evaluation

**Goal:** Transform base model into chatbot

9. **`tasks/common.py`** (20 min)
   - Task abstraction
   - TaskMixture for multi-dataset training
   - **Key takeaway:** Flexible evaluation framework

10. **`tasks/smoltalk.py`** (15 min)
    - Conversational dataset format
    - **Key takeaway:** Chat data structure

11. **`scripts/chat_sft.py`** (1 hour)
    - Supervised fine-tuning loop
    - Multi-task training
    - Different learning rates for embeddings vs. matrices
    - **Key takeaway:** Specializing base models for chat

12. **`scripts/chat_eval.py`** (30 min)
    - Evaluation on benchmarks
    - Metrics computation
    - **Key takeaway:** Measuring model quality

### Phase 4: Advanced Topics

**Goal:** Understand specialized components

13. **`nanochat/checkpoint_manager.py`** (20 min)
    - Model saving and loading
    - Distributed checkpoint management

14. **`nanochat/execution.py`** (30 min)
    - Sandboxed code execution
    - Safety mechanisms for running generated code

15. **`scripts/chat_web.py`** (1 hour)
    - FastAPI web server
    - Streaming responses
    - Multi-GPU serving
    - **Key takeaway:** Production deployment

16. **`tasks/gsm8k.py`, `tasks/arc.py`, `tasks/humaneval.py`** (1 hour total)
    - Different evaluation tasks
    - Math, science, and coding benchmarks

### Phase 5: Complete System

**Goal:** See the full pipeline in action

17. **`speedrun.sh`** (30 min)
    - Read as a script to understand the complete workflow
    - See how all pieces connect
    - **Key takeaway:** End-to-end pipeline orchestration

18. **`nanochat/report.py`** (15 min)
    - How training results are documented
    - Report card generation

19. **`dev/` directory** (optional exploration)
    - Synthetic data generation
    - Scaling analysis
    - Research utilities

---

## Detailed File Reading Guide

### When Reading Each File, Ask Yourself:

1. **What is the input?**
2. **What is the output?**
3. **What transformation happens?**
4. **How does it fit in the pipeline?**
5. **What are the key hyperparameters?**

### Deep Dive: Key Files Explained

#### `nanochat/gpt.py` - The Heart of the Model

**Read in this order:**

1. **GPTConfig dataclass** (lines ~20-40)
   - Model dimensions
   - Attention configuration
   - Context length

2. **RMSNorm class** (simple normalization)
   - Understand normalization without learnable parameters

3. **CausalSelfAttention class**
   - Focus on `forward()` method
   - Understand Q, K, V projections
   - Causal masking with `is_causal=True`
   - KV cache mechanism for inference

4. **MLP class** (feed-forward network)
   - ReLU² activation
   - Projection layers

5. **Block class**
   - Attention → LayerNorm → MLP → LayerNorm pattern
   - Residual connections

6. **GPT class**
   - Token embeddings
   - Transformer blocks
   - Output head
   - Loss calculation

**Key insights:**
- No positional embeddings (uses RoPE in attention)
- No bias terms
- Untied weights (embedding ≠ lm_head)

---

#### `scripts/base_train.py` - Where Training Happens

**Read in this order:**

1. **Argument parsing** (CLI parameters)
   - Model size configuration
   - Training hyperparameters
   - Distributed settings

2. **compute_init()** (setup)
   - DDP initialization
   - Device detection

3. **Model instantiation**
   - How GPTConfig is created from arguments
   - Model compilation with `torch.compile`

4. **Optimizer setup**
   - Muon for matrix parameters
   - AdamW for embeddings
   - Parameter grouping logic

5. **Main training loop**
   - Batch loading
   - Forward pass
   - Loss calculation
   - Backward pass
   - Optimizer step
   - Gradient accumulation
   - Evaluation checkpoints

6. **Sampling and evaluation**
   - Periodic model sampling
   - CORE score evaluation
   - Checkpoint saving

**Key insights:**
- Gradient accumulation for large effective batch sizes
- Different optimizers for different parameter types
- Regular evaluation to track progress

---

#### `nanochat/engine.py` - Generation Engine

**Read in this order:**

1. **Engine class initialization**
   - KV cache setup
   - Model reference storage

2. **prefill() method**
   - Process prompt tokens
   - Initialize KV cache

3. **generate_next_token() method**
   - Single token generation
   - Cache update

4. **use_calculator() method**
   - Special token handling
   - Calculator tool integration

**Key insights:**
- KV cache dramatically speeds up generation
- No knowledge of tokenization (works with token IDs)
- Tool use integration for calculator

---

## Understanding the Complete Pipeline

### Stage-by-Stage Breakdown

#### 1. Tokenization (~1 hour training time)

```bash
python -m scripts.tok_train
```

**What happens:**
- Downloads sample text from fineweb dataset
- Trains BPE tokenizer with ~50K vocabulary
- Saves tokenizer checkpoint

**Files involved:**
- `scripts/tok_train.py`
- `nanochat/tokenizer.py`
- `nanochat/dataset.py`

**Output:** Tokenizer that converts text ↔ token IDs

---

#### 2. Base Pretraining (~2-3 hours for speedrun)

```bash
torchrun --nproc_per_node=8 -m scripts.base_train \
  --depth=20 \
  --max_seq_len=2048 \
  --total_batch_size=524288 \
  --num_iterations=10000
```

**What happens:**
- Model learns language patterns from raw text
- Predicts next token given previous tokens
- Trained on 100B tokens from fineweb-edu

**Files involved:**
- `scripts/base_train.py` (main loop)
- `nanochat/gpt.py` (model)
- `nanochat/dataloader.py` (data streaming)
- `nanochat/adamw.py`, `nanochat/muon.py` (optimizers)

**Output:** Base model checkpoint (general language understanding)

**Key metric:** Bits-per-byte on validation set

---

#### 3. Midtraining (~20 minutes)

```bash
torchrun --nproc_per_node=8 -m scripts.mid_train \
  --num_iterations=2000
```

**What happens:**
- Bridge between base model and chat model
- Trains on instruction/response data
- Introduces chat format tokens

**Files involved:**
- `scripts/mid_train.py`
- `tasks/` (various datasets)

**Output:** Mid model checkpoint (instruction-aware)

---

#### 4. Supervised Fine-Tuning (~10 minutes)

```bash
torchrun --nproc_per_node=8 -m scripts.chat_sft \
  --source=mid \
  --num_epochs=2
```

**What happens:**
- Fine-tunes on high-quality chat examples
- Uses TaskMixture of multiple datasets:
  - SmolTalk (conversations)
  - GSM8K (math)
  - ARC (science)
  - HumanEval (coding)
  - CustomJSON (personality)

**Files involved:**
- `scripts/chat_sft.py`
- `tasks/smoltalk.py`, `tasks/gsm8k.py`, etc.
- `tasks/common.py` (TaskMixture)

**Output:** Chat model checkpoint (conversational)

**Key insight:** Different learning rates for embeddings vs. matrices

---

#### 5. Evaluation (~10 minutes)

```bash
python -m scripts.chat_eval
```

**What happens:**
- Runs comprehensive benchmarks
- Generates report card with metrics
- Compares to baseline models

**Files involved:**
- `scripts/chat_eval.py`
- All task files in `tasks/`
- `nanochat/report.py`

**Output:** report.md with evaluation table

**Metrics:**
- ARC-Easy/Challenge (science reasoning)
- GSM8K (math word problems)
- MMLU (broad knowledge)
- HumanEval (code generation)
- ChatCORE (chat quality)

---

#### 6. Web Serving (Production)

```bash
python -m scripts.chat_web --num-gpus 8
```

**What happens:**
- Starts FastAPI server
- Loads model across GPUs
- Serves chat UI at localhost:8000
- Streams responses to users

**Files involved:**
- `scripts/chat_web.py`
- `nanochat/engine.py` (generation)
- `nanochat/tokenizer.py` (encoding/decoding)

**Output:** Live web application

**Features:**
- Multi-GPU parallel serving
- Request streaming
- Abuse prevention
- GPU stats monitoring

---

## Key Concepts to Master

### 1. Autoregressive Generation

**Concept:** Generate one token at a time, each token conditioned on all previous tokens

**Code location:** `nanochat/gpt.py` (forward method with `idx_next`)

**Why it matters:** This is how all LLMs generate text

**Exercise:** Trace through a single generation step with pen and paper

---

### 2. KV Cache Optimization

**Concept:** Store key/value projections from previous tokens to avoid recomputation

**Code location:** `nanochat/gpt.py` (CausalSelfAttention), `nanochat/engine.py`

**Why it matters:** Makes generation 10-100x faster

**Exercise:** Calculate memory savings for 100-token generation

---

### 3. Distributed Data Parallel (DDP)

**Concept:** Train same model on multiple GPUs with different data batches

**Code location:** `nanochat/common.py` (compute_init), `scripts/base_train.py`

**Why it matters:** Essential for training large models quickly

**Exercise:** Understand gradient synchronization across ranks

---

### 4. Byte-Pair Encoding (BPE)

**Concept:** Subword tokenization that balances vocabulary size and sequence length

**Code location:** `nanochat/tokenizer.py`

**Why it matters:** Efficient text representation for models

**Exercise:** Manually trace BPE merging on a sample word

---

### 5. Gradient Accumulation

**Concept:** Accumulate gradients over multiple batches before optimizer step

**Code location:** `scripts/base_train.py` (main loop)

**Why it matters:** Enables large effective batch sizes on limited memory

**Formula:**
```
effective_batch_size = device_batch_size × num_gpus × grad_accum_steps
```

**Exercise:** Calculate GPU memory savings for 10x gradient accumulation

---

### 6. Mixed Precision Training (bfloat16)

**Concept:** Use 16-bit floats for computation, maintain 32-bit master weights

**Code location:** Throughout training scripts with `torch.amp.autocast`

**Why it matters:** 2x speedup with minimal accuracy loss

**Exercise:** Compare memory usage: float32 vs. bfloat16 for 1B parameter model

---

### 7. Rotary Position Embeddings (RoPE)

**Concept:** Encode position information directly in attention via rotation matrices

**Code location:** `nanochat/gpt.py` (CausalSelfAttention with rotary_emb)

**Why it matters:** Better position encoding than learned embeddings

**Resources:** Read RoFormer paper for mathematical details

---

### 8. Group-Query Attention (GQA)

**Concept:** Share key/value heads across multiple query heads

**Code location:** `nanochat/gpt.py` (attention configuration)

**Why it matters:** Reduces KV cache memory for inference

**Exercise:** Calculate KV cache size reduction for 8 query heads, 2 KV heads

---

## Hands-On Learning Exercises

### Exercise 1: Minimal Reproduction (Beginner)

**Goal:** Train a tiny model on CPU to understand the pipeline

**Steps:**
1. Modify `speedrun.sh` to use CPU and tiny model:
   ```bash
   python -m scripts.base_train \
     --depth=4 \
     --max_seq_len=256 \
     --device_batch_size=1 \
     --total_batch_size=256 \
     --num_iterations=100
   ```

2. Watch training progress

3. Generate samples with trained model

**Learning outcome:** See complete pipeline on small scale

---

### Exercise 2: Add Custom Evaluation Task (Intermediate)

**Goal:** Understand task framework

**Steps:**
1. Read `tasks/common.py` and `tasks/spellingbee.py`
2. Create new task in `tasks/mytask.py`:
   ```python
   from .common import Task

   class MyTask(Task):
       def __init__(self):
           # Load your data
           pass

       def num_examples(self):
           return len(self.data)

       def get_example(self, index):
           # Return (problem, solution) tuple
           pass

       def evaluate(self, problem, completion):
           # Return score (0.0 to 1.0)
           pass
   ```

3. Add to evaluation in `scripts/chat_eval.py`

**Learning outcome:** Master evaluation framework

---

### Exercise 3: Implement Sampling Strategy (Advanced)

**Goal:** Modify generation behavior

**Steps:**
1. Read `nanochat/engine.py`
2. Implement top-p (nucleus) sampling
3. Add parameter to control randomness
4. Test in `scripts/chat_cli.py`

**Learning outcome:** Understand generation control

---

### Exercise 4: Add Custom Tool (Advanced)

**Goal:** Extend model capabilities

**Steps:**
1. Study `nanochat/engine.py` (use_calculator method)
2. Add new special tokens for your tool
3. Implement tool logic (e.g., web search, file access)
4. Update tokenizer and engine

**Learning outcome:** Tool-augmented LLMs

---

### Exercise 5: Analyze Scaling Behavior (Research)

**Goal:** Reproduce scaling laws

**Steps:**
1. Read `dev/scaling_analysis.py`
2. Train models of varying sizes (depth 4, 8, 12, 16)
3. Plot loss vs. model parameters
4. Fit power law: `Loss = a × Params^b`

**Learning outcome:** Empirical scaling laws

---

## Architecture Deep Dive

### Model Configuration Philosophy

**Key design choices and rationale:**

1. **No learnable positional embeddings → RoPE**
   - Why: Better length generalization
   - Tradeoff: Slightly more complex implementation

2. **No bias terms in linear layers**
   - Why: Simpler, fewer parameters, similar performance
   - Tradeoff: Slightly less expressive

3. **Untied embedding/output weights**
   - Why: More parameters for better performance
   - Tradeoff: ~2x embedding memory

4. **RMSNorm instead of LayerNorm**
   - Why: Faster, no learnable parameters
   - Tradeoff: Tiny performance difference

5. **ReLU² activation instead of GELU**
   - Why: Simpler, faster on some hardware
   - Tradeoff: Debatable performance difference

6. **Group-Query Attention**
   - Why: Reduce KV cache memory for inference
   - Tradeoff: Slightly less expressive than full MHA

**Model scaling:**
```
Parameters ≈ 12 × depth² × aspect_ratio² × head_dim

Example (depth=20, aspect_ratio=32, head_dim=64):
  Parameters ≈ 12 × 20² × 32² × 64 = ~157M parameters
```

---

### Training Configuration Philosophy

**Key choices:**

1. **Muon for matrices, AdamW for embeddings**
   - Why: Muon is efficient for 2D parameters, AdamW for 1D
   - When: Most modern efficient training

2. **Chinchilla optimal: ~20 tokens per parameter**
   - Why: Balance compute between model size and data
   - Example: 150M model → train on 3B tokens

3. **Large batch sizes (524K tokens)**
   - Why: More stable gradients, better parallelism
   - How: Gradient accumulation

4. **Cosine learning rate schedule**
   - Why: Smooth decay, better convergence
   - Alternative: Constant LR with warmup

5. **bfloat16 mixed precision**
   - Why: 2x speedup, minimal accuracy loss
   - Hardware: Works best on Ampere+ GPUs (H100, A100)

---

### Data Pipeline Design

**Streaming architecture:**

```
HuggingFace Hub → Download on-demand → Parquet files →
Row groups → Tokenization → Batching → GPU
```

**Why streaming?**
- 100B tokens don't fit in memory
- Download only what's needed
- Efficient multi-GPU distribution

**Key insight:** Approximate resumability
- Don't need exact replay of data order
- Track file index and row group offset
- Good enough for pretraining

---

## Project Structure Summary

```
nanochat/
├── Core Model & Inference
│   ├── gpt.py              [Model architecture]
│   ├── engine.py           [Generation engine]
│   └── tokenizer.py        [BPE tokenization]
│
├── Training Infrastructure
│   ├── dataloader.py       [Data streaming]
│   ├── dataset.py          [Dataset management]
│   ├── adamw.py            [Distributed optimizer]
│   ├── muon.py             [Muon optimizer]
│   └── checkpoint_manager.py [Model I/O]
│
├── Evaluation & Utilities
│   ├── loss_eval.py        [BPB metric]
│   ├── core_eval.py        [CORE benchmark]
│   ├── execution.py        [Sandboxed code execution]
│   ├── report.py           [Report generation]
│   └── common.py           [Shared utilities]
│
scripts/
├── Training Stages
│   ├── base_train.py       [Pretraining]
│   ├── mid_train.py        [Midtraining]
│   ├── chat_sft.py         [Fine-tuning]
│   └── chat_rl.py          [RL stage]
│
├── Evaluation
│   ├── base_eval.py        [Base model eval]
│   ├── chat_eval.py        [Chat model eval]
│   └── base_loss.py        [Loss calculation]
│
├── Serving
│   ├── chat_cli.py         [CLI interface]
│   └── chat_web.py         [Web UI server]
│
└── Tokenizer
    ├── tok_train.py        [Train tokenizer]
    └── tok_eval.py         [Evaluate tokenizer]

tasks/
├── common.py               [Task framework]
├── smoltalk.py            [Conversational data]
├── arc.py                 [Science QA]
├── gsm8k.py               [Math problems]
├── mmlu.py                [Broad knowledge]
├── humaneval.py           [Code generation]
├── spellingbee.py         [Spelling tasks]
└── customjson.py          [Custom tasks]

dev/
├── gen_synthetic_data.py  [Synthetic data generation]
├── scaling_analysis.py    [Scaling law research]
└── estimate_gpt3_core.py  [Performance estimation]
```

---

## Quick Start Checklist

- [ ] Read Prerequisites section
- [ ] Install dependencies: `pip install -e .`
- [ ] Read `nanochat/tokenizer.py` (understand tokenization)
- [ ] Read `nanochat/gpt.py` (understand model architecture)
- [ ] Read `scripts/base_train.py` (understand training loop)
- [ ] Run minimal CPU training (Exercise 1)
- [ ] Read `speedrun.sh` to see full pipeline
- [ ] Explore evaluation tasks in `tasks/`
- [ ] Read `scripts/chat_web.py` (understand serving)
- [ ] Try custom task (Exercise 2)

---

## Common Questions & Answers

**Q: Why is it called "nanochat"?**
A: Minimal (~8K lines) but complete implementation of ChatGPT-like system.

**Q: Can I train on my laptop?**
A: Yes, but very slowly. Reduce model size (depth=4) and use CPU mode.

**Q: What's the smallest useful model?**
A: ~150M parameters (depth=20) trained on ~3B tokens can produce coherent text.

**Q: Why separate optimizers (Muon + AdamW)?**
A: Muon is optimized for 2D weight matrices, AdamW better for 1D embeddings.

**Q: How long does speedrun.sh take?**
A: ~4 hours on 8xH100 GPUs, costs ~$100 in cloud compute.

**Q: Can I use this for production?**
A: It's educational code. For production, consider:
- More robust error handling
- Better security for code execution
- Scalability improvements
- Monitoring and logging

**Q: What's the difference between base, mid, and sft models?**
- Base: Pretrained on raw text, predicts next word
- Mid: Trained on instruction data, understands tasks
- SFT: Fine-tuned for conversation, chatbot-ready

**Q: How do I customize the model's personality?**
A: Use `dev/gen_synthetic_data.py` to create custom training data, then include in SFT TaskMixture.

---

## Additional Resources

**Papers to read:**
1. "Attention is All You Need" (Transformer architecture)
2. "Training Compute-Optimal LLMs" (Chinchilla scaling laws)
3. "RoFormer: Enhanced Transformer with Rotary Position Embedding"
4. "GQA: Training Generalized Multi-Query Transformer" (Group-Query Attention)
5. "Muon Optimizer" (kellerjordan.github.io/posts/muon/)

**Related Projects:**
- nanoGPT (Karpathy's GPT implementation)
- llama.c (C implementation of Llama)
- minbpe (Minimal BPE tokenizer)

**Learning Resources:**
- Karpathy's "Neural Networks: Zero to Hero" YouTube series
- "The Illustrated Transformer" (Jay Alammar)
- "GPT in 60 Lines of NumPy" (Jay Mody)

---

## Final Tips for Learning

1. **Don't rush** - Understanding takes time
2. **Run the code** - Theory + practice = mastery
3. **Modify and break things** - Best way to learn boundaries
4. **Draw diagrams** - Visualize data flow and architecture
5. **Use debugger** - Step through training loop and forward pass
6. **Ask questions** - Check GitHub issues and discussions
7. **Contribute** - Fix bugs, add features, improve docs
8. **Build something** - Apply knowledge to your own project

**Remember:** This is production-quality research code. Every design choice has a reason. When something seems odd, dig deeper - there's usually a clever optimization or research insight behind it.

---

## Learning Progress Tracker

Track your understanding:

```
Core Concepts:
[ ] Tokenization (BPE)
[ ] Transformer architecture
[ ] Self-attention mechanism
[ ] Autoregressive generation
[ ] KV caching

Training:
[ ] Data loading and streaming
[ ] Gradient descent and backprop
[ ] Distributed training (DDP)
[ ] Gradient accumulation
[ ] Optimizer mechanics
[ ] Learning rate scheduling

Advanced:
[ ] Rotary position embeddings
[ ] Group-Query Attention
[ ] Mixed precision training
[ ] Checkpoint management
[ ] Scaling laws
[ ] Multi-task fine-tuning

Production:
[ ] Model serving and APIs
[ ] Inference optimization
[ ] Evaluation benchmarks
[ ] Tool augmentation
[ ] Safety and sandboxing
```

---

**Happy Learning! This codebase is a treasure trove of modern LLM engineering practices.**

*Last updated: January 2026*