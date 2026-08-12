# Sparse Decoder Demo

This workspace now includes a research-safe educational prototype in [MECsparse_decoder_demo.py](/C:/Files/crypto/MECsparse_decoder_demo.py). It demonstrates a more complete linear-code workflow with explicit message generation, encoding, sparse error injection, syndrome computation, neural decoding, and message recovery. It is intentionally **not** a Classic McEliece implementation, does **not** accept real public keys, and does **not** derive shared secrets.

The default configuration uses a small systematic code with:

- `n = 16`
- field degree `m = 4`
- error weight `t = 3`
- derived syndrome length `m * t = 12`
- derived message length `n - mt = 4`

## What it does

- `STEP 1`: Builds a small synthetic parity-check matrix.
- `STEP 2`: Generates random messages and encodes clean codewords.
- `STEP 3`: Injects sparse errors and computes syndromes.
- `STEP 4`: Builds features from the observed noisy words.
- `STEP 5`: Chooses a backend.
- `STEP 6`: Trains a neural network.
- `STEP 7`: Decodes held-out samples with top-`k` selection.
- `STEP 8`: Verifies recovered clean codewords and messages.
- `STEP 9`: Prints one worked example.

## Local CPU run on this Windows machine

```powershell
C:\Users\[USERNAME]\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe C:\Files\crypto\MECsparse_decoder_demo.py --backend numpy --epochs 40
```

With the current fixed default seed and complete pipeline, the default `--backend numpy --epochs 40` run now produces a much harder and more realistic task than the earlier shortcut demo, so its accuracy is lower than the old `0.988` figure.

## Ubuntu 24.04 with CUDA

Use the same script, but install a CUDA-enabled PyTorch build first. Then run:

```bash
conda activate pytorchsenv
python MECsparse_decoder_demo.py --backend torch --device cuda --epochs 40
```

If PyTorch is not installed, the script falls back to the NumPy CPU backend when `--backend auto` is used.

You can now control network depth with `--hidden-layers`. The default remains one hidden layer, and `--hidden-dim` is the width used for each hidden layer. For example:

```bash
python MECsparse_decoder_demo.py --backend torch --device cuda --epochs 40 --hidden-dim 64 --hidden-layers 3
```
