# Number-to-Words Transformer

This project implements a Transformer model that converts sequences of digits into their corresponding Romanian words. For example, it transforms ['1', '2', '3', '4] into ['unu', 'doi', 'trei', 'patru'].

## Features

- Custom dataset generation for number-to-word mapping
- Transformer architecture with positional encoding
- Training and validation pipeline with accuracy tracking
- Inference with autoregressive decoding and masking
- Command-line interface for inference input sequence

## Requirements

- Python 3.7+
- PyTorch
- Matplotlib (for plotting training curves)

## Usage

### Training

Run the training script:

```bash
python train.py
```
This will train the Transformer and save the model as transformer_model.pth.

### Inference
Run the inference script with a digit sequence as a command-line argument to convert it to words:
```
python inference.py 1234
```
or with space-separated digits:
```
python inference.py "1 2 3 4"
```
Modify the input sequence as needed.

## Notes
- The model uses start-of-sequence (<sos>) and end-of-sequence (<eos>) tokens for sequence handling.
- Autoregressive decoding is implemented with causal masking to prevent the model from seeing future tokens during training and inference.
- The inference script accepts the input sequence directly from the command line for convenience.
