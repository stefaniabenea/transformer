import torch
import argparse
from dataset import target2idx, input2idx, idx2target, encode_input, decode_target
from models import TransformerModel
import torch.nn as nn

def inference(model, device, input_seq, max_len=20):
    model.eval()
    src = torch.tensor([encode_input(input_seq)], dtype=torch.long).to(device)  
    tgt_indices = [target2idx['<sos>']]
    
    for _ in range(max_len):
        tgt = torch.tensor([tgt_indices], dtype=torch.long).to(device)
        
        if tgt.size(1) == 1:
            tgt_mask = torch.zeros((1, 1), device=device)  
        else:
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1)).to(device)
        
        with torch.no_grad():
            outputs = model(src, tgt, tgt_mask=tgt_mask)  
            next_token_logits = outputs[:, -1, :]  
            next_token = next_token_logits.argmax(dim=-1).item()
        
        tgt_indices.append(next_token)
        
        if next_token == target2idx['<eos>']:
            break
    
    decoded_words = decode_target(tgt_indices)
    return decoded_words

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Number to Words Transformer Inference")
    parser.add_argument("--sequence", type=str, help="Sequence of digits (e.g., 1234 or 1 2 3 4)")
    args = parser.parse_args()

    
    input_seq = list(args.sequence) if len(args.sequence) == 1 or ' ' not in args.sequence else args.sequence.split()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    input_vocab_size = len(input2idx)
    target_vocab_size = len(idx2target)
    
    model = TransformerModel(
        input_vocab_size=input_vocab_size,
        target_vocab_size=target_vocab_size,
        embed_size=128,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        forward_expansion=2,
        dropout=0.1,
        max_len=5000
    ).to(device)
    
    model.load_state_dict(torch.load("transformer_model.pth", map_location=device))
    model.eval() 

    output_words = inference(model, device, input_seq)
    
    print("Input numbers:", input_seq)
    print("Output words:", output_words)
