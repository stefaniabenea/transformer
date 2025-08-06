import torch
from torch.utils.data import Dataset
import random



input_vocab = ['<pad>'] + [str(i) for i in range(10)]
input2idx = {ch: idx for idx, ch in enumerate(input_vocab)}
idx2input = {idx: ch for idx, ch in enumerate(input_vocab)}

target_vocab = ['<pad>', '<sos>', '<eos>'] + ['zero', 'unu', 'doi', 'trei', 'patru', 'cinci', 'șase', 'șapte', 'opt', 'nouă']
target2idx = {word: idx for idx, word in enumerate(target_vocab)}
idx2target = {idx: word for idx, word in enumerate(target_vocab)}

# return indices for a sequence
def encode_input(seq):
    return [input2idx[ch] for ch in seq]

def encode_target(seq):
    return [target2idx['<sos>']] + [target2idx[word] for word in seq] + [target2idx['<eos>']]

#return words instead of indices
def decode_target(tokens):
    words = []
    for t in tokens:
        word = idx2target.get(t, '<unk>')
        if word in ['<pad>', '<sos>']:
            continue
        if word == '<eos>':
            break
        words.append(word)
    return words


digit_to_word = {
    '0': 'zero', '1': 'unu', '2': 'doi', '3': 'trei', '4': 'patru',
    '5': 'cinci', '6': 'șase', '7': 'șapte', '8': 'opt', '9': 'nouă'
}

def generate_data(num_samples=1000, max_len=20):
    data = []
    for _ in range(num_samples):
        length = random.randint(1, max_len)
        digits = [str(random.randint(0,9)) for _ in range(length)]
        words = [digit_to_word[d] for d in digits]
        data.append( (digits, words) )
    return data

class NumberWordDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        digits, words = self.data[idx]
        input_ids = encode_input(digits)  
        target_ids = encode_target(words)
        return torch.tensor(input_ids), torch.tensor(target_ids)
    
def collate_fn(batch):
    inputs, targets = zip(*batch)  
    
    max_input_len = max([len(seq) for seq in inputs])
    max_target_len = max([len(seq) for seq in targets])
    
    padded_inputs = []
    padded_targets = []
    
    for inp, tgt in zip(inputs, targets):
       
        pad_len = max_input_len - len(inp)
        padded_inp = torch.cat([inp, torch.zeros(pad_len, dtype=torch.long)])
        padded_inputs.append(padded_inp)
        
        
        pad_len = max_target_len - len(tgt)
        padded_tgt = torch.cat([tgt, torch.zeros(pad_len, dtype=torch.long)])
        padded_targets.append(padded_tgt)
        
    input_batch = torch.stack(padded_inputs)
    target_batch = torch.stack(padded_targets)
    
    return input_batch, target_batch

def trim_sequence(tokens, pad_idx=0, sos_idx=1, eos_idx=2):
    
    result = []
    for t in tokens:
        if t == eos_idx:
            break
        if t == pad_idx or t == sos_idx:
            continue
        result.append(t)
    return result

