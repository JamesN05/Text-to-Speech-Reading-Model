import torch;
from parameters import parameters

symbolToID = {
    symbol: i for i, symbol in enumerate(parameters.symbols)
}

def textToSequence(text):
    text = text.lower()
    sequence = []
    for symbol in text:
        id = symbolToID.get(symbol, None)
        if id is not None:
            sequence.append(id)

    sequence.append(symbolToID['EOS'])
    return torch.tensor(sequence, dtype=torch.long)
