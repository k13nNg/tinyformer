class Vocabulary:
    def __init__(self, min_freq=2):
        # Special tokens with reserved IDs
        # <pad>=0, <sos>=1, <eos>=2, <unk>=3
        
        # Two dictionaries:
        # token → index  (for encoding)
        # index → token  (for decoding)
        self.t2i = {"<pad>": 0, "<sos>": 1, "<eos>": 2, "<unk>":3}
        self.i2t = {0: "<pad>", 1: "<sos>", 2: "<eos>", 3: "<unk>"}
        self.index = 4
        self.min_freq = min_freq

    def __len__(self):
        return len(self.t2i)

    def build(self, tokenized_sentences):
        # 1. Count frequency of every token across all sentences
        # 2. For tokens with freq >= min_freq, add to dictionaries
        freq_map = {}

        for sentence in tokenized_sentences:
            for token in sentence:
                if token in freq_map:
                    freq_map[token] += 1
                else:
                    freq_map[token] = 1
        
        for token in freq_map:
            if (freq_map[token] >= self.min_freq):
                self.t2i[token] = self.index
                self.i2t[self.index] = token
                self.index += 1

        
    def encode(self, token_list):
        '''
        Convert token_list to list of idices, replace rareword with <unk>
        '''
        idx_list = [self.t2i["<sos>"]]

        for token in token_list:
            idx_list.append(self.t2i.get(token, self.t2i["<unk>"]))
        
        idx_list.append(self.t2i["<eos>"])

        return idx_list

    def decode(self, index_list):
        '''
        Convert index_list to list of tokens, stop at <eos> and skip <pad>/ <sos>
        '''
        token_list = []

        for i in index_list:
            token = self.i2t[i]

            if token == "<eos>":
                break
            elif token == "<pad>" or token == "<sos>":
                pass
            else:
                token_list.append(token)

        return token_list
