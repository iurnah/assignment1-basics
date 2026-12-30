import regex as re
from collections import defaultdict
from tqdm.contrib.concurrent import process_map

PAT = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

def read_text(input_path):
    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()
    return text

def split_by_special(text, special_tokens, drop_special=True):
    """Split text at special tokens so no merge can cross them.

    Example: text = "Hi<|endoftext|>Bye", special_tokens = ["<|endoftext|>"]
        drop_special=True  -> ["Hi", "Bye"]
        drop_special=False -> ["Hi", "<|endoftext|>", "Bye"]
    """
    if not special_tokens:
        return [text]

    # Sort by descending length to prioritize longer tokens (e.g., "<|endoftext|><|endoftext|>" before "<|endoftext|>")
    special_tokens = sorted(special_tokens, key=len, reverse=True)

    pattern = "|".join(re.escape(tok) for tok in special_tokens)
    if not drop_special: pattern = f"({pattern})"

    pattern = re.compile(pattern)
    chunks = pattern.split(text)
    return [c for c in chunks if c]  # remove empty strings

def word2bytes(word):
    """Convert a word to a tuple of single-byte bytes objects.

    Example: "Hi韩" -> (b'H', b'i', b'\xe9', b'\x9f', b'\xa9')
    """
    "Convert word string to tuple of bytes"
    a = list(word.encode('utf-8'))
    return tuple(bytes([i]) for i in a)

def count_word(text):
    """Pre-tokenize text with PAT and count each word (as a bytes tuple).

    One-byte words are skipped because they contain no pairs.

    Example: "a low low" ->
        {(b' ', b'l', b'o', b'w'): 2}      # "a" is skipped
    """
    word_cnt = defaultdict(int)
    for m in PAT.finditer(text):
        word = m.group(0)
        word_bytes = word2bytes(word)
        if len(word_bytes)>=2:
            word_cnt[word_bytes]+=1
    return word_cnt

def merge_dicts(dicts):
    """Sum the counts from several dicts into one.

    Example: [{"x": 1, "y": 2}, {"x": 3}] -> {"x": 4, "y": 2}
    """    
    merged = defaultdict(int)
    for d in dicts:
        for k, v in d.items():
            merged[k] += v
    return merged

def count_pair(word_cnt):
    """Count adjacent pairs, weighted by word frequency.

    Example: {(b'l', b'o', b'w'): 5, (b'l', b'o'): 2} ->
        {(b'l', b'o'): 7, (b'o', b'w'): 5}
    """
    pair_cnt = defaultdict(int)
    for word_bytes,cnt in word_cnt.items():
        for pair in zip(word_bytes[:-1],word_bytes[1:]):
            pair_cnt[pair]+=cnt
    return pair_cnt

def get_max_pair(pair_cnt):
    """Return the most frequent pair; ties go to the lexicographically greatest.

    Example: {(b'l', b'o'): 7, (b'o', b'w'): 7, (b'e', b'r'): 2} -> (b'o', b'w')
    """    
    max_pair, _ = max(pair_cnt.items(), key=lambda x: (x[1], x[0]))  # lexicographic tie-breaker
    return max_pair


def get_basic_vocab(special_tokens):
    """Build the initial vocab: 256 single bytes, then the special tokens.

    Example: ["<|endoftext|>"] ->
        {0: b'\\x00', ..., 97: b'a', ..., 255: b'\\xff', 256: b'<|endoftext|>'}
    """    
    vocab={token:bytes([token]) for token in range(256)}

    for i,token in enumerate(special_tokens):
        token_id = 256+i
        vocab[token_id] = token.encode("utf-8")
    return vocab


def apply_merge(word_bytes,merge):
    """Replace each occurrence of the merge pair in one word, left to right.

    Example: word (b'l', b'o', b'w', b'e', b'r'), merge (b'o', b'w') ->
        (b'l', b'ow', b'e', b'r')
    """    
    merged = merge[0]+merge[1]
    i = 0
    new_word_bytes = []
    while i < len(word_bytes):
        # Check for match
        if i < len(word_bytes) - 1 and word_bytes[i] == merge[0] and word_bytes[i+1] == merge[1]:
            new_word_bytes.append(merged)
            i += 2
        else:
            new_word_bytes.append(word_bytes[i])
            i += 1
    return tuple(new_word_bytes)

def update_cnt(word_cnt,pair_cnt, merge_pair):
    """Apply one merge to all words and adjust the pair counts to match.

    Only words containing the pair are recounted: their old pairs are
    subtracted, then their new pairs are added.

    Example: word_cnt = {(b'l', b'o', b'w'): 5}, merge_pair = (b'o', b'w')
        pair_cnt before: {(b'l', b'o'): 5, (b'o', b'w'): 5}
        new_word_cnt:    {(b'l', b'ow'): 5}
        new_pair_cnt:    {(b'l', b'ow'): 5}
    """
    new_word_cnt = defaultdict(int)
    new_pair_cnt = defaultdict(int, pair_cnt) # copy with defaultdict

    for word_bytes,cnt in word_cnt.items():

        #----------for word cnt ---------------

        old_pairs = list(zip(word_bytes[:-1], word_bytes[1:]))

        # Keep the original count if the merge not appear in the key
        if merge_pair not in old_pairs:
            new_word_cnt[word_bytes]+=cnt
            continue

        # Use updated key if merge appear
        new_word = apply_merge(word_bytes,merge_pair)
        new_word_cnt[new_word]+=cnt

        #--------for pair cnt ----------------

        # Decrease all old pair counts
        for pair in old_pairs:
            new_pair_cnt[pair]-=cnt
            if new_pair_cnt[pair] ==0:
                del new_pair_cnt[pair]

        # Count new pairs in the new word
        new_pairs = list(zip(new_word[:-1], new_word[1:]))
        for p in new_pairs:
            new_pair_cnt[p] += cnt

    return new_word_cnt,new_pair_cnt


def train_bpe(input_path,vocab_size,special_tokens):
    """Train BPE on a file and return (vocab, merges).

    Example: file "ab ab ab", vocab_size=259, special_tokens=["<|endoftext|>"]
        257 base entries, so 2 merges:
        merges = [(b'a', b'b'), (b' ', b'ab')]
        vocab  = base entries + {257: b'ab', 258: b' ab'}
    """
    text = read_text(input_path)
    chunks = split_by_special(text,special_tokens)

    # Only parallelize if chunk count is big enough
    if len(chunks) < 4: word_dicts = list(map(count_word, chunks))
    else: word_dicts = process_map(count_word, chunks, chunksize=1)

    word_cnt = merge_dicts(word_dicts)
    pair_cnt = count_pair(word_cnt)

    vocab = get_basic_vocab(special_tokens)
    base_vocab_size = len(vocab)
    n_merges=vocab_size-base_vocab_size

    merges = []
    for i in range(n_merges):
        max_pair = get_max_pair(pair_cnt)
        vocab[base_vocab_size+i] = max_pair[0]+max_pair[1]
        merges.append(max_pair)
        word_cnt, pair_cnt = update_cnt(word_cnt,pair_cnt,max_pair)
    return vocab, merges