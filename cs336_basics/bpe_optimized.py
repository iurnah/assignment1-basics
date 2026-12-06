import regex as re
import heapq
from collections import defaultdict
from tqdm.contrib.concurrent import process_map

PAT_string = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
PAT = re.compile(PAT_string)

# ---------- 基础工具 ----------

def read_text(input_path: str) -> str:
    with open(input_path, "r", encoding="utf-8") as f:
        return f.read()

def split_by_special(text, special_tokens, drop_special=True):
    if not special_tokens:
        return [text]
    special_tokens = sorted(special_tokens, key=len, reverse=True)
    pattern = "|".join(re.escape(tok) for tok in special_tokens)
    pattern = f"({pattern})" if not drop_special else pattern
    return [c for c in re.split(pattern, text) if c]

def word2bytes(word: str):
    return tuple(bytes([b]) for b in word.encode("utf-8"))

def count_word(text: str):
    cnt = defaultdict(int)
    for m in PAT.finditer(text):
        cnt[word2bytes(m.group(0))] += 1
    return cnt

def merge_dicts(dicts):
    merged = defaultdict(int)
    for d in dicts:
        for k, v in d.items():
            merged[k] += v
    return merged

def get_basic_vocab(special_tokens):
    vocab = {tid: bytes([tid]) for tid in range(256)}
    for i, tok in enumerate(special_tokens, start=256):
        vocab[i] = tok.encode("utf-8")
    return vocab

def apply_merge(word_bytes, merge_pair):
    merged_sym = merge_pair[0] + merge_pair[1]
    out = []
    i = 0
    while i < len(word_bytes):
        if i + 1 < len(word_bytes) and word_bytes[i:i+2] == list(merge_pair):
            out.append(merged_sym)
            i += 2
        else:
            out.append(word_bytes[i])
            i += 1
    return tuple(out)

# ---------- 新增：occ 表 + 堆 ----------

def build_occ_tables(word_cnt):
    """
    word_occ[word_id]   = (word_bytes, freq)
    pair_occ[pair]      = {word_id1, word_id2, ...}
    pair_freq[pair]     = 累计频数
    """
    word_occ = {}
    pair_occ = defaultdict(set)
    pair_freq = defaultdict(int)

    for wid, (wbytes, freq) in enumerate(word_cnt.items()):
        word_occ[wid] = (wbytes, freq)
        if len(wbytes) >= 2:
            for pair in zip(wbytes[:-1], wbytes[1:]):
                pair_occ[pair].add(wid)
                pair_freq[pair] += freq
    return word_occ, pair_occ, pair_freq

def build_heap(pair_freq):
    heap = [(-freq, pair) for pair, freq in pair_freq.items()]
    heapq.heapify(heap)
    return heap

def get_max_pair_lazy(heap, pair_freq):
    """
    弹出堆顶，若与真实 freq 不符说明过期 -> 丢弃，继续。
    """
    while heap:
        neg_freq, pair = heap[0]
        if pair_freq[pair] != -neg_freq:
            heapq.heappop(heap)      # 过期
            continue
        return pair
    return None  # 所有 pair 都被合并完

def update_after_merge(word_occ, pair_occ, pair_freq, heap, merge_pair):
    """
    只更新受 merge_pair 影响的 pretoken
    """
    affected = list(pair_occ[merge_pair])
    pair_occ[merge_pair].clear()

    # 真实频数用不到了，不再减；lazy 过期策略会自动淘汰旧值
    for wid in affected:
        wbytes, freq = word_occ[wid]

        # 1) 先把旧 word 的所有 pair 在 occ 表里注销
        if len(wbytes) >= 2:
            for p in zip(wbytes[:-1], wbytes[1:]):
                if wid in pair_occ[p]:
                    pair_occ[p].discard(wid)

        # 2) 生成新 word，并重新登记
        new_wbytes = apply_merge(wbytes, merge_pair)
        word_occ[wid] = (new_wbytes, freq)

        if len(new_wbytes) >= 2:
            for p in zip(new_wbytes[:-1], new_wbytes[1:]):
                pair_occ[p].add(wid)
                pair_freq[p] += freq          # 只加不减
                heapq.heappush(heap, (-pair_freq[p], p))

# ---------- 训练主函数 ----------

def train_bpe(input_path, vocab_size, special_tokens=()):
    text = read_text(input_path)
    chunks = split_by_special(text, special_tokens)

    # 计数可以并行
    word_dicts = (
        process_map(count_word, chunks, chunksize=1)
        if len(chunks) >= 4
        else list(map(count_word, chunks))
    )
    word_cnt = merge_dicts(word_dicts)

    # === 初始化 occ & heap ===
    word_occ, pair_occ, pair_freq = build_occ_tables(word_cnt)
    heap = build_heap(pair_freq)

    # === 初始化 vocab ===
    vocab = get_basic_vocab(special_tokens)
    base = len(vocab)
    merges_needed = vocab_size - base
    merges = []

    for i in range(merges_needed):
        best_pair = get_max_pair_lazy(heap, pair_freq)
        if best_pair is None:
            break  # 提前终止：再也找不到可合并的 pair
        merges.append(best_pair)
        vocab[base + i] = best_pair[0] + best_pair[1]

        update_after_merge(word_occ, pair_occ, pair_freq, heap, best_pair)

    return vocab, merges