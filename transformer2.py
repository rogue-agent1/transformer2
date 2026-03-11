#!/usr/bin/env python3
"""Transformer v2 — complete encoder-decoder transformer from scratch.

One file. Zero deps. Does one thing well.

Full transformer: token embedding, positional encoding, multi-head attention,
feed-forward, layer norm, residual connections, encoder + decoder stacks.
"""
import math, random, sys

def matmul(A, B):
    m, n, p = len(A), len(A[0]), len(B[0])
    return [[sum(A[i][k]*B[k][j] for k in range(n)) for j in range(p)] for i in range(m)]

def transpose(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]

def softmax(row):
    mx = max(row)
    exps = [math.exp(x - mx) for x in row]
    s = sum(exps)
    return [e/s for e in exps]

def relu(x): return max(0, x)

def rand_mat(r, c, s=0.02):
    return [[random.gauss(0, s) for _ in range(c)] for _ in range(r)]

def add_vecs(a, b): return [x+y for x,y in zip(a, b)]

class LayerNorm:
    def __init__(self, d):
        self.gamma = [1.0]*d
        self.beta = [0.0]*d
        self.d = d
    def __call__(self, X):
        out = []
        for row in X:
            mu = sum(row)/self.d
            var = sum((x-mu)**2 for x in row)/self.d
            std = math.sqrt(var + 1e-6)
            out.append([(x-mu)/std * g + b for x, g, b in zip(row, self.gamma, self.beta)])
        return out

class MultiHeadAttention:
    def __init__(self, d, h):
        self.d, self.h, self.dk = d, h, d//h
        self.Wq = rand_mat(d,d); self.Wk = rand_mat(d,d)
        self.Wv = rand_mat(d,d); self.Wo = rand_mat(d,d)

    def __call__(self, Q, K, V, mask=None):
        Qp = matmul(Q, self.Wq); Kp = matmul(K, self.Wk); Vp = matmul(V, self.Wv)
        heads = []
        for i in range(self.h):
            s, e = i*self.dk, (i+1)*self.dk
            qh = [[r[j] for j in range(s,e)] for r in Qp]
            kh = [[r[j] for j in range(s,e)] for r in Kp]
            vh = [[r[j] for j in range(s,e)] for r in Vp]
            scores = matmul(qh, transpose(kh))
            scale = math.sqrt(self.dk)
            scores = [[v/scale for v in row] for row in scores]
            if mask:
                scores = [[scores[a][b] if mask[a][b] else -1e9 for b in range(len(scores[0]))] for a in range(len(scores))]
            w = [softmax(row) for row in scores]
            heads.append(matmul(w, vh))
        merged = []
        for s in range(len(Q)):
            row = []
            for h in heads: row.extend(h[s])
            merged.append(row)
        return matmul(merged, self.Wo)

class FeedForward:
    def __init__(self, d, dff):
        self.W1 = rand_mat(d, dff); self.b1 = [0.0]*dff
        self.W2 = rand_mat(dff, d); self.b2 = [0.0]*d
    def __call__(self, X):
        h = matmul(X, self.W1)
        h = [[relu(h[i][j]+self.b1[j]) for j in range(len(self.b1))] for i in range(len(h))]
        o = matmul(h, self.W2)
        return [[o[i][j]+self.b2[j] for j in range(len(self.b2))] for i in range(len(o))]

class EncoderLayer:
    def __init__(self, d, h, dff):
        self.attn = MultiHeadAttention(d, h)
        self.ff = FeedForward(d, dff)
        self.norm1 = LayerNorm(d); self.norm2 = LayerNorm(d)
    def __call__(self, X):
        a = self.attn(X, X, X)
        X = self.norm1([add_vecs(X[i], a[i]) for i in range(len(X))])
        f = self.ff(X)
        return self.norm2([add_vecs(X[i], f[i]) for i in range(len(X))])

class DecoderLayer:
    def __init__(self, d, h, dff):
        self.self_attn = MultiHeadAttention(d, h)
        self.cross_attn = MultiHeadAttention(d, h)
        self.ff = FeedForward(d, dff)
        self.norm1 = LayerNorm(d); self.norm2 = LayerNorm(d); self.norm3 = LayerNorm(d)
    def __call__(self, X, enc_out, causal_mask):
        a = self.self_attn(X, X, X, causal_mask)
        X = self.norm1([add_vecs(X[i], a[i]) for i in range(len(X))])
        c = self.cross_attn(X, enc_out, enc_out)
        X = self.norm2([add_vecs(X[i], c[i]) for i in range(len(X))])
        f = self.ff(X)
        return self.norm3([add_vecs(X[i], f[i]) for i in range(len(X))])

class Transformer:
    def __init__(self, vocab_size=100, d_model=32, n_heads=4, n_layers=2, dff=64):
        self.d = d_model
        self.embed = rand_mat(vocab_size, d_model, 0.1)
        self.enc_layers = [EncoderLayer(d_model, n_heads, dff) for _ in range(n_layers)]
        self.dec_layers = [DecoderLayer(d_model, n_heads, dff) for _ in range(n_layers)]
        self.output_proj = rand_mat(d_model, vocab_size)

    def _embed(self, tokens):
        X = [self.embed[t][:] for t in tokens]
        for i, row in enumerate(X):
            for j in range(self.d):
                if j % 2 == 0:
                    row[j] += math.sin(i / 10000**(j/self.d))
                else:
                    row[j] += math.cos(i / 10000**((j-1)/self.d))
        return X

    def encode(self, src_tokens):
        X = self._embed(src_tokens)
        for layer in self.enc_layers:
            X = layer(X)
        return X

    def decode(self, tgt_tokens, enc_out):
        X = self._embed(tgt_tokens)
        n = len(tgt_tokens)
        mask = [[1 if j <= i else 0 for j in range(n)] for i in range(n)]
        for layer in self.dec_layers:
            X = layer(X, enc_out, mask)
        logits = matmul(X, self.output_proj)
        return logits

    def forward(self, src, tgt):
        enc = self.encode(src)
        return self.decode(tgt, enc)

def main():
    random.seed(42)
    print("=== Transformer (Encoder-Decoder) ===\n")
    model = Transformer(vocab_size=50, d_model=16, n_heads=2, n_layers=2, dff=32)
    src = [1, 5, 10, 2]  # source tokens
    tgt = [1, 7, 3]      # target tokens
    logits = model.forward(src, tgt)
    print(f"Source: {src} ({len(src)} tokens)")
    print(f"Target: {tgt} ({len(tgt)} tokens)")
    print(f"Output logits: ({len(logits)}, {len(logits[0])}) = (seq_len, vocab_size)")
    # Greedy decode last position
    last = logits[-1]
    pred = last.index(max(last))
    print(f"Next token prediction: {pred}")
    # Count params
    params = sum(len(src)*len(src[0]) if isinstance(src, list) and isinstance(src[0], list) else 0
                 for src in [model.embed, model.output_proj])
    print(f"\nModel: d={model.d}, heads=2, layers=2")
    print(f"Embedding: ({len(model.embed)}, {len(model.embed[0])})")

if __name__ == "__main__":
    main()
