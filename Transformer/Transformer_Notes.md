# 一、RNN的不足

1. ​**梯度消失或梯度爆炸**​：RNN在反向传播过程中存在梯度消失或梯度爆炸问题，这限制了RNN捕捉长期依赖关系的能力（能够捕捉的依赖关系难以超过50步）
2. ​**并行性差**​：RNN的序列特性使其难以并行化，从而限制了模型的训练速度

# 二、Transformer

## 2.1 Transformer提出背景

“变形金刚”是在论文《[Attention is All You Need](https://arxiv.org/abs/1706.03762)》中提出的。它的TensorFlow实现可以作为Tensor2Tensor包的一部分。哈佛大学的NLP小组创建了一个指南，用PyTorch实现注释了这篇论文。在这篇文章中，我们将尝试简化一些内容，并逐一介绍概念，希望能够让没有深入了解主题的人更容易理解。

### 预习资料链接：

* 【**​The Illustrated Transformer】​**https://jalammar.github.io/illustrated-transformer/
* 【​**Xbotics Roadmap to Embodied-AI**​】https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-Guide
* ​【**Transformer论文逐段精读**​】https://www.bilibili.com/video/BV1pu411o7BE?spm\_id\_from=333.788.videopod.sections&vd\_source=87d0f60121a2a407be4b44823839ba77

## 2.2 整体看看Transformer是什么

我们先把模型看作一个单一的黑盒子。在机器翻译应用中，它会将一种语言中的一句话输出到另一种语言中的句子。

![](https://bcnqet6bl2ik.feishu.cn/space/api/box/stream/download/asynccode/?code=YWJlYWI1MmNlNjkxMDg2ZmEzNTdhMmU3ZGU0NjgxYjFfYXJoMFdmZnlSZTZ2MXFuV2o3TmNtRlY0MmloZ2M4QlVfVG9rZW46V1VtaWJUQVBMbzdNUk54WHBzOWM4bTZjbjljXzE3NzA4OTk0MTk6MTc3MDkwMzAxOV9WNA)

接着打开这个Transformer黑盒，可以看到编码部分和解码部分。

![](https://bcnqet6bl2ik.feishu.cn/space/api/box/stream/download/asynccode/?code=NjE3YTQwMzJmZTNmZjc4Y2ZhOWM2NzU1ZjRkZGU3M2RfN1pjUzQ4VmNnN2RFSjR3dlFSREZycnpMb2tGRVlRdEpfVG9rZW46R05lRmI0WVlNb2QxanZ4d2lKeGNRMlpEbnhiXzE3NzA4OTk0MTk6MTc3MDkwMzAxOV9WNA)

编码部分是编码器堆栈，解码器部分同样如此。

![](https://bcnqet6bl2ik.feishu.cn/space/api/box/stream/download/asynccode/?code=NGViNDBjOTg2MTNiMTJlYjUzOWRmOWFmNWQ5NDU2ZDhfcFFBNW9Rdk5oSXFLVTZRTldLM1lyVE1UTGx4NUtCWHVfVG9rZW46RHEzdWI3ZXZXb3JPelB4SDh2RmNvblk3bmJlXzE3NzA4OTk0MTk6MTc3MDkwMzAxOV9WNA)

不同编码器虽然结构相同但是权重不同，编码器的每个子层分为两层，分别是self-attention和feed forward neural network

![](https://bcnqet6bl2ik.feishu.cn/space/api/box/stream/download/asynccode/?code=Njc0MTc2YzFjYTRmNWRmMTc4MDEzOTE5M2Q5MTFkNjRfeWpEY0pLUThkSXd2NEZKbjhyT3ZuWmpJbUhmSTkzN3FfVG9rZW46QmhyWmJqbDhvb1IwbHF4MTJHUWM1SGI0bnlkXzE3NzA4OTk0MTk6MTc3MDkwMzAxOV9WNA)

解码器除了有self-attention和feed forward neural network，中间还有一层attention，用来关注输入语句的相关部分。

## 2.3 [什么是Q/K/V](https://zhuanlan.zhihu.com/p/688660519)

![](https://bcnqet6bl2ik.feishu.cn/space/api/box/stream/download/asynccode/?code=ZWFjOTMzMjQyMWE5ZTJkZDZlZmZkNWFhMmIwZGUzMDBfYVRyNEQwYlVKUkRQcTdHQThRZmt5allIU0t5NDloZzNfVG9rZW46WFViN2JtVllPb2ZreHl4dWpoc2NNV0xYbnpiXzE3NzA4OTk0MTk6MTc3MDkwMzAxOV9WNA)

每一个输入的词，都会被编码成一个向量，长度为dk。当两个编码的内积值越大，表示两个词的关联度越高。而Q相当于是一个询问向量，想找出哪个向量和它关联度最高。K则相当于是一个被询问的对象，被Q匹配。当Q和K做内积时，便体系了两个词的关联度。

当然，仅有关联度是不够的，需要体现文本本身的内容，也就需要乘上V。此时，发现向量都是固定的值，没有参数可以调，这时就出现了三个矩阵Wq,Wk,Wv, 它们都是一个更新的权重矩阵。

![](https://bcnqet6bl2ik.feishu.cn/space/api/box/stream/download/asynccode/?code=YTFlNzcxYjU4OGMzNTc3NTc3ZDc4NzQ0NDYwYmFhZjRfYWUyTEEyOGN4Q2RyQm5OcElLOU9wVnd0V3pIUXFUMFZfVG9rZW46V3VSZmJCWHp3b2FzdEV4NWVLMmN6eWJ0bkNkXzE3NzA4OTk0MTk6MTc3MDkwMzAxOV9WNA)

对于self-attention的公式，还有以下几个注意点：

$$
\text{Attention}(Q,K,V) = \text{softmax}\left( \frac{QK^\top}{\sqrt{d_k}}\right) V
$$

* ​**除以根号dk的作用**​：通过数学推导可知QK内积后的均值为0，方差为dk。为了保证后续梯度的稳定性，我们再除以根号dk，重新把他们内积的方差变为1，就解决了这个问题。
* ​**softmax的作用**​：需要映射到0和1之间的概率分布

![](https://bcnqet6bl2ik.feishu.cn/space/api/box/stream/download/asynccode/?code=NmYxYTM3MDI4ZWY0MjQxNTJjZDkzZjAyNTU3MGJkOThfSUZOWGJGbXRBMnQ3eVlGcEJEU3o5ZWlVVzBBOGExMVVfVG9rZW46SVpjcGIzSmF6b1JFV2x4QThrVWNYNjhrbjVmXzE3NzA4OTk0MTk6MTc3MDkwMzAxOV9WNA)

## 2.4 什么是Muti-head

多头注意力机制（Multi-Head Attention）是Transformer的核心创新之一。它的核心思想是：与其只进行一次注意力计算，不如并行地进行多次注意力计算，每次关注不同的信息维度。

### 直观理解

想象你在阅读一篇文章时，你会同时关注多个方面：

* 语法结构关系
* 语义相似性
* 指代关系
* 情感色彩

单一的注意力机制很难同时捕捉所有这些不同的关系类型。Multi-head Attention通过使用多组不同的 ​*WQ*​,​*WK*​,*WV*  矩阵，让模型能够同时从多个"角度"去理解输入序列。

### 工作流程

```Plain
输入 X (batch_size, seq_len, d_model)
        │
        ├──→ [W_Q1, W_K1, W_V1] ──→ Attention ──→ head_1 ──┐
        ├──→ [W_Q2, W_K2, W_V2] ──→ Attention ──→ head_2 ──┤
        │                              ...                  ├──→ Concat ──→ W_O ──→ 输出
        ├──→ [W_Qh, W_Kh, W_Vh] ──→ Attention ──→ head_h ──┘
```

![](https://bcnqet6bl2ik.feishu.cn/space/api/box/stream/download/asynccode/?code=MTMyMzYyZTFlM2VmMDk1YjczY2E3NmQzZTcwMjMzYTZfV1JOZXkzcXRYWHNxbVluZUdTUENwRFk5S3JOS3czQ05fVG9rZW46Q05jN2JuUXk5b1p4QW14ODg1U2NXTHJKbmVjXzE3NzA4OTk0MTk6MTc3MDkwMzAxOV9WNA)

### 什么是Wo

在得到八个不同的Z矩阵之后，需要进行拼接，来表示一个词的向量。所以我们需要一种方法，把这八个缩小成一个矩阵。我们该怎么做？我们将矩阵串联，然后乘以额外的权重矩阵Wo。

![](https://bcnqet6bl2ik.feishu.cn/space/api/box/stream/download/asynccode/?code=YWE3YTJiZTM4MmE3YjZmYjE3MGNhNTJhYzY5ODhjNGFfZFJERTlXd3BQa1U3c0VPeXhlVUR5SGI0cUpjRW1xOFhfVG9rZW46QnIzV2J4WE82b1FiSnN4TjJLa2NPNDUxbndoXzE3NzA4OTk0MTk6MTc3MDkwMzAxOV9WNA)

## 2.5 什么是位置编码

Transformer完全基于Attention机制，没有循环（RNN）也没有卷积（CNN）。这意味着模型本身对序列的顺序是不敏感的——无论你把词序打乱成什么样，Attention计算出的结果都是一样的。因此，我们需要位置编码（Positional Encoding）来注入位置信息。

### 核心思想

位置编码的目的是给每个位置赋予一个唯一的"身份标识"，让模型能够区分不同位置的词。理想的位置编码应该满足：

1. 唯一性：每个位置有唯一的编码
2. 相对关系：位置 ​*pos*​+*k*  的编码可以通过位置 *pos*  的编码推导出来
3. 有界性：编码值应该在固定范围内，不随序列长度无限增长
4. 连续性：相邻位置的编码应该相似

原论文使用的是正弦/余弦函数：

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

$$
PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

### 使用正弦位置编码的好处

正弦位置编码的重要性质：对于固定的偏移量 *k* ，​*PEpos*​+*k*  可以表示为 *PEpos*  的线性函数：

$$
\begin{bmatrix} \sin(\omega \cdot (pos+k)) \\ \cos(\omega \cdot (pos+k)) \end{bmatrix} = \begin{bmatrix} \cos(\omega k) & \sin(\omega k) \\ -\sin(\omega k) & \cos(\omega k) \end{bmatrix} \begin{bmatrix} \sin(\omega \cdot pos) \\ \cos(\omega \cdot pos) \end{bmatrix}
$$

### 位置编码的添加方式

位置编码直接与词嵌入相加：

$$
X = \text{Embedding}(input) + PE
$$

## 2.6 什么是掩码

编码的时候，注意力层可以关注到整个句子，而再解码的时候，可就不能预测未来，只能根据先前的内容进行解码，所以需要进行掩码覆盖后续的内容。

在Attention计算中，将padding位置的注意力分数设为一个极大的负数（如 −109 ），这样经过softmax后这些位置的权重就接近0：

$$
\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + \text{mask}\right)V
$$

![](https://bcnqet6bl2ik.feishu.cn/space/api/box/stream/download/asynccode/?code=MWU1MGM3MDVjZWRmODQ2ZTRhYzUwNGQ4MGRmMTJmYWJfWGhTNFMzZENLSEZ6RTgzMDNOc2dqQ1I4aEdpMDRNZ05fVG9rZW46T2tqWGJkZ1oybzZkekN4cW96YmNKQ0xrbjZjXzE3NzA4OTk0MTk6MTc3MDkwMzAxOV9WNA)

# 三、Pytorch代码段

参考图片：

![](https://bcnqet6bl2ik.feishu.cn/space/api/box/stream/download/asynccode/?code=ZTg2NjJjNjZlMmFkMjYxOWM3NDI2NzNiYWM4YzQyZjFfY3U4WkNESmJ0R0FkbVljS2gyelpLNDFFQVZwRkFLUWxfVG9rZW46SURSUWJnN0pjb2lLanN4OVpsdmNadERCbkJMXzE3NzA4OTk0MTk6MTc3MDkwMzAxOV9WNA)

## 3.1 完整的Transformer实现

```Python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    """多头注意力机制"""
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model必须能被num_heads整除"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        # 定义线性变换层
        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)
        self.W_O = nn.Linear(d_model, d_model)
        
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        计算缩放点积注意力
        Q, K, V: (batch_size, num_heads, seq_len, d_k)
        mask: (batch_size, 1, 1, seq_len) 或 (batch_size, 1, seq_len, seq_len)
        """
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        # scores: (batch_size, num_heads, seq_len, seq_len)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 1, -1e9)
        
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, V)
        return output, attn_weights
    
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # 线性变换并分头
        Q = self.W_Q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_K(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_V(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        # Q, K, V: (batch_size, num_heads, seq_len, d_k)
        
        # 计算注意力
        attn_output, attn_weights = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # 合并多头
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        
        # 最终线性变换
        output = self.W_O(attn_output)
        return output, attn_weights


class PositionwiseFeedForward(nn.Module):
    """前馈神经网络"""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class PositionalEncoding(nn.Module):
    """正弦位置编码"""
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        
        # 创建位置编码矩阵
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # 计算div_term
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * 
            (-math.log(10000.0) / d_model)
        )
        
        # 偶数维度用sin，奇数维度用cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 添加batch维度并注册为buffer（不作为模型参数）
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class EncoderLayer(nn.Module):
    """编码器层"""
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # Self-Attention子层
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed Forward子层
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        
        return x


class DecoderLayer(nn.Module):
    """解码器层"""
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.masked_self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        # Masked Self-Attention
        attn_output, _ = self.masked_self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Cross-Attention（编码器-解码器注意力）
        attn_output, _ = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(attn_output))
        
        # Feed Forward
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        
        return x


class Transformer(nn.Module):
    """完整Transformer模型"""
    def __init__(
        self, 
        src_vocab_size, 
        tgt_vocab_size, 
        d_model=512, 
        num_heads=8, 
        num_encoder_layers=6,
        num_decoder_layers=6,
        d_ff=2048,
        max_len=5000,
        dropout=0.1
    ):
        super().__init__()
        
        self.d_model = d_model
        
        # 嵌入层
        self.src_embedding = nn.Embedding(src_vocab_size, d_model)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model)
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        
        # 编码器堆叠
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_encoder_layers)
        ])
        
        # 解码器堆叠
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_decoder_layers)
        ])
        
        # 输出层
        self.output_layer = nn.Linear(d_model, tgt_vocab_size)
        
        # 初始化参数
        self._init_parameters()
        
    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def make_src_mask(self, src):
        """创建源序列padding mask"""
        # src: (batch_size, src_len)
        src_mask = (src == 0).unsqueeze(1).unsqueeze(2)
        # src_mask: (batch_size, 1, 1, src_len)
        return src_mask
    
    def make_tgt_mask(self, tgt):
        """创建目标序列mask（padding + look-ahead）"""
        # tgt: (batch_size, tgt_len)
        tgt_pad_mask = (tgt == 0).unsqueeze(1).unsqueeze(3)
        # tgt_pad_mask: (batch_size, 1, tgt_len, 1)
        
        tgt_len = tgt.size(1)
        look_ahead_mask = torch.triu(
            torch.ones(tgt_len, tgt_len), diagonal=1
        ).bool().to(tgt.device)
        # look_ahead_mask: (tgt_len, tgt_len)
        
        tgt_mask = tgt_pad_mask | look_ahead_mask
        # tgt_mask: (batch_size, 1, tgt_len, tgt_len)
        return tgt_mask
    
    def encode(self, src, src_mask=None):
        """编码器前向传播"""
        # 嵌入 + 位置编码
        x = self.src_embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        
        # 通过编码器层
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
            
        return x
    
    def decode(self, tgt, enc_output, src_mask=None, tgt_mask=None):
        """解码器前向传播"""
        # 嵌入 + 位置编码
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)
        
        # 通过解码器层
        for layer in self.decoder_layers:
            x = layer(x, enc_output, src_mask, tgt_mask)
            
        return x
    
    def forward(self, src, tgt):
        """完整前向传播"""
        src_mask = self.make_src_mask(src)
        tgt_mask = self.make_tgt_mask(tgt)
        
        enc_output = self.encode(src, src_mask)
        dec_output = self.decode(tgt, enc_output, src_mask, tgt_mask)
        
        output = self.output_layer(dec_output)
        return output
```

# 四、总结

| 组件                        | 核心功能                   | 关键公式/概念                                                                               |
| ----------------------------- | ---------------------------- | --------------------------------------------------------------------------------------------- |
| **Self-Attention**    | 计算序列中各位置间的关联度 | \$\$\\text{Attention}(Q,K,V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d\_k}}\\right)\$\$ |
| **Multi-Head**        | 多视角并行学习             | \$\$\$\$个独立的注意力头，Concat后投影                                                      |
| **Position Encoding** | 注入位置信息               | 正弦/余弦函数：\$\$PE\_{(pos,2i)}=\\sin\\left(\\frac{pos}{10000^{2i/d\_{model}}}\\right\$\$ |
| **Mask**              | 控制注意力范围             | Padding Mask + Look-ahead Mask                                                              |
| **FFN前馈神经网络**   | 逐位置非线性变换           | 两个线性层：\$\$\\text{FFN}(x) = \\max(0, xW\_1+b\_1)W\_2+b\_\$\$                           |
