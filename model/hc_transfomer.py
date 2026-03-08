import torch
import math
import torch.nn.init as init
import torch.nn.functional as F

from torch import nn
from transformers.activations import ACT2FN
from typing import Optional, Tuple, List, Union
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

# Module Config Class
class HcModuleConfig(PretrainedConfig):
    model_type = "hc_minimind"
    def __init__(
            self,
            dropout:float = 0.0,  # dropout概率
            bos_token_id:int = 1,  # <BOS> token id
            eos_token_id:int = 2,  # <EOS> token id
            hidden_act:str = 'silu',  # 激活函数？
            hidden_size:int = 512,  # 模型特征维度，也是词嵌入向量维度
            intermediate_size:int = None,  # 中间层维度？
            max_position_embeddings:int = 32768,  # PE最大维度？
            num_attention_heads:int = 8,  # 注意力头数（Query）
            num_hidden_layers:int = 8,  # Transformer层数
            num_key_value_heads:int = 2,  # GQA后的KV头数
            vocab_size:int = 6400,  # 词典大小
            rms_norm_eps:float = 1e-5,  # RMS标准化微小量调整
            rope_theta:int = 1000000.0,  # RoPE？？
            inference_rope_scaling:bool = False,  # RoPE推断外推？？
            flash_attn:bool = True,  # 是否使用flast-attention
            use_moe:bool = False,  # 是否使用MoE
            num_experts_per_tok:int = 2,  # 每个token路由至几个专家
            n_routed_exports:int = 4,  # 路由专家个数
            n_shared_experts:int = 1,  # 共享专家个数
            scoring_func:str = 'softmax', # 打分方式？？
            aux_loss_alpha:float = 0.1,  # aux损失-辅助损失的alpha参数？？
            seq_aux:bool = True,  # seq aux-是否在序列级别上计算辅助损失？？
            norm_topk_prob:bool = True,  # 标准化TopK个概率？？
            **kwargs
    ):
        super().__init__(**kwargs)
        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        self.rope_scaling = {
            "beta_fast": 4,
            "beta_slow": 1,
            "factor": 4,
            "original_max_position_embeddings": 2048,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        self.flash_attn = flash_attn
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok
        self.n_routed_experts = n_routed_exports
        self.n_shared_experts = n_shared_experts
        self.scoring_func = scoring_func
        self.aux_loss_alpha = aux_loss_alpha
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob


# Core Modules

# Attention Module
class HcAttention(nn.Module):
    def __init__(self, args:HcModuleConfig):
        super().__init__()
        # 如果设置了KV头数（使用GQA），则使用指定的KV头数；否则，默认为KV头数与多头注意力（Query）头数一致。
        self.num_key_value_heads = args.num_attention_heads if args.num_key_value_heads is None else args.num_key_value_heads
        # 校验维度配置，Query头数必须能被KV头数整除（Query头数是KV头数的M整数倍，对应M个Query共用一个KV对）
        assert self.num_attention_heads % self.num_key_value_heads == 0
        self.n_local_heads = args.num_attention_heads
        self.n_local_kv_heads = args.num_key_value_heads
        # n_rep表示，几个Query共用一对KV
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        # 每一个注意力头的输出维度为整体特征维度÷注意力头数：多个注意力头的输出concat后线性变换为一个整体的输出，维度为特征维度
        self.head_dim = args.hidden_size // args.num_attention_heads

        # 不使用bias：节省计算量、残差连接等模块可以提供近似特征平移的能力（RMSNorm没有平移能力）
        # Q权重矩阵，维度为：词嵌入维度×(注意力头数×单头注意力输出维度)
        self.q_proj = nn.Linear(args.hidden_size, args.num_attention_heads * self.head_dim, bias=False)
        # K权重矩阵，维度为：词嵌入维度×(KV头数×单头注意力输出维度)
        self.k_proj = nn.Linear(args.hidden_size, args.num_key_value_heads * self.head_dim, bias=False)
        # V权重矩阵，维度为：词嵌入维度×(KV头数×单头注意力输出维度)
        self.v_proj = nn.Linear(args.hidden_size, args.num_key_value_heads * self.head_dim, bias=False)
        # O权重矩阵，维度为：(注意力头数×单头注意力输出维度)×特征维度
        # 计算过程：Query数=头数，KV只是中间维度减少（多个Query共享同一组KV），每个Query都有一个输出，维度为head_dim，所以最终输出为头数×单头输出维度
        self.o_proj = nn.Linear(args.num_attention_heads * self.head_dim, args.hidden_size, bias=False)

        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        self.dropout = args.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and args.flash_attn


    def forward(
        self,
        x:torch.Tensor,
        position_embeddings:Tuple[torch.Tensor,torch.Tensor],
        past_key_value:Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache=False,
        attention_mask:Optional[torch.Tensor] = None
    ):
        # 输入维度为(BatchSize×序列长度×其他维度)，前两维必然是批次维度、序列维度
        bsz, seq_len, _ = x.shape
        # 输入经过QKV权重变换
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # 变换维度：将整体输出维度，拆分为Query头数或者KV头数+单头维度
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        
        # 位置编码
        cos, sin = position_embeddings
        xq, xk = apply_rotary_pos_emb(xq,xk,cos[:seq_len],sin[:seq_len])

        # kv_cache
        if past_key_value is not None:
            # 将当前计算的KV和之前的缓存Concat起来
            xk = torch.cat([past_key_value[0],xk],dim=1)
            xv = torch.cat([past_key_value[1],xv],dim=1)
        past_kv = (xk,xv) if use_cache else None

        # 将QKV的seq_len和heads维度转置
        """
            pytorch中，矩阵乘法（@，torch.matmul()）执行的是「批处理矩阵乘法」
            对于 A @ B：
            - A的最后两个维度：(..., m, n)
            - B的最后两个维度：(..., n, p)
            - 结果维度：(..., m, p)
            其余维度（...）叫做「批处理维度」，必须可以广播（自动维度扩展）：当两个张量形状不同时，系统会自动将较小的张量"拉伸"（复制数据）以匹配较大张量的形状，然后进行计算。
            广播：
            1. 从右向左对齐维度，即：
                A: [2,3,4,5]
                B: [  3,1,5]，即从最右侧对齐，维度较少的张量左侧空缺
            2. 每个维度上的维度大小，必须满足3个条件之1：
                - 维度相等
                - 其中一个维度为1
                - 其中一个维度缺失
            3. 缺失的维度视为1
            例子：
                - [3,1,4,5]
                  [  2,1,5] ==> 可以广播，(3<->1),(1<->2),(4<->1),(5->5)
                - [3,4,5]
                - [  3,6] ==> 不可以广播,(3<->1)OK,(4<->3)不满足
            矩阵乘法A@B的例子：
                - A[3,1,4,5]
                  B[1,2,5,6] ==> A@B[3,2,4,6]
            GQA的例子：
                - Q[2,8,10,64]
                - K[2,2,64,10] ==> 不可以广播，所以需要将K的第二维重复4次变成8
        """
        # 转置前：[batch, seq, heads, head_dim] x [batch, seq, kv_heads, head_dim]；由于@的特性，分批次的矩阵乘法在最后两维上处理，所以需要将seq维度放在heads维度之后，参与矩阵乘法运算；
        # 表示：对每个batch的每个头，将seq中每个token的qk相乘，计算相似度；而不是：每个batch的每个token，将heads中的每个头计算相似度
        # 转置后：[batch, heads, seq, head_dim] x [batch, kv_heads, seq, head_dim]
        # 相乘后（kv_heads需要复制/expand至于heads相同的维度，实现可广播）维度：[batch, heads, seq, seq]
        xq,xk,xv = (
            xq.transpose(1,2),
            repeat_kv(xk, self.n_rep).transpose(1,2),
            repeat_kv(xv, self.n_rep).transpose(1,2)
        )

        if self.flash and seq_len>1 and (attention_mask is None or torch.all(attention_mask==1)):
            # 如果使用flash-attention
            output = F.scaled_dot_product_attention(xq,xk,xv,dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        else:
            # 如果不使用flash-attention，则手动计算注意力
            # xq:[batch,heads,seq,head_dim], xk:[batch,kv_heads*n_rep,seq,head_dim]. xk的(-2,-1)维度转置后，与xq相乘，结果维度[batch,heads,seq,seq]，最后除以sqrt(head_dim)
            scores = (xq @ xk.transpose(-2,-1)) / math.sqrt(self.head_dim)
            # 使用上三角triu(triangle upper)函数获取"-inf"矩阵
            # diagonal=0表示包含对角线，diagonal=1表示上移一行，不包含对角线
            # 最后扩展维度，使之和q@k维度匹配
            scores = scores + torch.triu(
                torch.full((seq_len,seq_len), float("-inf"), device=scores.device),
                diagonal=1
            ).unsqueeze(0).unsqueeze(0)

            # 这里的attention_mask是什么作用？
            if attention_mask is not None:
                extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                extended_attention_mask = (1.0-extended_attention_mask) * -1e9
                scores = scores + extended_attention_mask

            # 在dim=-1，即在特征维度head_dim上做softmax
            # 先转化为float32计算softmax（避免溢出），再转换回float16
            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            # dropout，标准流程，引入噪声，提升泛化
            scores = self.attn_dropout(scores)
            # q@k，做因果掩码、softmax之后，再和v计算最终特征
            output = scores @ xv
        
        # 转置heads和seq维度，变为[batch,seq,heads,head_dim]，再reshape，变为[batch,seq,hidden]维度
        output = output.transpose(1,2).reshape(bsz, seq_len, -1)
        # 经过Wo输出层线性映射之后，再次dropout
        output = self.resid_dropout(self.o_proj(output))

        # 输出为特征、缓存的KV（历史KV concat 当前KV）
        return output, past_kv


class HcFeedForward(nn.Module):
    def __init__(self, config:HcModuleConfig):
        super.__init__()
        if config.intermediate_size is None:
            # 使用Llama的模型维度比例，8/3倍的hidden维度
            intermediate_size = int(config.hidden_size * 8 / 3)
            # 64维对齐，对intermediate_size线上取整到64的倍数
            config.intermediate_size = 64 * ((intermediate_size+64-1) // 64)
        # 门控线性映射[hidden_size, inter_size]
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        # 升维映射[hidden_size, inter_size]
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        # 降维映射[inter_size, hidden_size]
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_act, bias=False)
        self.dropout = nn.Dropout(config.dropout)
        # ACT2FN是一个激活函数字典，silu表示SigmoidLinearUnit
        self.act_fn = ACT2FN[config.hidden_act]
    
    def forward(self,x):
        return self.dropout(
            # 再经过降维映射至[batch,seq,hidden]维度
            self.down_proj(
                # 输入经过门控映射+激活后，再和升维后的特征相乘⊙（逐元素相乘），实现类似于特征筛选的能力
                self.act_fn(self.gate_proj(x)) * self.up_proj(x)
            )
        )


class HcMiniMindBlock(nn.Module):
    def __init__(self, layer_id:int, config:HcModuleConfig):
        super.__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.self_attn = HcAttention(config)

        self.layer_id = layer_id
        self.input_layernorm = HcRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = HcRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = HcFeedForward(config) if not config.use_moe else HcMoeFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        # 先保存输入值，作为残差连接与后续输出相加
        residual = hidden_states
        # 1. 输入先经过Norm
        # 2. Q、K增加位置编码信息
        # 3. Q、K、V计算Attn输出
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        # 4. Attn输出与输入相加，残差连接
        hidden_states += residual

        # 相加后的特征，输入FFN
        # 保存特征，作为残差连接与后续输出相加
        # 1. 输入先经过Norm
        # 2. 门控映射+激活，与升维后的特征逐元素相乘
        # 3. 经过降维映射输出结果
        # 4. 与FFN的输入相加，残差连接
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))

        # 返回为当前层的输出，以及历史KV缓存
        return hidden_states, present_key_value


class HcMiniMindModel(nn.Module):
    def __init__(self, config:HcModuleConfig):
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([
            HcMiniMindBlock(l,config) for l in range(self.num_hidden_layers)
        ])
        # ？
        self.norm = HcRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # 预计算位置编码的旋转量，使用了YaRN外推
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=config.hidden_size // config.num_attention_heads,
            end=config.max_position_embeddings,
            rope_base=config.rope_theta,
            rope_scaling=config.rope_scaling
        )

        self.register_buffer("freqs_cos",freqs_cos,persistent=False)
        self.register_buffer("freqs_sin",freqs_sin,persistent=False)

    def forward(
            self,
            input_ids:Optional[torch.Tensor] = None,
            attention_mask:Optional[torch.Tensor] = None,
            past_key_values:Optional[List[Tuple[torch.Tensor,torch.Tensor]]] = None,
            use_cache:bool = False,
            **kwargs
        ):

        # 输入为token对应的tokenid，[batch, seq]
        batch_size, seq_len = input_ids.shape
        # ?
        if hasattr(past_key_values,'layers'): past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        # ?
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0

        # 先经过Embedding获取词嵌入向量，再dropout，作为最初的特征
        hidden_states = self.dropout(self.embed_tokens(input_ids))

        position_embeddings = (
            self.freqs_cos[start_pos:start_pos+seq_len],
            self.freqs_sin[start_pos:start_pos+seq_len]
        )

        presents = []
        for layer_idx, (layer, past_key_value) in enumerate(zip(self.layers, past_key_values)):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)

        hidden_states = self.norm(hidden_states)

        aux_loss = sum(
            layer.mlp.aux_loss
            for layer in self.layers
            if isinstance(layer.mlp, HcMoeFeedForward)
        )

        return hidden_states, presents, aux_loss


class HcMoEGate(nn.Module):
    def __init__(self,config:HcModuleConfig):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts

        self.scoring_func = config.scoring_func
        self.alpha = config.aux_loss_alpha
        self.seq_aux = config.seq_aux

        self.norm_topk_prob = config.norm_topk_prob
        self.gating_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        hidden_states = hidden_states.view(-1,h)
        logits = F.linear(hidden_states, self.weight, None)
        if self.scoring_func == 'softmax':
            scores = logits.softmax(dim=-1)
        else:
            raise NotImplementedError(f'insupported scoring function for MoE gating: {self.scoring_func}')
        
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)

        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1,keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        if self.training and self.alpha > 0.0:
            scores_for_aux = scores
            aux_topk = self.top_k
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)
            if self.seq_aux:
                scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
                ce = torch.zeros(bsz, self.n_routed_experts, device=hidden_states.device)
                ce.scatter_add_(1, topk_idx_for_aux_loss, torch.ones(bsz, seq_len*aux_topk, device=hidden_states.device))\
                    .div_(seq_len * aux_topk/self.n_routed_experts)
                aux_loss = (ce * scores_for_seq_aux.mean(dim=-1)).sum(dim=1).mean() * self.alpha
            else:
                mask_ce = F.one_hot(topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts)
                ce = mask_ce.float().mean(0)
                Pi = scores_for_aux.mean(0)
                fi = ce * self.n_routed_experts
                aux_loss = (Pi*fi).sum() * self.alpha
        else:
            aux_loss = scores.new_zeros(1).squeeze()

        return topk_idx, topk_weight, aux_loss


class HcMoeFeedForward(nn.Module):
    pass


def apply_rotary_pos_emb(q,k,cos,sin,position_ids=None,unsqueeze_dim=1):
    # 将旋转矩阵R_theta与x的乘积，转换为两个向量m1、m2分别和cos(theta)、sin(theta)乘积的和
    # 其中（以二维矩阵为例），m1=[x1,x2]，m2=[-x2,x1]
    def rotate_half(x):
        # 此处，构建一个类似于[-x2,x1]的矩阵，将后半部分取负后，与前半部分置换位置
        return torch.cat((-x[..., x.shape[-1]//2:],x[..., :x.shape[-1]//2]),dim=-1)
    
    # 入参cos、sin的维度为[seq,head_dim]，第i行表示第i个token在head_dim所有维度上的cos、sin值
    # q、k的维度为[batch,seq,heads,head_dim]，cos、sin扩展维度后变为[seq,1,head_dim]
    # 可以与q、k的维度对齐，变为[1,seq,1,head_dim]，再和q、k逐元素相乘
    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))

    return q_embed, k_embed


def precompute_freqs_cis(dim:int, end:int=int(32*1024), rope_base:float=1e6, rope_scaling:Optional[dict]=None):
    # d维特征分为两组，每一对特征作为二维向量进行旋转；共d//2对
    freqs = 1.0 / (rope_base ** (torch.arange(0,dim,2)[:(dim//2)].float()/dim))
    if rope_scaling is not None:
        orig_max, factor, beta_fast, beta_slow = (
            # 原始上下文长度L
            rope_scaling.get("original_max_position_embeddings",2048),
            # 缩放系数s=L'/L
            rope_scaling.get("factor",4),
            # YaRN中的NTK-by-parts实现，分段决定是否缩放旋转角度
            rope_scaling.get("beta_fast",4.0),
            rope_scaling.get("beta_slow",1.0)
        )
        # 当序列长度大于原始上下位长度L时进行缩放
        if end / orig_max > 1.0:
            # 在0～dim//2-1中，找到第一个波长𝝺>L的维度，否则返回dim//2
            corr_dim = next((i for i in range(dim//2) if 2*math.pi/freqs[i]>orig_max), dim//2)
            # 创建一个dim//2维的一维向量，值从0～1
            power = torch.arange(0, dim//2, device=freqs.device).float() / max(dim//2-1,1)
            # 创建一个从𝝱_slow～𝝱_fast的dim//2维向量
            beta = beta_slow + (beta_fast-beta_slow) * power
            # 如果在corr_dim之内（波长𝝺<=L）时，使用(β·α - β + 1)/(β·α)缩放，否则使用1/α缩放
            scale = torch.where(torch.arange(dim//2,device=freqs.device) < corr_dim, (beta*factor-beta+1)/(beta*factor), 1.0/factor)
            # 缩放系数×原始频率
            freqs = freqs * scale
    
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)
    return freqs_cos, freqs_sin


def repeat_kv(x:torch.Tensor, n_rep:int) -> torch.Tensor:
    """将线性映射后的KV矩阵复制多份，在维度上对齐，实现GQA"""
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        # Tensor的expand方法，通过修改张量的元数据metadata来实现扩展，实际上没有复制数据（共享内存，和repeat不同，repeat实际上复制了数据），可以实现节省内粗的效果。
        # 1. 新增维度；2. 扩展；3. reshape至目标尺寸
        # expand底层原理，通过改变矩阵的metadata中步长stride参数来实现，设某个维度的stride=0
        # x:[batch,seq,kv_heads,head_dim] --> [batch,seq,kv_heads,n_rep,head_dim] --> [batch,seq,kv_heads*n_rep,head_dim]
        x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim)
    )


class HcRMSNorm(nn.Module):
    def __init__(self, dim:int, eps:float=1e-6):
        self.eps = eps
        # 初始化为全1
        self.weight = nn.Parameter(torch.ones(dim))
    
    def _norm(self,x:torch.Tensor):
        # rsqrt(x) = 1/sqrt(x)，比直接计算1/sqrt(x)数值更稳定
        # x.pow(2): [a1,a2,a3] → [a1^2,a2^2,a3^2]
        # keepdim之后，结果shape为[1]，否则为scalar，没有维度，便于维度广播
        return x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.eps)

    def forward(self,x):
        return self.weight * self._norm(x.float()).type_as(x)



# if __name__ == '__main__':
#     print('hello.')