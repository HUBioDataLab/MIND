from typing import NamedTuple

import torch
# import admin_torch  # Temporarily disabled

from torch import nn

# Simple replacement for as_module
def as_module(num_layers):
    """Simple replacement for as_module"""
    if num_layers == 0:
        return nn.Identity()
    else:
        return nn.Sequential(*[nn.Identity() for _ in range(num_layers)])
from torch.nn import functional as F
from torch_geometric.utils import unbatch_edge_index

from esa.utils.norm_layers import BN, LN
from esa.mha_flash_varlen import SABFlashVarlen, PMAFlashVarlen
from esa.mlp_utils import SmallMLP, GatedMLPMulti


SUPPORTED_ATTENTION_BACKEND = "flash_varlen"


class PackedLayout(NamedTuple):
    """Row layout of packed ESA input: ``X`` is ``[T, D]`` and graph g owns rows
    ``cu_seqlens[g]:cu_seqlens[g + 1]``. Rows keep the node order of ``batch_mapping``
    and ``edge_index``. Carried in the ``adj_mask`` slot of the layer tuple, which
    nothing reads on the flash_varlen path."""

    cu_seqlens: torch.Tensor  # int32, [num_graphs + 1]
    max_seqlen: int
    num_graphs: int


def require_flash_varlen(xformers_or_torch_attn):
    """The torch and xformers attention backends were removed; only flash_varlen is supported."""
    if xformers_or_torch_attn != SUPPORTED_ATTENTION_BACKEND:
        raise ValueError(
            f"xformers_or_torch_attn={xformers_or_torch_attn!r} is not supported: the torch and "
            f"xformers attention backends were removed, set xformers_or_torch_attn: "
            f"{SUPPORTED_ATTENTION_BACKEND}"
        )


def compute_distance_bias(pos, batch_mapping, max_items, distance_scale=1.0, distance_cutoff=10.0, *, device, use_bfloat16=True):
    """
    Compute distance-based attention bias using inverse scale.
    Far atoms get more negative bias (less attention).

    Args:
        pos: [num_nodes, 3] atom positions
        batch_mapping: [num_nodes] batch indices
        max_items: maximum nodes per batch
        distance_scale: scaling factor for distance bias (higher = stronger distance penalty)
        distance_cutoff: distances beyond this are clamped (Angstroms)
        device: device to compute on (required keyword; no default device)
        use_bfloat16: whether to use bfloat16 for bias
    
    Returns:
        distance_bias: [batch_size, 1, max_items, max_items] bias matrix
                      Negative values for far atoms (less attention)
    """
    if pos is None:
        return None
    
    batch_size = batch_mapping.max().item() + 1
    dtype = torch.bfloat16 if use_bfloat16 else torch.float32
    distance_bias = torch.full(
        (batch_size, 1, max_items, max_items),
        fill_value=-99999,  # Very negative for padding
        device=device,
        dtype=dtype,
        requires_grad=False
    )
    
    # Compute pairwise distances for each graph in batch
    for b in range(batch_size):
        batch_mask = batch_mapping == b
        batch_pos = pos[batch_mask]  # [N_b, 3]
        N_b = batch_pos.shape[0]
        
        if N_b == 0:
            continue
            
        # Compute pairwise distances: [N_b, N_b]
        pos_diff = batch_pos.unsqueeze(0) - batch_pos.unsqueeze(1)  # [N_b, N_b, 3]
        distances = torch.norm(pos_diff, dim=2)  # [N_b, N_b]
        
        # Clamp distances to cutoff
        distances = torch.clamp(distances, max=distance_cutoff)
        
        # Inverse scale: bias = -distance_scale * distance
        # Far atoms get more negative bias (less attention)
        bias = -distance_scale * distances
        
        # Place in the bias matrix
        distance_bias[b, 0, :N_b, :N_b] = bias
    
    return distance_bias


def get_adj_mask_from_edge_index_node(
    edge_index, batch_size, max_items, batch_mapping, *, device, use_bfloat16=True
):
    # Additive float mask: 0 where attention is allowed, -99999 where it is not.
    empty_mask_fill_value = -99999
    mask_dtype = torch.bfloat16 if use_bfloat16 else torch.float32
    edge_mask_fill_value = 0

    # FIXED: Removed incorrect manual reindexing and premature check
    # unbatch_edge_index (line 65) handles per-graph reindexing correctly
    # The check was too early - it ran BEFORE unbatch_edge_index could fix the indices!

    adj_mask = torch.full(
        size=(batch_size, max_items, max_items),
        fill_value=empty_mask_fill_value,
        device=device,
        dtype=mask_dtype,
        requires_grad=False,
    )

    edge_index_unbatched = unbatch_edge_index(edge_index, batch_mapping)
    edge_batch_non_cumulative = torch.cat(edge_index_unbatched, dim=1)

    edge_batch_mapping = batch_mapping.index_select(0, edge_index[0, :])

    adj_mask[
        edge_batch_mapping, edge_batch_non_cumulative[0, :], edge_batch_non_cumulative[1, :]
    ] = edge_mask_fill_value

    adj_mask = adj_mask.unsqueeze(1)
    return adj_mask


def create_edge_adjacency_mask(edge_index, num_edges):
    # Get all the nodes in the edge index (source and target separately for undirected graphs)
    source_nodes = edge_index[0]
    target_nodes = edge_index[1]

    # Create expanded versions of the source and target node tensors
    expanded_source_nodes = source_nodes.unsqueeze(1).expand(-1, num_edges)
    expanded_target_nodes = target_nodes.unsqueeze(1).expand(-1, num_edges)

    # Create the adjacency mask where an edge is adjacent if either node matches either node of other edges
    source_adjacency = expanded_source_nodes == expanded_source_nodes.t()
    target_adjacency = expanded_target_nodes == expanded_target_nodes.t()
    cross_adjacency = (expanded_source_nodes == expanded_target_nodes.t()) | (
        expanded_target_nodes == expanded_source_nodes.t()
    )

    adjacency_mask = source_adjacency | target_adjacency | cross_adjacency

    # Mask out self-adjacency by setting the diagonal to False
    adjacency_mask.fill_diagonal_(0)  # We use "0" here to indicate False in PyTorch boolean context

    return adjacency_mask


def get_first_unique_index(t):
    # This is taken from Stack Overflow :)
    unique, idx, counts = torch.unique(t, sorted=True, return_inverse=True, return_counts=True)
    _, ind_sorted = torch.sort(idx, stable=True)
    cum_sum = counts.cumsum(0)

    zero = torch.zeros(1, dtype=cum_sum.dtype, device=cum_sum.device)
    cum_sum = torch.cat((zero, cum_sum[:-1]))
    first_indicies = ind_sorted[cum_sum]

    return first_indicies


def generate_consecutive_tensor(input_tensor, final):
    # Calculate the length of each segment
    lengths = input_tensor[1:] - input_tensor[:-1]

    # Append the final length
    lengths = torch.cat((lengths, (final - input_tensor[-1]).reshape(1)))

    # Create ranges for each segment
    ranges = [torch.arange(0, length, device=input_tensor.device) for length in lengths]

    # Concatenate all ranges into a single tensor
    result = torch.cat(ranges)

    return result

# This is needed if the standard "nonzero" method from PyTorch fails
# This alternative is slower but allows bypassing the problem until 64-bit
# support is available
def nonzero_chunked(ten, num_chunks):
    # This is taken from this pull request
    # https://github.com/facebookresearch/segment-anything/pull/569/files
    b, w_h = ten.shape
    total_elements = b * w_h

    # Maximum allowable elements in one chunk - as torch is using 32 bit integers for this function
    max_elements_per_chunk = 2**31 - 1

    # Calculate the number of chunks needed
    if total_elements % max_elements_per_chunk != 0:
        num_chunks += 1

    # Calculate the actual chunk size
    chunk_size = b // num_chunks
    if b % num_chunks != 0:
        chunk_size += 1

    # List to store the results from each chunk
    all_indices = []

    # Loop through the diff tensor in chunks
    for i in range(num_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, b)
        chunk = ten[start:end, :]

        # Get non-zero indices for the current chunk
        indices = chunk.nonzero()

        # Adjust the row indices to the original tensor
        indices[:, 0] += start

        all_indices.append(indices)

    # Concatenate all the results
    change_indices = torch.cat(all_indices, dim=0)

    return change_indices


def get_adj_mask_from_edge_index_edge(
    edge_index,
    batch_size,
    max_items,
    batch_mapping,
    *,
    device,
    use_bfloat16=True,
):
    # Additive float mask: 0 where attention is allowed, -99999 where it is not.
    empty_mask_fill_value = -99999
    mask_dtype = torch.bfloat16 if use_bfloat16 else torch.float32
    edge_mask_fill_value = 0

    adj_mask = torch.full(
        size=(batch_size, max_items, max_items),
        fill_value=empty_mask_fill_value,
        device=device,
        dtype=mask_dtype,
        requires_grad=False,
    )

    edge_batch_mapping = batch_mapping.index_select(0, edge_index[0, :])

    edge_adj_matrix = create_edge_adjacency_mask(edge_index, edge_index.shape[1])

    edge_batch_index_to_original_index = generate_consecutive_tensor(
        get_first_unique_index(edge_batch_mapping), edge_batch_mapping.shape[0]
    )

    try:
        eam_nonzero = edge_adj_matrix.nonzero()
    except:
        # Adjust chunk size as desired
        eam_nonzero = nonzero_chunked(edge_adj_matrix, 3)

    adj_mask[
        edge_batch_mapping.index_select(0, eam_nonzero[:, 0]),
        edge_batch_index_to_original_index.index_select(0, eam_nonzero[:, 0]),
        edge_batch_index_to_original_index.index_select(0, eam_nonzero[:, 1]),
    ] = edge_mask_fill_value

    adj_mask = adj_mask.unsqueeze(1)
    return adj_mask


class SABComplete(nn.Module):
    def __init__(
        self,
        dim_in,
        dim_out,
        num_heads,
        dropout,
        idx,
        norm_type,
        use_mlp=False,
        mlp_hidden_size=64,
        mlp_type="standard",
        node_or_edge="edge",
        xformers_or_torch_attn="flash_varlen",
        residual_dropout=0,
        set_max_items=0,
        use_bfloat16=True,
        num_mlp_layers=3,
        pre_or_post="pre",
        num_layers_for_residual=0,
        use_mlp_ln=False,
        mlp_dropout=0,
        # Equivariant features (layer-wise integration)
        use_equivariant=False,
        equivariant_lmax=2,
        equivariant_num_features=16,
        equivariant_fusion_method="add",
        equivariant_cross_connection=True,
    ):
        super(SABComplete, self).__init__()
        require_flash_varlen(xformers_or_torch_attn)

        self.dim_in = dim_in
        self.dim_out = dim_out
        self.num_heads = num_heads
        self.use_mlp = use_mlp
        self.idx = idx
        self.mlp_hidden_size = mlp_hidden_size
        self.node_or_edge = node_or_edge
        self.xformers_or_torch_attn = xformers_or_torch_attn
        self.residual_dropout = residual_dropout
        self.set_max_items = set_max_items
        self.use_bfloat16 = use_bfloat16
        self.num_mlp_layers = num_mlp_layers
        self.pre_or_post = pre_or_post
        self.use_equivariant = use_equivariant
        self.equivariant_requested = bool(use_equivariant)
        self.equivariant_effective = False

        if self.pre_or_post == "post":
            self.residual_attn = as_module(num_layers_for_residual)
            self.residual_mlp = as_module(num_layers_for_residual)

        if dim_in != dim_out:
            self.proj_1 = nn.Linear(dim_in, dim_out)
    
        # Choose attention implementation based on equivariant features and xformers_or_torch_attn
        if self.use_equivariant:
            try:
                from esa.equivariant_sab import EquivariantSAB, NEQUIP_AVAILABLE
                if not NEQUIP_AVAILABLE:
                    raise RuntimeError(
                        "use_equivariant_features=true requires working "
                        "NequIP and e3nn installations; silent invariant "
                        "fallback is disabled"
                    )
                self.sab = EquivariantSAB(
                    dim_in=dim_in,
                    dim_out=dim_out,
                    num_heads=num_heads,
                    dropout=dropout,
                    xformers_or_torch_attn=xformers_or_torch_attn,
                    use_equivariant=True,
                    equivariant_lmax=equivariant_lmax,
                    equivariant_num_features=equivariant_num_features,
                    fusion_method=equivariant_fusion_method,
                    cross_connection=equivariant_cross_connection,
                )
                self.equivariant_effective = bool(self.sab.use_equivariant)
                print(f"✅ EquivariantSAB effective for layer {idx}")
            except ImportError as e:
                raise RuntimeError(
                    "use_equivariant_features=true requires working NequIP "
                    "and e3nn installations"
                ) from e
        else:
            # Standard attention (no equivariant features)
            self.equivariant_effective = False
            self.sab = SABFlashVarlen(dim_in, dim_out, num_heads, dropout)

        if self.idx != 2:
            bn_dim = self.set_max_items
        else:
            bn_dim = 32

        if norm_type == "LN":
            if self.pre_or_post == "post":
                if self.idx != 2:
                    self.norm = LN(dim_out, num_elements=self.set_max_items)
                else:
                    self.norm = LN(dim_out)
            else:
                if self.idx != 2:
                    self.norm = LN(dim_in, num_elements=self.set_max_items)
                else:
                    self.norm = LN(dim_in)
                    
        elif norm_type == "BN":
            self.norm = BN(bn_dim)

        self.mlp_type = mlp_type

        if self.use_mlp:
            if self.mlp_type == "standard":
                self.mlp = SmallMLP(
                    in_dim=dim_out,
                    out_dim=dim_out,
                    inter_dim=mlp_hidden_size,
                    dropout_p=mlp_dropout,
                    num_layers=num_mlp_layers,
                    use_ln=use_mlp_ln,
                )
            
            elif self.mlp_type == "gated_mlp":
                self.mlp = GatedMLPMulti(
                    in_dim=dim_out,
                    out_dim=dim_out,
                    inter_dim=mlp_hidden_size,
                    dropout_p=mlp_dropout,
                    num_layers=num_mlp_layers,
                    use_ln=use_mlp_ln,
                )

        if norm_type == "LN":
            if self.idx != 2:
                self.norm_mlp = LN(dim_out, num_elements=self.set_max_items)
            else:
                self.norm_mlp = LN(dim_out)
                
        elif norm_type == "BN":
            self.norm_mlp = BN(bn_dim)


    def forward(self, inp):
        # inp can be tuple of (X, edge_index, batch_mapping, max_items, adj_mask)
        # or tuple with additional geometric info: (X, edge_index, batch_mapping, max_items, adj_mask, pos, edge_vectors)
        if len(inp) >= 7:
            X, edge_index, batch_mapping, max_items, adj_mask, pos, edge_vectors = inp[:7]
        else:
            X, edge_index, batch_mapping, max_items, adj_mask = inp[:5]
            pos = None
            edge_vectors = None

        layout = adj_mask if isinstance(adj_mask, PackedLayout) else None
        if (layout is not None) != (X.dim() == 2):
            raise ValueError(
                "packed rows need X shaped [T, D] together with a PackedLayout; "
                f"got X.dim()={X.dim()} and layout={'set' if layout is not None else 'missing'}"
            )
        if layout is not None and not isinstance(self.sab, SABFlashVarlen):
            raise ValueError("packed rows are not supported by the equivariant branch")

        if self.pre_or_post == "pre":
            X = self.norm(X)

        if layout is not None:
            # Packed rows: no padding to remove, nothing to scatter back.
            if self.idx == 1:
                out_attn = self.sab.forward_graph_packed(
                    X,
                    edge_index=edge_index,
                    batch_mapping=batch_mapping,
                )
            else:
                out_attn = self.sab.forward_packed(X, layout.cu_seqlens, layout.max_seqlen)
        # Extract sequence lengths for flash_varlen (optional feature)
        elif isinstance(self.sab, SABFlashVarlen):
            # For flash_varlen: compute actual sequence lengths from batch_mapping
            # batch_mapping: [total_nodes] where each value is the batch index
            # We need to count how many nodes each batch has
            batch_size = X.size(0)
            # Count nodes per batch using bincount
            counts = torch.bincount(batch_mapping, minlength=batch_size)
            seq_lens = counts.to(torch.int32)
            
            if self.idx == 1:
                # M layers are the graph-local message-passing stages. The
                # sparse path respects physical edges plus the directed
                # query->own-backbone owner relation without materializing a
                # padded [B,N,N] mask.
                out_attn = self.sab.forward_graph(
                    X,
                    edge_index=edge_index,
                    batch_mapping=batch_mapping,
                )
            else:
                # S layers deliberately remain global within each molecule.
                # By this point M has attached each geometry-free query to its
                # own residue/nucleotide context.
                out_attn = self.sab(X, seq_lens=seq_lens, adj_mask=None)
        else:
            # EquivariantSAB (the only other layer kind): pass geometric information
            # Compute edge_vectors if not provided
            if edge_vectors is None and pos is not None and edge_index is not None:
                # Convert pos to sparse if needed
                if pos.dim() == 2 and pos.size(0) == batch_mapping.size(0):
                    # pos is already sparse [total_nodes, 3]
                    edge_src, edge_dst = edge_index[0], edge_index[1]
                    edge_vectors = pos[edge_dst] - pos[edge_src]  # [E, 3]
                else:
                    # pos might be dense, need to convert
                    edge_vectors = None
            
            # Call EquivariantSAB with geometric information
            out_attn = self.sab(
                X, 
                adj_mask=adj_mask,
                edge_index=edge_index,
                edge_vectors=edge_vectors,
                pos=pos,
                batch_mapping=batch_mapping,
            )

        if out_attn.shape[-1] != X.shape[-1]:
            X = self.proj_1(X)

        if self.pre_or_post == "pre":
            out = X + out_attn
        
        if self.pre_or_post == "post":
            out = self.residual_attn(X, out_attn)
            out = self.norm(out)

        if self.use_mlp:
            if self.pre_or_post == "pre":
                out_mlp = self.norm_mlp(out)
                out_mlp = self.mlp(out_mlp)
                if out.shape[-1] == out_mlp.shape[-1]:
                    out = out_mlp + out

            if self.pre_or_post == "post":
                out_mlp = self.mlp(out)
                if out.shape[-1] == out_mlp.shape[-1]:
                    out = self.residual_mlp(out, out_mlp)
                out = self.norm_mlp(out)

        if self.residual_dropout > 0:
            out = F.dropout(out, p=self.residual_dropout)

        return out, edge_index, batch_mapping, max_items, adj_mask


class PMAComplete(nn.Module):
    def __init__(
        self,
        dim_hidden,
        num_heads,
        num_outputs,
        norm_type,
        dropout=0,
        use_mlp=False,
        mlp_hidden_size=64,
        mlp_type="standard",
        xformers_or_torch_attn="flash_varlen",
        set_max_items=0,
        use_bfloat16=True,
        num_mlp_layers=3,
        pre_or_post="pre",
        num_layers_for_residual=0,
        residual_dropout=0,
        use_mlp_ln=False,
        mlp_dropout=0,
    ):
        super(PMAComplete, self).__init__()
        require_flash_varlen(xformers_or_torch_attn)

        self.use_mlp = use_mlp
        self.mlp_hidden_size = mlp_hidden_size
        self.num_heads = num_heads
        self.xformers_or_torch_attn = xformers_or_torch_attn
        self.set_max_items = set_max_items
        self.use_bfloat16 = use_bfloat16
        self.residual_dropout = residual_dropout
        self.num_mlp_layers = num_mlp_layers
        self.pre_or_post = pre_or_post

        if self.pre_or_post == "post":
            self.residual_attn = as_module(num_layers_for_residual)
            self.residual_mlp = as_module(num_layers_for_residual)

        self.pma = PMAFlashVarlen(dim_hidden, num_heads, num_outputs, dropout)

        if norm_type == "LN":
            self.norm = LN(dim_hidden)
        elif norm_type == "BN":
            self.norm = BN(self.set_max_items)

        self.mlp_type = mlp_type

        if self.use_mlp:
            if self.mlp_type == "standard":
                self.mlp = SmallMLP(
                    in_dim=dim_hidden,
                    out_dim=dim_hidden,
                    inter_dim=mlp_hidden_size,
                    dropout_p=mlp_dropout,
                    num_layers=num_mlp_layers,
                    use_ln=use_mlp_ln,
                )

            elif self.mlp_type == "gated_mlp":
                self.mlp = GatedMLPMulti(
                    in_dim=dim_hidden,
                    out_dim=dim_hidden,
                    inter_dim=mlp_hidden_size,
                    dropout_p=mlp_dropout,
                    num_layers=num_mlp_layers,
                    use_ln=use_mlp_ln,
                )

        if norm_type == "LN":
            self.norm_mlp = LN(dim_hidden)
        elif norm_type == "BN":
            self.norm_mlp = BN(32)


    def forward(self, inp):
        # Handle both old format (5 values) and new format (7 values with pos, edge_vectors)
        if len(inp) == 7:
            X, edge_index, batch_mapping, max_items, adj_mask, pos, edge_vectors = inp
        else:
            X, edge_index, batch_mapping, max_items, adj_mask = inp
            pos, edge_vectors = None, None

        if X.dim() != 3:
            raise ValueError("PMA pooling needs the padded [B, N, D] layout; ESA pads once before it")
        if self.pre_or_post == "pre":
            X = self.norm(X)

        batch_size = X.size(0)
        # ⚠️ CRITICAL: Compute actual sequence lengths from batch_mapping
        counts = torch.bincount(batch_mapping, minlength=batch_size)
        seq_lens = counts.to(torch.int32)
        out_attn = self.pma(X, seq_lens=seq_lens)

        if self.pre_or_post == "pre" and out_attn.shape[-2] == X.shape[-2]:
            out = X + out_attn
        
        elif self.pre_or_post == "post" and out_attn.shape[-2] == X.shape[-2]:
            out = self.residual_attn(X, out_attn)
            out = self.norm(out)
        
        else:
            out = out_attn

        if self.use_mlp:
            if self.pre_or_post == "pre":
                out_mlp = self.norm_mlp(out)
                out_mlp = self.mlp(out_mlp)
                if out.shape[-2] == out_mlp.shape[-2]:
                    out = out_mlp + out

            if self.pre_or_post == "post":
                out_mlp = self.mlp(out)
                if out.shape[-2] == out_mlp.shape[-2]:
                    out = self.residual_mlp(out, out_mlp)
                out = self.norm_mlp(out)

        if self.residual_dropout > 0:
            out = F.dropout(out, p=self.residual_dropout)

        return out, edge_index, batch_mapping, max_items, adj_mask


class ESA(nn.Module):
    def __init__(
        self,
        num_outputs,
        dim_output,
        dim_hidden,
        num_heads,
        layer_types,
        node_or_edge="edge",
        xformers_or_torch_attn="flash_varlen",
        pre_or_post="pre",
        norm_type="LN",
        sab_dropout=0.0,
        mab_dropout=0.0,
        pma_dropout=0.0,
        residual_dropout=0.0,
        pma_residual_dropout=0.0,
        use_mlps=False,
        mlp_hidden_size=64,
        num_mlp_layers=2,
        mlp_type="gated_mlp",
        mlp_dropout=0.0,
        use_mlp_ln=False,
        set_max_items=0,
        use_bfloat16=True,
        # Equivariant features (layer-wise integration)
        use_equivariant=False,
        equivariant_lmax=2,
        equivariant_num_features=16,
        equivariant_fusion_method="add",
        equivariant_cross_connection=True,
    ):
        super(ESA, self).__init__()
        require_flash_varlen(xformers_or_torch_attn)

        assert len(layer_types) == len(dim_hidden) and len(layer_types) == len(num_heads)
        unknown_layers = sorted(set(layer_types) - {"M", "S", "P"})
        if unknown_layers:
            raise ValueError(f"unknown ESA layer type(s) {unknown_layers}; expected 'M', 'S' or 'P'")
        if "P" in layer_types and "M" in layer_types[layer_types.index("P"):]:
            raise ValueError(f"layer_types {list(layer_types)}: an 'M' layer after 'P' would not be built")

        self.dim_hidden = dim_hidden
        self.num_heads = num_heads
        self.layer_types = layer_types
        self.node_or_edge = node_or_edge
        self.xformers_or_torch_attn = xformers_or_torch_attn
        self.pre_or_post = pre_or_post
        self.norm_type = norm_type
        self.sab_dropout = sab_dropout
        self.mab_dropout = mab_dropout
        self.pma_dropout = pma_dropout
        self.residual_dropout = residual_dropout
        self.pma_residual_dropout = pma_residual_dropout
        self.use_mlps = use_mlps
        self.mlp_hidden_size = mlp_hidden_size
        self.num_mlp_layers = num_mlp_layers
        self.mlp_type = mlp_type
        self.mlp_dropout = mlp_dropout
        self.use_mlp_ln = use_mlp_ln
        self.set_max_items = set_max_items
        self.use_bfloat16 = use_bfloat16
        self.use_equivariant = use_equivariant
        self.equivariant_lmax = equivariant_lmax
        self.equivariant_num_features = equivariant_num_features
        self.equivariant_fusion_method = equivariant_fusion_method
        self.equivariant_cross_connection = equivariant_cross_connection
        
        # Distance-based attention bias config (optional)
        self.use_distance_bias = False
        self.distance_bias_scale = 1.0
        self.distance_bias_cutoff = 10.0
        
        layer_tracker = 0

        self.encoder = []

        pma_encountered = False
        dim_pma = -1

        has_pma = "P" in self.layer_types

        for lt in self.layer_types:
            layer_in_dim = dim_hidden[layer_tracker]
            layer_num_heads = num_heads[layer_tracker]
            if lt != "P":
                if has_pma:
                    layer_out_dim = dim_hidden[layer_tracker + 1]
                else:
                    layer_out_dim = dim_hidden[layer_tracker]
            else:
                layer_out_dim = -1

            if lt == "S" and not pma_encountered:
                self.encoder.append(
                    SABComplete(
                        layer_in_dim,
                        layer_out_dim,
                        layer_num_heads,
                        idx=0,
                        dropout=sab_dropout,
                        node_or_edge=node_or_edge,
                        xformers_or_torch_attn=xformers_or_torch_attn,
                        pre_or_post=pre_or_post,
                        residual_dropout=residual_dropout,
                        use_mlp=use_mlps,
                        mlp_hidden_size=mlp_hidden_size,
                        mlp_dropout=mlp_dropout,
                        num_mlp_layers=num_mlp_layers,
                        use_mlp_ln=use_mlp_ln,
                        norm_type=norm_type,
                        mlp_type=mlp_type,
                        set_max_items=set_max_items,
                        use_bfloat16=use_bfloat16,
                        num_layers_for_residual=len(dim_hidden) * 2,
                        use_equivariant=use_equivariant,
                        equivariant_lmax=equivariant_lmax,
                        equivariant_num_features=equivariant_num_features,
                        equivariant_fusion_method=equivariant_fusion_method,
                        equivariant_cross_connection=equivariant_cross_connection,
                    )
                )
                
                print(f"Added encoder SAB ({layer_in_dim}, {layer_out_dim}, {layer_num_heads})")

            if lt == "M" and not pma_encountered:
                self.encoder.append(
                    SABComplete(
                        layer_in_dim,
                        layer_out_dim,
                        layer_num_heads,
                        idx=1,
                        dropout=mab_dropout,
                        node_or_edge=node_or_edge,
                        xformers_or_torch_attn=xformers_or_torch_attn,
                        pre_or_post=pre_or_post,
                        residual_dropout=residual_dropout,
                        use_mlp=use_mlps,
                        mlp_hidden_size=mlp_hidden_size,
                        mlp_dropout=mlp_dropout,
                        num_mlp_layers=num_mlp_layers,
                        use_mlp_ln=use_mlp_ln,
                        norm_type=norm_type,
                        mlp_type=mlp_type,
                        set_max_items=set_max_items,
                        use_bfloat16=use_bfloat16,
                        num_layers_for_residual=len(dim_hidden) * 2,
                        use_equivariant=use_equivariant,
                        equivariant_lmax=equivariant_lmax,
                        equivariant_num_features=equivariant_num_features,
                        equivariant_fusion_method=equivariant_fusion_method,
                        equivariant_cross_connection=equivariant_cross_connection,
                    )
                )
                
                print(f"Added encoder MAB ({layer_in_dim}, {layer_out_dim}, {layer_num_heads})")
                
            if lt == "P":
                pma_encountered = True
                dim_pma = layer_in_dim
                self.decoder = [
                    PMAComplete(
                        layer_in_dim,
                        layer_num_heads,
                        num_outputs,
                        dropout=pma_dropout,
                        residual_dropout=pma_residual_dropout,
                        xformers_or_torch_attn=xformers_or_torch_attn,
                        pre_or_post=pre_or_post,
                        use_mlp=use_mlps,
                        mlp_hidden_size=mlp_hidden_size,
                        mlp_dropout=mlp_dropout,
                        num_mlp_layers=num_mlp_layers,
                        use_mlp_ln=use_mlp_ln,
                        norm_type=norm_type,
                        mlp_type=mlp_type,
                        set_max_items=set_max_items,
                        use_bfloat16=use_bfloat16,
                        num_layers_for_residual=len(dim_hidden) * 2,
                    )
                ]

                print(f"Added decoder PMA ({layer_in_dim}, {layer_num_heads})")

            if lt == "S" and pma_encountered:
                self.decoder.append(
                    SABComplete(
                        layer_in_dim,
                        layer_out_dim,
                        layer_num_heads,
                        idx=2,
                        dropout=sab_dropout,
                        node_or_edge=node_or_edge,
                        xformers_or_torch_attn=xformers_or_torch_attn,
                        pre_or_post=pre_or_post,
                        residual_dropout=residual_dropout,
                        use_mlp=use_mlps,
                        mlp_hidden_size=mlp_hidden_size,
                        mlp_dropout=mlp_dropout,
                        num_mlp_layers=num_mlp_layers,
                        use_mlp_ln=use_mlp_ln,
                        norm_type=norm_type,
                        mlp_type=mlp_type,
                        set_max_items=set_max_items,
                        use_bfloat16=use_bfloat16,
                        num_layers_for_residual=len(dim_hidden) * 2,
                        use_equivariant=use_equivariant,
                        equivariant_lmax=equivariant_lmax,
                        equivariant_num_features=equivariant_num_features,
                        equivariant_fusion_method=equivariant_fusion_method,
                        equivariant_cross_connection=equivariant_cross_connection,
                    )
                )

                print(f"Added decoder SAB ({layer_in_dim}, {layer_out_dim}, {layer_num_heads})")

            if lt != "P":
                layer_tracker += 1

        self.encoder = nn.Sequential(*self.encoder)
        # The graph readout (PMA decoder plus ``decoder_linear``) exists only when
        # layer_types contains 'P'. Without it ``forward`` returns no graph embedding.
        if pma_encountered:
            self.decoder = nn.Sequential(*self.decoder)
            self.decoder_linear = nn.Linear(dim_hidden[-1], dim_output, bias=True)

        if has_pma and dim_hidden[0] != dim_pma:
            self.out_proj = nn.Linear(dim_hidden[0], dim_pma)

            self.dim_pma = dim_pma


    def _flash_varlen_ignores_dense_mask(self):
        """True when no layer reads the dense [B, 1, N, N] adjacency mask.

        flash_varlen M layers attend over ``edge_index`` (``forward_graph``), S layers
        pass ``adj_mask=None`` and PMA only receives ``seq_lens``. The equivariant
        branch still reads the mask, so it keeps building it.
        """
        return not self.use_equivariant

    def _packed_layout(self, X, batch_mapping):
        if self.use_equivariant:
            raise ValueError("packed rows are not supported with the equivariant branch")
        if self.node_or_edge != "node":
            raise ValueError("packed rows are only supported for node attention")
        if self.use_distance_bias:
            raise ValueError("the distance bias is not supported with packed rows")
        if batch_mapping.numel() != X.size(0):
            raise ValueError(
                f"packed X has {X.size(0)} rows but batch_mapping has {batch_mapping.numel()} nodes"
            )
        counts = torch.bincount(batch_mapping)
        cu_seqlens = F.pad(torch.cumsum(counts, dim=0), (1, 0)).to(torch.int32)
        return PackedLayout(cu_seqlens, int(counts.max()), int(counts.numel()))

    @staticmethod
    def _pad_rows(rows, batch_mapping, layout, num_max_items):
        """Scatter packed rows [T, D] into the padded [B, N, D] layout (used once, before PMA)."""
        if layout.max_seqlen > num_max_items:
            raise ValueError(
                f"num_max_items={num_max_items} is smaller than the longest graph ({layout.max_seqlen})"
            )
        offsets = layout.cu_seqlens[:-1].to(torch.long)
        local = torch.arange(rows.size(0), device=rows.device) - offsets[batch_mapping]
        dense = rows.new_zeros((layout.num_graphs, num_max_items, rows.size(-1)))
        dense[batch_mapping, local] = rows
        return dense

    def forward(self, X, edge_index, batch_mapping, num_max_items, pos=None):
        """Return ``(graph_embeddings, node_embeddings)``.

        ``node_embeddings`` are the encoder (M/S) node states. ``graph_embeddings`` is the
        pooled PMA readout when layer_types contains 'P', otherwise ``None``.
        """

        packed = X.dim() == 2
        if packed:
            adj_mask = self._packed_layout(X, batch_mapping)
        elif self.node_or_edge == "node":
            if self._flash_varlen_ignores_dense_mask():
                adj_mask = None
            else:
                adj_mask = get_adj_mask_from_edge_index_node(
                    edge_index=edge_index,
                    batch_mapping=batch_mapping,
                    batch_size=X.shape[0],
                    max_items=num_max_items,
                    device=X.device,
                    use_bfloat16=self.use_bfloat16,
                )
        elif self.node_or_edge == "edge":
            adj_mask = get_adj_mask_from_edge_index_edge(
                edge_index=edge_index,
                batch_mapping=batch_mapping,
                batch_size=X.shape[0],
                max_items=num_max_items,
                device=X.device,
                use_bfloat16=self.use_bfloat16,
            )
        
        # Add distance-based attention bias if enabled
        if self.use_distance_bias and pos is not None:
            distance_bias = compute_distance_bias(
                pos=pos,
                batch_mapping=batch_mapping,
                max_items=num_max_items,
                distance_scale=self.distance_bias_scale,
                distance_cutoff=self.distance_bias_cutoff,
                device=X.device,
                use_bfloat16=self.use_bfloat16
            )
            
            if distance_bias is not None:
                # Combine adj_mask with distance_bias
                # Check adj_mask dtype to determine backend behavior
                if adj_mask is None:
                    # If adj_mask is None (flash_varlen), just use distance_bias
                    adj_mask = distance_bias
                elif adj_mask.dtype == torch.bool:
                    # For torch backend: convert boolean mask to float, then add distance bias
                    # adj_mask is boolean: True for edge, False for no edge
                    # Convert to float: 0.0 for edge (True), -99999.0 for no edge (False)
                    adj_mask_float = (~adj_mask).float() * -99999.0
                    combined_bias = adj_mask_float + distance_bias
                    # Convert back to boolean: True if combined_bias > threshold
                    adj_mask = combined_bias > -50000  # Threshold to distinguish edges from padding
                else:
                    # For xformers/flash_varlen: add biases (both are negative for masked/far)
                    # adj_mask: -99999 for no edge, 0 for edge (or already float)
                    # distance_bias: negative for far atoms
                    adj_mask = adj_mask + distance_bias

        # Compute edge_vectors for equivariant layers (if needed)
        edge_vectors = None
        if self.use_equivariant and pos is not None:
            edge_src, edge_dst = edge_index[0], edge_index[1]
            edge_vectors = pos[edge_dst] - pos[edge_src]  # [E, 3]

        # Pass geometric information to encoder layers if equivariant features are enabled
        if self.use_equivariant and pos is not None and edge_vectors is not None:
            enc, _, _, _, _ = self.encoder((X, edge_index, batch_mapping, num_max_items, adj_mask, pos, edge_vectors))
        else:
            enc, _, _, _, _ = self.encoder((X, edge_index, batch_mapping, num_max_items, adj_mask))
        
        if hasattr(self, "dim_pma") and self.dim_hidden[0] != self.dim_pma:
            X = self.out_proj(X)

        enc = enc + X
        
        # Store node-level embeddings before PMA pooling (for pretraining losses)
        node_embeddings_before_pma = enc

        if hasattr(self, "decoder"):
            if packed:
                # PMA pooling works on the padded layout; pad once, here.
                padded = self._pad_rows(enc, batch_mapping, adj_mask, num_max_items)
                out, _, _, _, _ = self.decoder((padded, edge_index, batch_mapping, num_max_items, None))
            # Pass geometric information to decoder layers if equivariant features are enabled
            elif self.use_equivariant and pos is not None and edge_vectors is not None:
                out, _, _, _, _ = self.decoder((enc, edge_index, batch_mapping, num_max_items, adj_mask, pos, edge_vectors))
            else:
                out, _, _, _, _ = self.decoder((enc, edge_index, batch_mapping, num_max_items, adj_mask))
            out = out.mean(dim=1)
            graph_embeddings = F.mish(self.decoder_linear(out))
            return graph_embeddings, node_embeddings_before_pma
        # No graph readout: the node states are the only output.
        return None, node_embeddings_before_pma
