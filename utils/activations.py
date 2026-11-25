""" Residual-stream activation helpers (decoder layer outputs = post-MLP residual stream). """

import torch


def get_layers(model):
    """ The list of decoder layers for Llama / Qwen / Gemma style HF models. """
    for path in ("model.layers", "model.language_model.layers", "language_model.model.layers"):
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    raise AttributeError(f"Can't find decoder layers on {type(model).__name__}")


@torch.inference_mode()
def masked_mean_activations(model, input_ids, attention_mask, token_masks, layers=None) -> torch.Tensor:
    """ Mean activation over selected token positions, at every (or the given) layer.

        input_ids, attention_mask: [B, T] (right-padded)
        token_masks: [B, T] or [K, B, T] bool, which positions to average over, e.g. the
                     response tokens. With K masks (e.g. user / CoT / response spans), all are
                     computed from the same forward pass.
        Returns [B, n_layers, H] (or [K, B, n_layers, H]) in bf16 on CPU. Rows whose mask is
        empty come back as zeros.

        The mean is taken inside each layer's hook, so full hidden states never pile up in memory.
    """
    all_layers = get_layers(model)
    layer_ids = list(range(len(all_layers))) if layers is None else list(layers)
    single = token_masks.dim() == 2
    masks = (token_masks[None] if single else token_masks).to(model.device, torch.float32)  # [K, B, T]
    counts = masks.sum(-1).clamp(min=1)[..., None]                                       # [K, B, 1]
    out = {}

    def hook_for(l):
        def hook(module, inputs, output):
            h = (output[0] if isinstance(output, tuple) else output).float()               # [B, T, H]
            out[l] = (torch.einsum("kbt,bth->kbh", masks, h) / counts).to(torch.bfloat16).cpu()
        return hook

    handles = [all_layers[l].register_forward_hook(hook_for(l)) for l in layer_ids]
    try:
        model(input_ids=input_ids.to(model.device), attention_mask=attention_mask.to(model.device), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    acts = torch.stack([out[l] for l in layer_ids], dim=2)                                  # [K, B, L, H]
    return acts[0] if single else acts


def right_pad(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """ Right-pad token id lists into (input_ids, attention_mask) tensors. """
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        mask[i, :len(s)] = 1
    return ids, mask


def project(acts: torch.Tensor, axis: torch.Tensor, layer: int) -> torch.Tensor:
    """ Projection of activations ([..., n_layers, H]) onto the unit axis at one layer. """
    a = axis[layer].float()
    return acts[..., layer, :].float() @ (a / a.norm())
