import types
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from braindecode.models.luna import LUNA


CROSS_ATTN_KEYS = ("cross_attn", "cross_attention", "cross")


def resize_channel_embeddings(model : nn.Module, num_channels : int = 128) -> nn.Module:
    emb              = model.channel_emb.embeddings
    old_num, emb_dim = emb.weight.shape  # actual tensor shape, not just the attribute
    new_num          = max(old_num, num_channels)

    if new_num == old_num:
        return model

    resized_emb = nn.Embedding(
        num_embeddings = new_num,
        embedding_dim  = emb_dim,
        device         = emb.weight.device,
        dtype          = emb.weight.dtype,
    )
    nn.init.normal_(resized_emb.weight, std = 0.02)

    with torch.no_grad():
        resized_emb.weight[:old_num].copy_(emb.weight)

    model.channel_emb.embeddings = resized_emb
    return model


def patch_luna_reconstruct(model : nn.Module) -> nn.Module:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model

    def _fixed_reconstruct(
        self,
        x_latent              : torch.Tensor,
        channel_locations_emb : torch.Tensor,
        channel_names         : torch.Tensor | None,
    ) -> torch.Tensor:
        if channel_names is None:
            raise ValueError("channel_names must be provided for reconstruction tasks.")

        channel_emb = self.channel_emb(channel_names)
        if channel_emb.ndim == 2:
            channel_emb = channel_emb.unsqueeze(0)

        target_n    = channel_locations_emb.shape[0]
        repeat_n    = max(1, target_n // channel_emb.shape[0])
        channel_emb = channel_emb.repeat(repeat_n, 1, 1)

        decoder_queries = channel_locations_emb + channel_emb
        return self.decoder_head(x_latent, decoder_queries)

    base._reconstruct = types.MethodType(_fixed_reconstruct, base)
    return model


def _collect_cross_attn_modules(model : nn.Module) -> list[str]:
    matched = []
    for name, _ in model.named_modules():
        lower_name = name.lower()
        if any(key in lower_name for key in CROSS_ATTN_KEYS):
            matched.append(name)
    return matched


class LUNALoRAWrapper(nn.Module):
    def __init__(
        self,
        base_model       : nn.Module,
        num_channels     : int             = 128,
        lora_r           : int             = 16,
        lora_alpha       : int             = 32,
        lora_dropout     : float           = 0.05,
        target_modules   : list[str] | str = "all-linear",
        bias             : str             = "none",
        patch_recon      : bool            = True,
        train_cross_attn : bool            = True,
    ):
        super().__init__()

        resize_channel_embeddings(base_model, num_channels = num_channels)

        if patch_recon:
            patch_luna_reconstruct(base_model)

        modules_to_save = ["channel_emb.embeddings"]
        if train_cross_attn:
            modules_to_save.extend(_collect_cross_attn_modules(base_model))

        lora_config = LoraConfig(
            r               = lora_r,
            lora_alpha      = lora_alpha,
            lora_dropout    = lora_dropout,
            target_modules  = target_modules,
            bias            = bias,
            modules_to_save = modules_to_save,
        )

        self.model = get_peft_model(base_model, lora_config)

        if train_cross_attn:
            self._unfreeze_cross_attention()

    def _unfreeze_cross_attention(self) -> None:
        for name, param in self.model.named_parameters():
            lower_name = name.lower()
            if any(key in lower_name for key in CROSS_ATTN_KEYS):
                param.requires_grad = True

    def forward(
        self,
        x                 : torch.Tensor,
        mask              : torch.Tensor | None = None,
        channel_locations : torch.Tensor | None = None,
        channel_names     : torch.Tensor | None = None,
    ):
        return self.model(
            x,
            mask              = mask,
            channel_locations = channel_locations,
            channel_names     = channel_names,
        )

    def print_trainable_parameters(self) -> None:
        self.model.print_trainable_parameters()

    def save_adapter(self, save_dir : str) -> None:
        self.model.save_pretrained(save_dir)


def load_finetuned_luna_for_features(
    base_weights_path   : str | None,
    ckpt_path           : str,
    n_chans             : int = 128,
    n_times             : int = 120,
    patch_size          : int = 40,
    lora_r              : int = 16,
    lora_alpha          : int = 32,
    lora_dropout        : float = 0.05,
    patch_recon         : bool  = True,
    train_cross_attn    : bool  = True,
    device              : str   = "cpu",
):
    device = torch.device(device)

    base_model = LUNA(
        n_chans     = n_chans,
        n_times     = n_times,
        patch_size  = patch_size,
        n_outputs   = 0,
        embed_dim   = 96,
        num_queries = 6,
        depth       = 10,
    )

    if base_weights_path is not None:

        print("Loading base_path    :", base_weights_path)
        base_sd = load_file(base_weights_path)
        missing, unexpected = base_model.load_state_dict(base_sd, strict=False)
        print("Missing keys count   :", len(missing))
        print("Unexpected keys count:", len(unexpected))
        print("\n\n")


    wrapped_model = LUNALoRAWrapper(
        base_model       = base_model,
        num_channels     = n_chans,
        lora_r           = lora_r,
        lora_alpha       = lora_alpha,
        lora_dropout     = lora_dropout,
        target_modules   = "all-linear",
        patch_recon      = patch_recon,
        train_cross_attn = train_cross_attn,
    ).to(device)

    raw_ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(raw_ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in raw_ckpt and isinstance(raw_ckpt[key], dict):
                raw_ckpt = raw_ckpt[key]
                break

    missing, unexpected = wrapped_model.load_state_dict(raw_ckpt, strict=False)
    if len(missing) > len(raw_ckpt) * 0.5:
        missing, unexpected = wrapped_model.model.load_state_dict(raw_ckpt, strict=False)

    print("Loaded checkpoint    :", ckpt_path)
    print("Missing keys count   :", len(missing))
    print("Unexpected keys count:", len(unexpected))

    peft_model = wrapped_model.model
    backbone = peft_model.merge_and_unload() if hasattr(peft_model, "merge_and_unload") else peft_model
    luna_core = backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone

    # Delete unused heads instead of setting nn.Identity()
    if hasattr(luna_core, "decoder_head"):
        del luna_core.decoder_head
    if hasattr(luna_core, "final_layer"):
        del luna_core.final_layer

    # Return x_latent (post-norm features) directly instead of running decoder_head
    def _return_norm_latent(self, x_latent, channel_locations_emb, channel_names):
        return x_latent

    luna_core._reconstruct = types.MethodType(_return_norm_latent, luna_core)
    luna_core.eval()
    return luna_core


if __name__ == '__main__':
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 2

    base_model          = LUNA(n_chans = 128, n_times = 120, patch_size = 40, n_outputs = 0)
    state_dict          = load_file(".weights/LUNA_WEIGHTS/LUNA_base.safetensors")
    missing, unexpected = base_model.load_state_dict(state_dict, strict = False)

    print("Missing keys    :", missing)
    print("Unexpected keys :", unexpected)

    wrapped_model = LUNALoRAWrapper(
        base_model       = base_model,
        num_channels     = 128,
        lora_r           = 16,
        lora_alpha       = 32,
        lora_dropout     = 0.05,
        target_modules   = "all-linear",
        patch_recon      = True,
        train_cross_attn = True,
    ).to(device)

    wrapped_model.print_trainable_parameters()
    
    # wrapped_model = load_finetuned_luna_for_features(
    #     ".weights/LUNA_WEIGHTS/LUNA_large.safetensors",
    #     "runs/large_r16_mask50_zscore_lr5e-5_v1/checkpoints/best_test.pt",
    # )

    x_signal        = torch.randn(batch_size, 128, 120, device = device)
    mask            = torch.zeros(batch_size, 128, 120, dtype = torch.bool, device = device)
    mask[:, :, :40] = True
    channel_locs    = torch.randn(batch_size, 128, 3, device = device)
    channel_indices = torch.arange(128, dtype = torch.long, device = device)

    out = wrapped_model(
        x_signal,
        mask              = mask,
        channel_locations = channel_locs,
        channel_names     = channel_indices,
    )

    print("Output shape    :", out.shape)