import sys
import math
from pathlib import Path

REPO_ROOT = next(
    (p for p in Path(__file__).resolve().parents if (p / "Util").is_dir()),
    None,
)
if REPO_ROOT is None:
    raise RuntimeError("Could not find repo root (no 'Util/' in any parent of this file).")
sys.path.insert(0, str(REPO_ROOT))

import whisper
import torch  
import torch.nn as nn  
import torch.nn.functional as F  


class LoRALinear(nn.Module):
    """Wraps an existing nn.Linear: y = W x + (alpha / r) * B(A(dropout(x))). Base weights stay frozen."""

    def __init__(
        self,
        base    : nn.Linear,
        r       : int,
        alpha   : int,
        dropout : float = 0.0,
    ):
        super().__init__()
        self.base   = base
        self.scale  = alpha / r
        self.active = True

        self.lora_A  = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_B  = nn.Parameter(torch.zeros(base.out_features, r))   # zero init -> starts as identity
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.active:
            return out
        delta = F.linear(F.linear(self.dropout(x), self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return out + delta * self.scale


class LUNA_NeuralAdapter_Whisper(nn.Module):
    """
    Stage 1 (set_step1): ONLY adapter (+ CTC head) train.
    Stage 2 (set_step2): adapter (+ CTC head) + Whisper-encoder LoRA train.
    LUNA is frozen (and kept in eval mode) at all times; Whisper base weights are always frozen.
    """

    def __init__(
        self,
        base_weights_path   : str | None,
        ckpt_path           : str | None,
        adapter_module      : nn.Module | None,
        whisper_size        : str,
        whisper_path        : str | None,
        vocab_size          : int,
        blank_idx           : int = 0,
        n_chans             : int = 128,
        n_times             : int = 120,
        patch_size          : int = 40,
        lora_r              : int = 16,
        lora_alpha          : int = 32,
        lora_dropout        : float = 0.05,
        patch_recon         : bool = False,       
        train_cross_attn    : bool = True,  
        freeze_whisper      : bool = True,
        n_frames            : int = 3000,           
        device              : str = "cpu",
        whisper_lora_r          : int   = 16,
        whisper_lora_alpha      : int   = 32,
        whisper_lora_dropout    : float = 0.05,
        whisper_lora_targets    : tuple = ("query", "key", "value", "out"),   # add "mlp" for the MLP linears too
        train_ctc_head          : bool  = True,
        upsample_factor         : int   = 20,     # stretch the EEG time axis before LUNA (1 = off)
        use_luna                : bool  = False,   # False -> raw EEG goes straight into the adapter (LUNA never loaded)
    ):
        super().__init__()
        self.blank_idx      = blank_idx
        self.vocab_size     = vocab_size
        self.n_mels         = 80  
        self.n_frames       = n_frames
        self.train_ctc_head = train_ctc_head
        self.upsample_factor = upsample_factor
        self.patch_size      = patch_size
        self.use_luna        = use_luna

        if use_luna:
            from Util.Models.LUNA_PEFT.luna_peft import load_finetuned_luna_for_features

            self.luna_model = load_finetuned_luna_for_features(
                base_weights_path, 
                ckpt_path, 
                n_chans      = n_chans, 
                n_times      = n_times,
                patch_size   = patch_size, 
                lora_r       = lora_r, 
                lora_alpha   = lora_alpha, 
                lora_dropout = lora_dropout, 
                device       = device,
                patch_recon  = False
            )
            for p in self.luna_model.parameters():
                p.requires_grad = False
            self.luna_model.eval()

            self.luna_dim = int(self.luna_model.norm.weight.shape[0])

            # LUNA path: adapter sees tokens (B, T_luna, D) -> (B, T_luna, 80)
            self.adapter_module = adapter_module if adapter_module is not None else nn.Sequential(
                nn.Linear(self.luna_dim, self.n_mels),
            )
        else:
            self.luna_model = None

            # raw-EEG path: adapter sees (B, C, T) -> (B, 80, T); temporal context comes from the convs
            self.adapter_module = adapter_module if adapter_module is not None else nn.Sequential(
                nn.Conv1d(n_chans, 128, kernel_size=7, padding=3),
                nn.GELU(),
                nn.Conv1d(128, self.n_mels, kernel_size=7, padding=3),
            )

        self.whisper_encoder    = self.initialize_whisper(whisper_size, whisper_path, freeze_whisper, device)
        self._inject_whisper_lora(whisper_lora_r, whisper_lora_alpha, whisper_lora_dropout, whisper_lora_targets)
        self.d_model            = self.whisper_encoder.ln_post.normalized_shape[0]  # 768 for small
        self.ctc_head           = nn.Linear(self.d_model, vocab_size)

        self.to(device)
        self.set_step1()

    
    def initialize_whisper(
        self,
        whisper_size: str,
        whisper_path: str | None,
        freeze: bool = True,
        device: str = "cpu",
    ) -> nn.Module:
        
        model = whisper.load_model(whisper_path or whisper_size, device=device)
        encoder = model.encoder
        del model.decoder  
        if freeze:
            for p in encoder.parameters():
                p.requires_grad = False
        return encoder


    def _inject_whisper_lora(self, r: int, alpha: int, dropout: float, targets: tuple):
        for blk in self.whisper_encoder.blocks:
            for name in ("query", "key", "value", "out"):
                if name in targets:
                    setattr(blk.attn, name, LoRALinear(getattr(blk.attn, name), r, alpha, dropout))
            if "mlp" in targets:
                for j in (0, 2):  # the two Linear layers inside whisper's MLP Sequential
                    blk.mlp[j] = LoRALinear(blk.mlp[j], r, alpha, dropout)


    def _lora_modules(self) -> list[LoRALinear]:
        return [m for m in self.whisper_encoder.modules() if isinstance(m, LoRALinear)]


    def _freeze_all(self):
        for p in self.parameters():
            p.requires_grad = False


    def set_step1(self):
        """Only adapter (+ CTC head) trainable. Whisper LoRA is switched off (skipped in forward)."""
        self._freeze_all()
        for p in self.adapter_module.parameters():
            p.requires_grad = True
        if self.train_ctc_head:
            for p in self.ctc_head.parameters():
                p.requires_grad = True
        for m in self._lora_modules():
            m.active = False


    def set_step2(self):
        """Adapter (+ CTC head) + Whisper LoRA trainable. LUNA and Whisper base weights stay frozen."""
        self._freeze_all()
        for p in self.adapter_module.parameters():
            p.requires_grad = True
        if self.train_ctc_head:
            for p in self.ctc_head.parameters():
                p.requires_grad = True
        for m in self._lora_modules():
            m.active = True
            m.lora_A.requires_grad = True
            m.lora_B.requires_grad = True


    def train(self, mode: bool = True):
        super().train(mode)
        if self.luna_model is not None:
            self.luna_model.eval()  # frozen feature extractor: no dropout noise, deterministic features
        return self


    def _upsample(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, C, T) -> (B, C, T*k), trimmed to a multiple of patch_size. Mask is stretched with nearest."""
        k = self.upsample_factor
        if k <= 1:
            return x, mask
        t_new = x.shape[-1] * k
        x     = F.interpolate(x, size=t_new, mode="linear", align_corners=False)
        mask  = F.interpolate(mask.to(x.dtype), size=t_new, mode="nearest") > 0.5
        t_new = t_new - t_new % self.patch_size
        return x[..., :t_new], mask[..., :t_new]


    def _luna_tokens(
        self, 
        x                   : torch.Tensor,
        mask                : torch.Tensor,
        channel_locations   : torch.Tensor,
        channel_names       : torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():   # LUNA is frozen and nothing trainable sits before it
            x, mask = self._upsample(x, mask)
            feats = self.luna_model(
                x,
                mask              = mask,
                channel_locations = channel_locations,
                channel_names     = channel_names,
            )
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        if feats.dim() == 2:      # (B, D) -> single token
            feats = feats.unsqueeze(1)
        elif feats.dim() != 3:
            raise ValueError(f"Unexpected LUNA output shape {tuple(feats.shape)}; expected (B,D) or (B,T,D).")
        return feats


    def adapt(
        self, 
        x                   : torch.Tensor,
        mask                : torch.Tensor,
        channel_locations   : torch.Tensor,
        channel_names       : torch.Tensor,
    ) -> torch.Tensor:
        if self.use_luna:
            feats = self._luna_tokens(x, mask, channel_locations, channel_names)  # (B, T_luna, D)
            mel = self.adapter_module(feats)               # (B, T_luna, 80)
            mel = mel.transpose(1, 2)                      # (B, 80, T_luna)
        else:
            x, _ = self._upsample(x, mask) 
            mel  = self.adapter_module(x)                   # raw EEG (B, C, T) -> (B, 80, T); mask / locs / names unused
        return F.interpolate(mel, size=self.n_frames, mode="linear", align_corners=False)
        # return mel


    def encode(self, mel: torch.Tensor) -> torch.Tensor:
        enc = self.whisper_encoder
        mel = mel.to(enc.conv1.weight.dtype)
        h = F.gelu(enc.conv1(mel))
        h = F.gelu(enc.conv2(h))
        h = h.permute(0, 2, 1)                             # (B, T_enc, d_model)
        h = (h + enc.positional_embedding[: h.shape[1]]).to(h.dtype)
        for blk in enc.blocks:
            h = blk(h)
        return enc.ln_post(h)


    def forward(
        self, 
        x                   : torch.Tensor,
        mask                : torch.Tensor,
        channel_locations   : torch.Tensor,
        channel_names       : torch.Tensor,
    ) -> torch.Tensor:
        mel     = self.adapt(x, mask, channel_locations, channel_names)
        enc_out = self.encode(mel)                         # (B, T_enc, d_model)
        logits  = self.ctc_head(enc_out.float())           # (B, T_enc, V)
        return F.log_softmax(logits, dim=-1).transpose(0, 1)


    def ctc_input_lengths(self, batch_size: int, device=None) -> torch.Tensor:
        return torch.full((batch_size,), self.n_frames // 2, dtype=torch.long, device=device)


    @torch.no_grad()
    def transcribe(
        self, 
        x                   : torch.Tensor,
        mask                : torch.Tensor,
        channel_locations   : torch.Tensor,
        channel_names       : torch.Tensor,
        id_to_token         : dict | list | None = None, 
        sep                 : str = "",
    ):
        was_training = self.training
        self.eval()
        try:
            log_probs = self.forward(
                x,
                mask              = mask,
                channel_locations = channel_locations,
                channel_names     = channel_names,
            )                                              # (T, B, V)
            best = log_probs.argmax(dim=-1).transpose(0, 1).cpu()  # (B, T)
        finally:
            self.train(was_training)

        results = []
        for seq in best.tolist():
            out, prev = [], None
            for t in seq:
                if t != prev and t != self.blank_idx:
                    out.append(t)
                prev = t
            results.append(out)

        if id_to_token is None:
            return results
        return [sep.join(str(id_to_token[i]) for i in ids) for ids in results]


if __name__ == "__main__":
    chars       = ["<blank>", " ", "'"] + list("abcdefghijklmnopqrstuvwxyz")
    id_to_token = {i: c for i, c in enumerate(chars)}

    batch_size  = 2
    device      = "cpu"
    vocab_size  = 16            
    blank_idx   = 0
    n_times     = 1600

    model = LUNA_NeuralAdapter_Whisper(
        None,
        None,
        adapter_module    = None,
        whisper_size      = "small",
        whisper_path      = None,                       
        vocab_size        = vocab_size,
        blank_idx         = blank_idx,
        n_chans           = 128,
        n_frames          = 3000,
        device            = device,
        use_luna          = False,
    )

    x_signal        = torch.randn(batch_size, 128, n_times, device = device)
    mask            = torch.zeros(batch_size, 128, n_times, dtype = torch.bool, device = device)
    channel_locs    = torch.randn(batch_size, 128, 3, device = device)
    channel_indices = torch.arange(128, dtype = torch.long, device = device)

    # trainable-parameter check per stage
    for step in (model.set_step1, model.set_step2):
        step()
        names = [n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad]
        n_tr  = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"{step.__name__}: trainable = {n_tr:,} | groups = {sorted(set(names))}")
    model.set_step1()

    print("mel         :", tuple(model.adapt(x_signal, mask, channel_locs, channel_indices).shape))   # (B, 80, n_frames)

    # forward -> CTC log-probs (T_enc, B, V)
    log_probs = model(
        x_signal,
        mask              = mask,
        channel_locations = channel_locs,
        channel_names     = channel_indices,
    )
    print("log_probs :", tuple(log_probs.shape))        # expect (1500, B, vocab_size)

    # CTC loss sanity check with dummy targets
    targets         = torch.randint(1, vocab_size, (batch_size, 10), device = device)
    target_lengths  = torch.full((batch_size,), 10, dtype = torch.long, device = device)
    input_lengths   = model.ctc_input_lengths(batch_size, device = device)

    ctc_loss = nn.CTCLoss(blank = blank_idx, zero_infinity = True)
    loss     = ctc_loss(log_probs, targets, input_lengths, target_lengths)
    print("ctc loss  :", loss.item())

    txt = model.transcribe(
        x_signal,
        mask              = mask,
        channel_locations = channel_locs,
        channel_names     = channel_indices,
        id_to_token       = id_to_token,
        sep               = " ",
    )
    print("decoded   :", txt)