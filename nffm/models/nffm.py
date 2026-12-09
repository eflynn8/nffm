from nffm.utils.utils_base import save_xyz, convert_xyzs_to_sdf
from nffm.models.nffm_transformer import AdaLN, AdaLNTransformerBlock, NFFMTransformer
import torch
import torch.nn as nn
from torchdiffeq import odeint
import torch.nn.functional as F
from tqdm import tqdm
import os
import math

# create nffm
def create_nffm(config: dict, fabric: object):
    """
    Create and compile a FuncMol model.

    Args:
        config (dict): Configuration dictionary for the FuncMol model.
        fabric (object): An object providing necessary methods and attributes for model creation.

    Returns:
        torch.nn.Module: The compiled FuncMol model.
    """
    x_dim = config["decoder"]["code_dim"]
    hidden_dim = config["nffm"]["width"]
    depth = config["nffm"]["depth"]
    time_dim = config["nffm"]["time_dim"]
    num_freqs = config["nffm"]["num_freqs"]
    dropout = config["nffm"]["dropout"]
    model = NFFM(x_dim, hidden_dim, depth, time_dim, num_freqs, dropout, config, fabric=fabric)

    # n params
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fabric.print(f">> FuncMol has {(n_params/1e6):.02f}M parameters")

    model = torch.compile(model)

    return model

class SwiGluResBlock(nn.Module):
    """Fancy version of MLPRes architecture"""
    def __init__(
            self,
            hidden: int,
            expand_dim: int,
            time_dim: int,
            dropout: float = 0.0
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)

        ## FiLM: create single projection and initialize to zeros
        self.film_proj = nn.Linear(time_dim, 2 * hidden)
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)

        ## SwiGLU: up-project 2 * expand_dim, gate half with SiLU then down
        self.up_proj = nn.Linear(hidden, 2 * expand_dim)
        self.down_proj = nn.Linear(expand_dim, hidden)
        self.dropout = nn.Dropout(dropout)

        ## Initialize the down projection to all 0s
        nn.init.zeros_(self.down_proj.weight)
        nn.init.zeros_(self.down_proj.bias)
    
    def forward(self, h, t_embed):
        residual = h

        ## pre-norm
        y = self.norm(h)

        ## FiLM conditioning
        film = self.film_proj(t_embed)
        gamma, beta = film.chunk(2, dim=-1)
        y = y * (1.0 + gamma) + beta

        ## SwiGLU
        # [B, 2 * expand_dim]
        gate_inp = self.up_proj(y)
        # [B, expand_dim]
        gate, inp = gate_inp.chunk(2, dim=-1)
        y = F.silu(gate) * inp

        y = self.dropout(y)
        y = self.down_proj(y)

        return residual + y

class NFFM(nn.Module):
    def __init__(
            self,
            x_dim: int,
            hidden: int,
            depth: int,
            time_dim: int,
            num_freqs: int,
            dropout: float,
            config: dict,
            fabric):
        
        super().__init__()
        self.device = fabric.device
        self.x_dim = x_dim
        self.hidden = hidden
        ## TODO: Change to add this to config and init with this
        self.expand_mul = 2.67
        self.depth = depth
        self.time_dim = time_dim
        self.num_freqs = num_freqs
        self.dropout = dropout
        self.arch = config["nffm"].get("arch", "mlpres")

        expand_dim = int(hidden * self.expand_mul)

        ## Fourier time embedding
        freqs = torch.arange(num_freqs, dtype=torch.float32)
        self.register_buffer("freqs", (2.0 ** freqs) * math.pi)
        # self.time_proj_1 = nn.Linear(2 * num_freqs, time_dim)
        # self.time_proj_2 = nn.Linear(time_dim, time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(2 * num_freqs, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )

        if self.arch == "transformer":
            patch_dim = config["nffm"].get("patch_dim", 64)
            num_heads = config["nffm"].get("num_heads", 8)
            assert x_dim % patch_dim == 0, "x_dim must be divisible by patch_dim"

            self.patch_dim = patch_dim
            self.num_tokens = x_dim // patch_dim

            self.input_proj = nn.Linear(patch_dim, hidden)
            self.pos_embed = nn.Parameter(
                torch.randn(1, self.num_tokens, hidden) * 0.02
            )
            self.output_norm = AdaLN(hidden, time_dim)
            self.output_proj = nn.Linear(hidden, patch_dim)
            nn.init.zeros_(self.output_proj.weight)
            nn.init.zeros_(self.output_proj.bias)

            self.blocks = nn.ModuleList([
                AdaLNTransformerBlock(hidden, num_heads, time_dim, self.expand_mul, dropout)
                for _ in range(depth)
            ])
        
        else:
            ## Set up input and output projections for SwiGLUResBlocks
            self.input_proj = nn.Linear(x_dim, hidden)
            self.output_norm = nn.LayerNorm(hidden)
            self.output_proj = nn.Linear(hidden, x_dim)
            nn.init.zeros_(self.output_proj.weight)
            nn.init.zeros_(self.output_proj.bias)

            ## Residual blocks
            self.blocks = nn.ModuleList([
                SwiGluResBlock(hidden, expand_dim, time_dim, dropout)
                for _ in range(depth)
            ])
        
    ## Time embedding helper
    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B,1] (or [B]), output: [B, time_dim]
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        ang = t * self.freqs  # [B, F]
        fourier_vec = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.time_mlp(fourier_vec)

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        B = x_t.shape[0]

        if t.dim() == 1:
            t = t.unsqueeze(-1)
        if t.size(0) != x_t.size(0):
            t = t.expand(x_t.size(0), 1)

        t_embed = self._time_embed(t)
        
        if self.arch == "transformer":
            # Patchify: [B, x_dim] -> [B, num_tokens, patch_dim] -> [B, num_tokens, hidden]
            h = x_t.view(B, self.num_tokens, self.patch_dim)
            h = self.input_proj(h) + self.pos_embed

            for block in self.blocks:
                h = block(h, t_embed)

            # Unpatchify: [B, num_tokens, hidden] -> [B, num_tokens, patch_dim] -> [B, x_dim]
            h = self.output_norm(h, t_embed)
            h = self.output_proj(h)
            return h.reshape(B, self.x_dim)
        else:
            ## SwiGluRes architecture
            h = self.input_proj(x_t)

            for block in self.blocks:
                h = block(h, t_embed)

            h = self.output_norm(h)
            return self.output_proj(h)

    ## forward for simple time embedding and flow matcher
    def old_forward(self, x_t, t):
        """
        x_t: [B, d]
        t  : [B, 1] in [0,1]
        """
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        if t.size(0) != x_t.size(0):
            t = t.expand(x_t.size(0), 1)
        t_feat = self.time_mlp(t)              # [B, time_dim]
        h = torch.cat([x_t, t_feat], dim=-1)   # [B, x_dim + time_dim]
        return self.flow_matcher(h)
    
    def sample_old(
        self,
        dec: object,
        num_samples: int,
        num_steps: int,
        save_dir: str,
        config: dict,
        fabric: object,
        base_std: float = 1.0,
    ) -> torch.Tensor:
        """
        Integrate dx/dt = v_theta(x, t) from t=0→1 with fixed-step Euler.

        Args:
            dec: trained decoder.
            num_samples: number of samples to draw.
            latent_dim: dimensionality of neural field codes.
            num_steps: Euler steps between t=0 and t=1.
            device: torch device.
            base_std: std of the base p0 ~ N(0, base_std^2 I).

        Returns:
            x_1: [num_samples, latent_dim] tensor of samples.
        """

        self.eval()

        code_dim = config["decoder"]["code_dim"]

        # Initial condition x(0) ~ N(0, base_std^2 I)
        x0 = torch.randn(num_samples, code_dim, device=self.device) * base_std

        # Time grid & fixed step (torchdiffeq wants both for Euler)
        t0, t1 = 0.0, 1.0
        t_eval = torch.linspace(t0, t1, num_steps + 1, device=self.device)
        step = (t1 - t0) / num_steps

        # torchdiffeq expects f(t, x) -> dx/dt; adapt our forward(x, t_batch)
        def f(t_scalar: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            # t_scalar is a scalar tensor; expand to [B,1] to match our model
            t_batch = torch.full((x.shape[0], 1), float(t_scalar), device=x.device, dtype=x.dtype)
            return self.forward(x, t_batch)

        # Integrate with Euler; traj: [T, B, D]
        traj = odeint(func=f, y0=x0, t=t_eval, method="euler", options={"step_size": step})
        codes = traj[-1]

        mols_xyz = make_molecules(codes, dec, save_dir, config, fabric)
        return mols_xyz

    def sample(
            self,
            dec: object,
            num_samples: int,
            num_steps: int,
            save_dir: str,
            config: dict,
            fabric: object,
            eps: float = 1e-4
        ) -> torch.Tensor:
        
        self.eval()
        
        code_dim = int(config["decoder"]["code_dim"])
        # width = config["nffm"]["width"]
        width = int(config["decoder"]["code_dim"])
        
        x0 = sample_normal(num_samples, width)
        x0.to(self.device)
        if x0.dim() == 1:
            x0 = x0.unsqueeze(0)
        t0 = 0.0
        t1 = 1.0
        dt = (t1 - t0) / float(num_steps)

        traj = [x0.clone()]
        x = x0.to(self.device)


        for i in range(num_steps):
            t = t0 + i * dt
            t_batch = torch.full((x.shape[0], 1), t, device=self.device)

            ## Predict x1
            x1_hat = self.forward(x, t_batch)

            ## Calculate velocity field based on x1
            v = (x1_hat - x) / max(1.0 - float(t), eps)
            # v = x1_hat - x
            ## Update x based on velocity
            x = x + dt * v

            traj.append(x.clone())

        mols_xyz = make_molecules(x, dec, save_dir, config, fabric)
        return x, mols_xyz

def make_molecules(codes, dec, save_dir, config, fabric, fname=None):
    # need to batch the codes to avoid OOM
    if config["dset"]["grid_dim"] >= 96 and codes.size(0) >= 2000:
        batch_size_render_codes = 2000
    elif config["dset"]["grid_dim"] >= 64 and codes.size(0) >= 5000:
        batch_size_render_codes = 5000
    elif config["dset"]["grid_dim"] >= 32 and codes.size(0) >= 1000:
        batch_size_render_codes = 1000
    else:
        batch_size_render_codes = codes.size(0)
    batched_codes = torch.split(codes, batch_size_render_codes, dim=0)
    mols = []
    fabric.print(f">> Splitting codes for rendering in batches of {batch_size_render_codes}")
    for batched_code in tqdm(batched_codes):
        fabric.print(f">>Batched_code size: {batched_code.shape}")
        mols += dec.codes_to_molecules(batched_code, unnormalize=config["normalize_codes"], fabric=fabric, config=config)

    # save the molecules in sdf file
    save_dir = os.path.join(os.getcwd(), save_dir)
    molecules_xyz = save_xyz(mols, save_dir, fabric, atom_elements=config["dset"]["elements"])
    convert_xyzs_to_sdf(save_dir, fname, fabric=fabric)
    # if fname is None:
    #     fname = "obabel_sample_tensor"
    # torch.set_printoptions(profile="full")
    # with open(f"{save_dir}/{fname}.txt", "w") as f:
    #     f.write(str(codes))

    del mols, codes, batched_codes

    return molecules_xyz

# model = NFFM(latent_dim, hidden).to(device)
# optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

def sample_data(batch_size):
    ## Use Dataloader to return batch of codes (maybe normalized?)
    return None

def sample_normal(batch_size, latent_dim):
    return torch.randn(batch_size, latent_dim)

def sample_time(batch_size, eps=1e-4):
    t = torch.distributions.Beta(2.0, 2.0).sample((batch_size, 1))
    return t.clamp(eps, 1 - eps)

def sample_time_uniform(batch_size, eps=1e-4):
    t = torch.rand(batch_size, 1)
    return t.clamp(eps, 1 - eps)