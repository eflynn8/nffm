from funcmol.utils.utils_base import save_xyz, convert_xyzs_to_sdf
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
    # hidden_dim = 1024
    # depth = 4
    # time_dim = 256
    # num_freqs = 64
    # dropout = 0.1
    model = NFFM(x_dim, hidden_dim, depth, time_dim, num_freqs, dropout, config, fabric=fabric)

    # n params
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fabric.print(f">> FuncMol has {(n_params/1e6):.02f}M parameters")

    model = torch.compile(model)

    return model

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
        self.depth = depth
        self.time_dim = time_dim
        self.num_freqs = num_freqs
        self.dropout = dropout

        ## basic time encoder
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )
        ## basic flow matcher
        self.flow_matcher = nn.Sequential(
            nn.Linear(x_dim + time_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, x_dim)  # outputs velocity in R^d
        )

        ## Fourier time embedding
        freqs = torch.arange(num_freqs, dtype=torch.float32)
        self.register_buffer("freqs", (2.0 ** freqs) * math.pi)
        self.time_proj_1 = nn.Linear(2 * num_freqs, time_dim)
        self.time_proj_2 = nn.Linear(time_dim, time_dim)

        ## Set up input and output layers for MLPRes
        self.input = nn.Linear(x_dim, hidden)
        self.output = nn.Linear(hidden, x_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

        ## Residual blocks with FiLM
        self.norm1s = nn.ModuleList([nn.LayerNorm(self.hidden) for _ in range(self.depth)])
        self.fc1s = nn.ModuleList([nn.Linear(self.hidden, self.hidden) for _ in range(self.depth)])
        self.gammas = nn.ModuleList([nn.Linear(self.time_dim, self.hidden) for _ in range(self.depth)])
        self.betas = nn.ModuleList([nn.Linear(self.time_dim, self.hidden) for _ in range(depth)])
        self.fc2s = nn.ModuleList([nn.Linear(self.hidden, self.hidden) for _ in range(self.depth)])
        self.dropouts = nn.ModuleList([nn.Dropout(self.dropout) for _ in range(self.depth)])

        for fc2 in self.fc2s:
            nn.init.zeros_(fc2.weight)
            nn.init.zeros_(fc2.bias)
        
    ## Time embedding helper
    def _time_embed(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B,1] (or [B]), output: [B, time_dim]
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        ang = t * self.freqs  # [B, F]
        fourier_vec = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        h = F.silu(self.time_proj_1(fourier_vec))
        h = F.silu(self.time_proj_2(h))
        return h

    def forward(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        x_t: [B, x_dim]
        t  : [B, 1] (or [B])
        returns: velocity [B, x_dim]
        """
        if t.dim() == 1:
            t = t.unsqueeze(-1)
        if t.size(0) != x_t.size(0):
            t = t.expand(x_t.size(0), 1)

        t_embed = self._time_embed(t)
        x_inp = self.input(x_t)
        h = F.relu(x_inp)

        ## Pass through variable depth MLPRes + FiLM
        # Norm -> Linear -> FiLM -> Act -> Drop -> Linear -> Residual
        for i in range(self.depth):
            y = self.norm1s[i](h)
            y = self.fc1s[i](y)
            y = y * (1 + self.gammas[i](t_embed)) + self.betas[i](t_embed)
            y = F.silu(y)
            y = self.dropouts[i](y)
            y = self.fc2s[i](y)
            h = h + y

        h = F.layer_norm(h, (self.hidden,))
        v = self.output(h)
        return v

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
        width = config["nffm"]["width"]
        
        x0 = sample_normal(num_samples, width)
        ## Change out x0 with data and see if samples correctly
        x0.to(self.device)
        if x0.dim() == 1:
            x0 = x0.unsqueeze(0)
        t0 = 0.0
        t1 = 1.0 - eps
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
    if fname is None:
        fname = "obabel_sample_tensor"
    torch.set_printoptions(profile="full")
    with open(f"{save_dir}/{fname}.txt", "w") as f:
        f.write(str(codes))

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
    t = torch.rand(batch_size, 1)
    return t.clamp(eps, 1 - eps)

