import torch
import torch.nn as nn

latent_dim = 128
hidden     = 512
device     = "cuda" if torch.cuda.is_available() else "cpu"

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
    x_dim = config["dset"]["batch_size"]
    code_dim = config["decoder"]["code_dim"]
    model = NFFM(x_dim, code_dim, config, fabric=fabric)

    # n params
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    fabric.print(f">> FuncMol has {(n_params/1e6):.02f}M parameters")

    model = torch.compile(model)

    return model

class NFFM(nn.Module):
    def __init__(self, x_dim, hidden, config: dict, fabric):
        super().__init__()
        self.device = fabric.device

        # simple time encoder (you can replace with Fourier features)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, hidden//4),
            nn.SiLU(),
            nn.Linear(1 if hidden//4 == 0 else hidden//4, hidden//4),
            nn.SiLU(),
        )
        self.flow_matcher = nn.Sequential(
            nn.Linear(x_dim + hidden//4, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, x_dim)  # outputs velocity in R^d
        )

        def forward(self, x_t, t):
            """
            x_t: [B, d]
            t  : [B, 1] in [0,1]
            """
            t_feat = self.time_mlp(t)
            h = torch.cat([x_t, t_feat], dim=-1)
            return self.flow_matcher(h)

# model = NFFM(latent_dim, hidden).to(device)
# optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

def sample_data(batch_size):
    ## Use Dataloader to return batch of codes (maybe normalized?)
    return None

def sample_normal(batch_size):
    return torch.randn(batch_size, latent_dim)

def sample_time(batch_size, eps=1e-4):
    t = torch.rand(batch_size, 1)
    return t.clamp(eps, 1 - eps)

# def train(batch_size=256):
#     model.train()
#     optimizer.zero_grad()

#     x1 = sample_data(batch_size).to(device)
#     x0 = sample_normal(batch_size).to(device)
#     t = sample_time(batch_size).to(device)

#     ## Do interpolation between x1 and x0
#     x_t = (1.0 - t) * x0 + t * x1

#     ## Calculate target velocity
#     v_star = x1 - x0

#     ## Predict velocity with model
#     v_hat = model(x_t, t)

#     ## Calculate loss
#     loss = (v_hat - v_star).pow(2).mean()

#     ## Update model and optimizer
#     loss.backward()
#     torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#     optimizer.step()
#     return loss.item()
