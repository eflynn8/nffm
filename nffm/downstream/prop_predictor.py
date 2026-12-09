from typing import Sequence
import torch
import torch.nn as nn
 
 
## QM9 properties to learn, should match with config property dictionary
QM9_PROPERTIES = [
    "mu", "alpha", "homo", "lumo", "gap",
    "r2", "zpve", "u0", "u298", "h298", "g298", "cv",
]
 

class ResidualMLPBlock(nn.Module):
    """A single residual MLP block: in_dim -> out_dim -> out_dim, with a skip
    connection from the block's input (projected if dimensions differ)."""
 
    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, out_dim)
        self.norm1 = nn.LayerNorm(out_dim)
        self.fc2 = nn.Linear(out_dim, out_dim)
        self.norm2 = nn.LayerNorm(out_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
 
        # Project the skip connection whenever the block changes width.
        self.proj = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.proj(x)
 
        h = self.fc1(x)
        h = self.norm1(h)
        h = self.act(h)
        h = self.dropout(h)
 
        h = self.fc2(h)
        h = self.norm2(h)
 
        out = self.act(h + residual)
        return self.dropout(out)
 
 
class PropertyHead(nn.Module):
    """Small regression head: trunk_dim -> hidden -> 1."""
 
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
 
 
class SinglePropertyPredictor(nn.Module):
    """Residual MLP regressor for exactly one QM9 property.
 
    Each instance owns its own trunk and head; no parameters are shared with
    any other property's model. Meant to be instantiated once per property
    via create_single_property_predictors.
 
    Args:
        input_dim: dimensionality of the (already normalized) input code.
            Fixed at 1024 for this project, but left configurable.
        trunk_widths: widths of this model's own hidden layers, e.g.
            (512, 256). Each entry becomes one ResidualMLPBlock. Since the
            trunk isn't shared, different properties can use different
            trunk_widths if some need more capacity than others.
        head_hidden_dim: hidden width of the final regression head.
        dropout: dropout probability used throughout.
    """
 
    def __init__(
        self,
        input_dim: int = 1024,
        trunk_widths: Sequence[int] = (512, 256),
        head_hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
 
        dims = [input_dim, *trunk_widths]
        self.trunk = nn.ModuleList(
            [
                ResidualMLPBlock(dims[i], dims[i + 1], dropout=dropout)
                for i in range(len(dims) - 1)
            ]
        )
        self.head = PropertyHead(dims[-1], head_hidden_dim, dropout=dropout)
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_dim) tensor of already-normalized code vectors.
 
        Returns:
            (batch, 1) tensor: this model's single property prediction.
        """
        h = x
        for block in self.trunk:
            h = block(h)
        return self.head(h)
 
 
def create_single_property_predictors(config: dict, fabric: object) -> dict:
    """
    Create and compile one independent SinglePropertyPredictor per QM9
    property, each with its own trunk (no parameter sharing across
    properties).
 
    Args:
        config (dict): expects config["decoder"]["code_dim"] (the frozen
            code's dimensionality) and a config["property_predictor"]
            section with trunk_widths, head_hidden_dim, dropout, and
            property_names (each name becomes its own standalone model).
        fabric (object): provides fabric.print(...) for logging.
 
    Returns:
        dict[str, torch.nn.Module]: property name -> compiled model.
    """
    input_dim = config["decoder"]["code_dim"]
    trunk_widths = config["property_predictor"]["trunk_widths"]
    head_hidden_dim = config["property_predictor"]["head_hidden_dim"]
    dropout = config["property_predictor"]["dropout"]
    property_names = config["property_predictor"]["property_names"]
 
    models = {}
    total_params = 0
    for name in property_names:
        model = SinglePropertyPredictor(
            input_dim=input_dim,
            trunk_widths=trunk_widths,
            head_hidden_dim=head_hidden_dim,
            dropout=dropout,
        )
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params += n_params
        fabric.print(f">> {name} predictor has {(n_params / 1e6):.02f}M parameters")
 
        models[name] = torch.compile(model)
 
    fabric.print(
        f">> {len(property_names)} single-property predictors, "
        f"{(total_params / 1e6):.02f}M total parameters"
    )
 
    return models

class NoiseAwareSinglePropertyPredictor(nn.Module):
    """
    Time-based version of SinglePropertyPredictor model that takes in a predicted x1
    from a flow matching model to approximate the codes seen during guided sampling.

    Takes in both sample codes, x, and time step, t.
    """
 
    def __init__(
        self,
        input_dim: int = 1024,
        trunk_widths: Sequence[int] = (512, 256),
        head_hidden_dim: int = 64,
        dropout: float = 0.1,
        time_embed_dim: int = 64,
    ):
        super().__init__()
 
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_embed_dim),
            nn.GELU(),
            nn.Linear(time_embed_dim, input_dim),  # projected to match code dim, added elementwise
        )
 
        dims = [input_dim, *trunk_widths]
        self.trunk = nn.ModuleList(
            [
                ResidualMLPBlock(dims[i], dims[i + 1], dropout=dropout)
                for i in range(len(dims) - 1)
            ]
        )
        self.head = PropertyHead(dims[-1], head_hidden_dim, dropout=dropout)
 
    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, input_dim) code -- possibly a noisy/intermediate
                x1_hat estimate
            t: (batch, 1) time value in [0, 1]
 
        Returns:
            (batch, 1) tensor: this model's single property prediction.
        """
        h = x + self.time_embed(t)
        for block in self.trunk:
            h = block(h)
        return self.head(h)

def create_noise_aware_single_property_predictors(config: dict, fabric: object) -> dict:
    """
    Builds NoiseAwareSinglePropertyPredictor instances; each model
    additionally takes t as an input, so it can be trained on partially
    formed codes

    Expects config["property_predictor"] to have the same keys as the
    non-noise-aware version (trunk_widths, head_hidden_dim, dropout,
    property_names), plus an optional time_embed_dim (defaults to 64,
    matching the class's own default).
    """
    input_dim = config["decoder"]["code_dim"]
    trunk_widths = config["property_predictor"]["trunk_widths"]
    head_hidden_dim = config["property_predictor"]["head_hidden_dim"]
    dropout = config["property_predictor"]["dropout"]
    time_embed_dim = config["property_predictor"].get("time_embed_dim", 64)
    property_names = config["property_predictor"]["property_names"]

    models = {}
    total_params = 0
    for name in property_names:
        model = NoiseAwareSinglePropertyPredictor(
            input_dim=input_dim,
            trunk_widths=trunk_widths,
            head_hidden_dim=head_hidden_dim,
            dropout=dropout,
            time_embed_dim=time_embed_dim,
        )
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params += n_params
        fabric.print(f">> {name} noise-aware predictor has {(n_params / 1e6):.02f}M parameters")

        models[name] = torch.compile(model)

    fabric.print(
        f">> {len(property_names)} noise-aware single-property predictors, "
        f"{(total_params / 1e6):.02f}M total parameters"
    )

    return models
 
 
if __name__ == "__main__":
    # Quick shape sanity check, no fabric/config needed.
    dummy_codes = torch.randn(8, 1024)  # batch of 8, already normalized
 
    single_model = SinglePropertyPredictor(
        input_dim=1024,
        trunk_widths=(512, 256),   # adjust widths/depth here, per property if desired
        head_hidden_dim=64,
        dropout=0.1,
    )
    out = single_model(dummy_codes)
 
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in single_model.parameters()):,}")