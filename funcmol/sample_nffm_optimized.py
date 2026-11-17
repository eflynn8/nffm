import os
from funcmol.models.nffm import create_nffm, sample_normal, make_molecules
import hydra
import torch
import omegaconf
import torch.nn.functional as F
from funcmol.train_nffm import sample
from funcmol.utils.utils_base import setup_fabric
from funcmol.utils.utils_nf import load_neural_field
from funcmol.utils.utils_fm import load_checkpoint_fm
from funcmol.downstream.prop_predictor import SinglePropertyPredictor, NoiseAwareSinglePropertyPredictor

@hydra.main(config_path="configs", config_name="sample_nffm_opt", version_base=None)
def main(config):
    # Initial setup
    fabric = setup_fabric(config)

    checkpoint_nffm = fabric.load(os.path.join(config["nffm_pretrained_path"], "checkpoint.pth.tar"))
    config_ckpt = checkpoint_nffm["config"]
    for key in config.keys():
        if key in config_ckpt and isinstance(config_ckpt[key], omegaconf.dictconfig.DictConfig):
            config_ckpt[key].update(config[key])
        else:
            config_ckpt[key] = config[key]
    config = config_ckpt
    fabric.print(f"updated config: {config}")

    # load NFFM checkpoint
    with torch.no_grad():
        nffm = create_nffm(config, fabric)
        nffm, code_stats, _ = load_checkpoint_fm(nffm, config["nffm_pretrained_path"], fabric=fabric)
        nffm = fabric.setup_module(nffm)

        nf_checkpoint = fabric.load(os.path.join(config["nf_pretrained_path"], "model.pt"))
        config_nf = nf_checkpoint["config"]
        _, dec = load_neural_field(nf_checkpoint, fabric, config=config_nf)
        dec_module = dec.module if hasattr(dec, "module") else dec
        dec_module.set_code_stats(code_stats)

    # load property predictor
    noisy_training = config.get("noisy_training", False)
    with torch.no_grad():
        checkpoint_prop = fabric.load(os.path.join(config["prop_pretrained_path"], "checkpoint.pth.tar"))
        prop_config = checkpoint_prop["config"]
        if not isinstance(prop_config, omegaconf.dictconfig.DictConfig):
            prop_config = omegaconf.OmegaConf.create(prop_config)

        if "property_predictor" in config and isinstance(config["property_predictor"], omegaconf.dictconfig.DictConfig):
            prop_config["property_predictor"].update(config["property_predictor"])
 
        config["prop_pred_config"] = prop_config
        fabric.print(f"property predictor config: {config['prop_pred_config']}")

        if noisy_training:
            property_model = NoiseAwareSinglePropertyPredictor(
                input_dim=config["prop_pred_config"]["decoder"]["code_dim"],
                trunk_widths=config["prop_pred_config"]["property_predictor"]["trunk_widths"],
                head_hidden_dim=config["prop_pred_config"]["property_predictor"]["head_hidden_dim"],
                dropout=config["prop_pred_config"]["property_predictor"]["dropout"],
                time_embed_dim=config["prop_pred_config"]["property_predictor"].get("time_embed_dim", 64)
            )
        else:
            property_model = SinglePropertyPredictor(
                input_dim=config["prop_pred_config"]["decoder"]["code_dim"],
                trunk_widths=config["prop_pred_config"]["property_predictor"]["trunk_widths"],
                head_hidden_dim=config["prop_pred_config"]["property_predictor"]["head_hidden_dim"],
                dropout=config["prop_pred_config"]["property_predictor"]["dropout"],
            )
        property_model.load_state_dict(checkpoint_prop["state_dicts"][config["property_name"]])
        property_model = fabric.setup_module(property_model)
        property_model.eval()
        for p in property_model.parameters():
            p.requires_grad_(False)
 
        target_stats = checkpoint_prop["target_stats"]
 
    fabric.print(f">> Loaded property predictor for '{config['property_name']}'")

    # ----------------------
    # sample
    fabric.print(">> saving samples in", config["dirname"])
    # sample(funcmol, dec_module, config, fabric)
    property_name = config["property_name"]
    # print(target_stats)
    guidance_scale = config["guidance_scale"]
    print(f"Guidance level: {guidance_scale}")

    spec = [make_guidance_spec(property_name, property_model, target_stats[property_name], config.get("mode", "maximize"))]

    ## Allowing for running just guided or refined
    stage = config.get("stage", "both")  # "guided" | "refine" | "both"
    guidance_scale = config["guidance_scale"]

    if stage in ("guided", "both"):
        x1_hat = guided_sample(nffm, dec_module, config, fabric, spec, guidance_scale=guidance_scale, noisy_training=noisy_training)
        guided_x1_hat_path = config["guided_x1_hat_path"]
        if stage == "guided":
            os.makedirs(os.path.dirname(guided_x1_hat_path), exist_ok=True)
            torch.save(x1_hat.cpu(), guided_x1_hat_path)
            fabric.print(f">> Saved guided x1_hat to {guided_x1_hat_path}")

    if stage in ("refine", "both"):
        if stage == "refine":
            x1_hat = torch.load(config["guided_x1_hat_path"], map_location=fabric.device)
            fabric.print(f">> Loaded guided x1_hat from {config['guided_x1_hat_path']}")
        x1_hat = refine_guided_samples(
            nffm, dec_module, config, fabric, x1_hat,
            t0=config["t0"], num_steps=config["refine_num_steps"]
        )


    # x1_hat = guided_sample(nffm, dec_module, config, fabric, spec, guidance_scale=guidance_scale)
    # x1_hat_again = guided_sample(nffm, dec_module, config, fabric, spec, guidance_scale=10000)
    # x1_hat_again = guided_sample(nffm, dec_module, config, fabric, spec, guidance_scale=100000)
    # x1_hat_again = guided_sample(nffm, dec_module, config, fabric, spec, guidance_scale=1000000)
    # t0_vals = [0.25, 0.50, 0.75]
    
    # x1_hat_ref = refine_guided_samples(nffm, dec_module, config, fabric, x1_hat, t0=config["t0"], num_steps=config["num_steps"])

def make_guidance_spec(name, model, target_stats_entry, mode, value=None, bounds=None, weight=1.0):
    """
    One property's guidance configuration. Pass a list of these into
    sample_molecules -- optimizing multiple properties later just means
    adding more specs to that list; nothing else about the sampling loop
    needs to change.
 
    Args:
        name: property name, for logging.
        model: this property's frozen SinglePropertyPredictor.
        target_stats_entry: (mean, std) for this property, from the same
            target_stats used during training -- needed to convert
            "value"/"bounds" (given in raw QM9 units) into the normalized
            space the model actually predicts in.
        mode:
            "target"   -- steer toward a specific desired raw value
                          (pass value=...).
            "maximize" -- steer the property as high as possible.
            "minimize" -- steer the property as low as possible.
            "range"    -- steer into [low, high] raw units
                          (pass bounds=(low, high)); no push once inside.
        weight: relative strength of this property's guidance, if/when
            combining multiple properties. Ignored with one property.
    """
    return {
        "name": name,
        "model": model,
        "mean": target_stats_entry[0],
        "std": target_stats_entry[1],
        "mode": mode,
        "value": value,
        "bounds": bounds,
        "weight": weight,
    }

def apply_property_guidance(
    x1_hat: torch.Tensor,
    fabric: object,
    guidance_specs: list,
    guidance_scale: float,
) -> torch.Tensor:
    with torch.enable_grad():
        x1_hat_copy = x1_hat.detach().clone().requires_grad_(True)
    
        total_loss = 0.0
        for spec in guidance_specs:
            total_loss = total_loss + spec["weight"] * guidance_loss(spec, x1_hat_copy)

        with torch.no_grad():
            pred_before = guidance_specs[0]["model"](x1_hat_copy).squeeze(-1)
            raw_before = pred_before * guidance_specs[0]["std"] + guidance_specs[0]["mean"]

        # grad = torch.autograd.grad(total_loss, x1_hat_copy)[0]
        fabric.backward(total_loss)
        grad = x1_hat_copy.grad.detach()

    x1_hat_guided = (x1_hat_copy - guidance_scale * grad).detach()
    with torch.no_grad():
        pred_after = guidance_specs[0]["model"](x1_hat_guided).squeeze(-1)
        raw_after = pred_after * guidance_specs[0]["std"] + guidance_specs[0]["mean"]
        fabric.print(
            f"  [{guidance_specs[0]['name']}] "
            f"grad_norm={grad.norm().item():.6f}  "
            f"pred_raw before={raw_before.mean().item():.4f}  "
            f"after={raw_after.mean().item():.4f}  "
            f"delta={(raw_after - raw_before).mean().item():+.4f}"
        )
    
    return grad

def guidance_loss(spec: dict, x1_hat: torch.Tensor) -> torch.Tensor:
    prop_pred_norm = spec["model"](x1_hat).squeeze(-1)

    if spec["mode"] == "target":
        target_norm = (spec["value"] - spec["mean"]) / spec["std"]
        return F.mse_loss(prop_pred_norm, torch.full_like(prop_pred_norm, target_norm))
 
    if spec["mode"] == "maximize":
        return -prop_pred_norm.mean()
 
    if spec["mode"] == "minimize":
        return prop_pred_norm.mean()
 
    if spec["mode"] == "range":
        low_norm = (spec["bounds"][0] - spec["mean"]) / spec["std"]
        high_norm = (spec["bounds"][1] - spec["mean"]) / spec["std"]
        below = F.relu(low_norm - prop_pred_norm)
        above = F.relu(prop_pred_norm - high_norm)
        return (below ** 2 + above ** 2).mean()
 
    raise ValueError(f"Unknown guidance mode: {spec['mode']}")

def apply_property_guidance_noisy(
    x1_hat: torch.Tensor,
    t: torch.Tensor,
    fabric: object,
    guidance_specs: list,
    guidance_scale: float,
) -> torch.Tensor:
    with torch.enable_grad():
        x1_hat_copy = x1_hat.detach().clone().requires_grad_(True)
        total_loss = 0.0
        for spec in guidance_specs:
            total_loss = total_loss + spec["weight"] * guidance_loss_noisy(spec, x1_hat_copy, t)

        with torch.no_grad():
            pred_before = guidance_specs[0]["model"](x1_hat_copy, t).squeeze(-1)
            raw_before = pred_before * guidance_specs[0]["std"] + guidance_specs[0]["mean"]

        fabric.backward(total_loss)
        grad = x1_hat_copy.grad.detach()

    x1_hat_guided = (x1_hat_copy - guidance_scale * grad).detach()
    with torch.no_grad():
        pred_after = guidance_specs[0]["model"](x1_hat_guided, t).squeeze(-1)
        raw_after = pred_after * guidance_specs[0]["std"] + guidance_specs[0]["mean"]
        fabric.print(
            f"  [{guidance_specs[0]['name']}] "
            f"t={t.mean().item():.4f}  "
            f"grad_norm={grad.norm().item():.6f}  "
            f"pred_raw before={raw_before.mean().item():.4f}  "
            f"after={raw_after.mean().item():.4f}  "
            f"delta={(raw_after - raw_before).mean().item():+.4f}"
        )

    return grad

def guidance_loss_noisy(spec: dict, x1_hat: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    prop_pred_norm = spec["model"](x1_hat, t).squeeze(-1)

    if spec["mode"] == "target":
        target_norm = (spec["value"] - spec["mean"]) / spec["std"]
        return F.mse_loss(prop_pred_norm, torch.full_like(prop_pred_norm, target_norm))
 
    if spec["mode"] == "maximize":
        return -prop_pred_norm.mean()
 
    if spec["mode"] == "minimize":
        return prop_pred_norm.mean()
 
    if spec["mode"] == "range":
        low_norm = (spec["bounds"][0] - spec["mean"]) / spec["std"]
        high_norm = (spec["bounds"][1] - spec["mean"]) / spec["std"]
        below = F.relu(low_norm - prop_pred_norm)
        above = F.relu(prop_pred_norm - high_norm)
        return (below ** 2 + above ** 2).mean()
 
    raise ValueError(f"Unknown guidance mode: {spec['mode']}")
    

@torch.no_grad()
def guided_sample(
    model: torch.nn.Module,
    dec_module: torch.nn.Module,
    config: dict,
    fabric: object,
    guidance_specs: list,
    guidance_scale: float = 1.0,
    noisy_training: bool = False,
) -> None:
    model.eval()

    if "guided_out" in config:
        dirname_out = config["guided_out"]
        os.makedirs(dirname_out, exist_ok=True)
    else:
        dirname_out = os.path.join(config["dirname"], "guided_samples")
        os.makedirs(dirname_out, exist_ok=True)

    num_samples = config["num_samples"]
    num_steps = config["num_steps"]
    width = config["decoder"]["code_dim"]
    eps = 1e-4
    t_vals = []

    x0 = sample_normal(num_samples, width)
    if x0.dim() == 1:
        x0 = x0.unsqueeze(0)
    x = x0.to(model.device)

    t0 = 0.0
    t1 = 1.0
    dt = (t1 - t0) / float(num_steps)

    for i in range(num_steps):
        t = t0 + i * dt
        t_batch = torch.full((x.shape[0], 1), t, device=model.device)
        t_vals.append(t)

        ## Predict x1 and guide
        x1_hat = model(x, t_batch)
        # grad = apply_property_guidance(x1_hat, fabric, guidance_specs, guidance_scale)
        ## Calculate velocity field based on x1
        v = (x1_hat - x) / max(1.0 - float(t), eps)
        if noisy_training:
            grad = apply_property_guidance_noisy(x1_hat, t_batch, fabric, guidance_specs, guidance_scale)
        else:
            grad = apply_property_guidance(x1_hat, fabric, guidance_specs, guidance_scale)
        v = v - guidance_scale * grad

        ## Update x based on velocity
        x = x + dt * v

    make_molecules(x, dec_module, dirname_out, config, fabric, fname=f'molecules_{config["property_name"]}_{guidance_scale}_{config["seed"]}.sdf')

    return x


@torch.no_grad()
def refine_guided_samples(
    model: torch.nn.Module,
    dec_module: torch.nn.Module,
    config: dict,
    fabric: object,
    x1_hat: torch.Tensor,
    dt: float = 0.005,
    t0: float = 0,
    num_steps: int = 100
) -> None:
    """
    Samples from the given model and saves the generated samples to the specified directory.

    Args:
        model (torch.nn.Module): The model to sample from.
        dec_module (torch.nn.Module): The decoder module used during sampling.
        config (dict): Configuration dictionary containing parameters such as 'ema_decay' and 'dirname'.
        fabric (object): An object providing utility functions such as 'print'.

    Returns:
        None
    """
    model.eval()

    if "refined_out" in config:
        dirname_out = config["refined_out"]
        os.makedirs(dirname_out, exist_ok=True)
    else:
        dirname_out = os.path.join(config["dirname"], "samples")
        os.makedirs(dirname_out, exist_ok=True)

    num_samples = config["num_samples"]
    eps = 1e-4

    width = config["decoder"]["code_dim"]
    
    t_vals = []

    # x0 = sample_normal(num_samples, width)
    
    # if x0.dim() == 1:
    #     x0 = x0.unsqueeze(0)
    t1 = 1.0
    dt = (t1 - t0) / float(num_steps)
    # num_steps = int((t1 - t0) / dt)

    x = x1_hat.to(model.device)

    for i in range(num_steps):
        # print(f"Step {i}")
        t = t0 + i * dt
        t_batch = torch.full((x.shape[0], 1), t, device=model.device)
        t_vals.append(t)

        ## Predict x1
        x1_hat = model(x, t_batch)

        ## Calculate velocity field based on x1
        v = (x1_hat - x) / max(1.0 - float(t), eps)
        ## Update x based on velocity
        x = x + dt * v
    
    make_molecules(x, dec_module, dirname_out, config, fabric, fname=f'molecules_{config["property_name"]}_{config["guidance_scale"]}_{t0}_{num_steps}_steps_{config["seed"]}.sdf')

    return x

if __name__ == "__main__":
    main()