import os
import hydra
import lightning as L
import omegaconf
import torch
from funcmol.models.nffm import create_nffm, sample_normal, make_molecules
from funcmol.utils.utils_base import setup_fabric
from funcmol.dataset.dataset_code import create_code_loaders
from funcmol.dataset.dataset_field import create_field_loaders
from funcmol.downstream.prop_predictor import create_single_property_predictors
from funcmol.utils.utils_fm import load_checkpoint_nffm, compute_code_stats_offline, compute_codes
from funcmol.utils.utils_nf import infer_codes_occs_batch, load_neural_field, normalize_code
from funcmol.dataset.dataset_code import create_code_loaders
from funcmol.dataset.dataset_field import create_field_loaders
from funcmol.dataset.field_maker import FieldMaker
 
from funcmol.downstream.prop_predictor import (
    QM9_PROPERTIES,
    SinglePropertyPredictor,
)
 
 
def load_all_property_models(
    fabric,
    checkpoint_path: str,
    trunk_widths,
    head_hidden_dim: int,
    dropout: float,
    input_dim: int,
):
    """
    Build and load all 12 property models from a combined checkpoint (the
    format produced by save_checkpoint in train_qm9_single_property.py).
 
    Returns:
        (models, target_stats): dict[name -> frozen, eval-mode model], and
        the target_stats dict needed to denormalize predictions.
    """
    state = fabric.load(checkpoint_path)
 
    models = {}
    for name in QM9_PROPERTIES:
        model = SinglePropertyPredictor(
            input_dim=input_dim,
            trunk_widths=trunk_widths,
            head_hidden_dim=head_hidden_dim,
            dropout=dropout,
        )
        model.load_state_dict(state["state_dicts"][name])
        model = fabric.setup_module(model)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        models[name] = model
 
    return models, state["target_stats"]
 
 
@torch.no_grad()
def compute_raw_mae(
    models: dict,
    loader,
    dec_module,
    enc,
    field_maker,
    device: torch.device,
    target_stats: dict,
    config: dict
) -> dict:
    """
    Run every property's model over loader_val and compute unnormalized
    (raw QM9-unit) MAE per property, plus an overall average across
    properties.
 
    Weighted by actual sample count (sum of absolute errors / total
    samples seen), not a naive per-batch average -- correct even if
    loader_val's last batch is a different size than the rest.
 
    Args:
        code_fn: callable(batch) -> (batch_size, code_dim) tensor of
            already-normalized codes, matching whatever you use elsewhere
            to go from a raw batch to model input.
    """
    for model in models.values():
        model.eval()
 
    running_abs_error = {name: 0.0 for name in models}
    n_samples = 0
    if not config["on_the_fly"]:  # and fabric.global_rank == 0:
        index = torch.randint(0, loader.dataset.num_augmentations, [1])[0].item()  # random.randint(0, self.num_augmentations)
        loader.dataset.load_codes(index)

    for batch in loader:

        if config["on_the_fly"]:
            with torch.no_grad():
                props = batch["props"]
                codes, _ = infer_codes_occs_batch(
                    batch, enc, config, to_cpu=False, field_maker=field_maker,
                    code_stats=dec_module.code_stats if config["normalize_codes"] else None
                )
        else:
            codes = normalize_code(batch, dec_module.code_stats)
 
        property_keys = config["property_predictor"]["property_names"]
        prop_targets= {key: props[key].to(dtype=torch.float32) for key in property_keys}

        raw_targets = {name: t.to(device) for name, t in prop_targets.items()}
 
        n_samples += codes.shape[0]
 
        for name, model in models.items():
            pred_norm = model(codes).squeeze(-1)
            mean, std = target_stats[name]
            pred_raw = pred_norm * std + mean
 
            running_abs_error[name] += (pred_raw - raw_targets[name]).abs().sum().item()
 
    return {name: running_abs_error[name] / n_samples for name in models}
 
 
def print_report(mae_raw: dict) -> None:
    print(f"{'property':10s} {'raw MAE':>10s}")
    print("-" * 22)
    for name in QM9_PROPERTIES:
        print(f"{name:10s} {mae_raw[name]:>10.4f}")
    print("-" * 22)
    overall = sum(mae_raw.values()) / len(mae_raw)
    print(f"{'overall':10s} {overall:>10.4f}")
    print()
    print("Compare per-property numbers above against val_mae_raw/{name}")
    print("logged during training, and 'overall' against val_mae_raw --")
    print("close agreement confirms the loaded checkpoint matches what was")
    print("actually trained.")
    print()
    print("Note: plain val_loss / val_loss/{name} logged during training")
    print("are in NORMALIZED-target space, not raw units, so they won't")
    print("match these numbers directly. To compare against those instead,")
    print("normalize the MAE above the same way: (pred_raw - target_raw) / std,")
    print("per property.")

@hydra.main(config_path="../configs", config_name="train_prop_predictor_qm9", version_base=None)
def main(config):
    fabric = setup_fabric(config)
    print("Device: ", fabric.device)

    # field_maker
    field_maker = FieldMaker(config, sample_points=False)
    field_maker = field_maker.to(fabric.device)

    exp_name, dirname = config["exp_name"], config["dirname"]
    if not config["on_the_fly"]:
        codes_dir = config["codes_dir"]
    config = omegaconf.OmegaConf.to_container(config)
    config["exp_name"], config["dirname"] = exp_name, dirname  # TODO: make this better
    if not config["on_the_fly"]:
        config["codes_dir"] = codes_dir
    fabric.print(">> saving experiments in:", config["dirname"])

    ##############################
    # load pretrained neural field
    nf_checkpoint = fabric.load(os.path.join(config["nf_pretrained_path"], "model.pt"))
    enc, dec = load_neural_field(nf_checkpoint, fabric)
    dec_module = dec.module if hasattr(dec, "module") else dec

    ##############################
    # code loaders
    config_nf = nf_checkpoint["config"]
    config_nf["debug"] = config["debug"]
    config_nf["dset"]["batch_size"] = config["dset"]["batch_size"]

    if config["on_the_fly"]:
        loader_train = create_field_loaders(config, split="train", fabric=fabric)
        loader_val = create_field_loaders(config, split="val", fabric=fabric) if fabric.global_rank == 0 else None
        loader_test = create_field_loaders(config, split="test", fabric=fabric) if fabric.global_rank == 0 else None
        _, code_stats = compute_codes(
            loader_train, enc, config_nf, "train", fabric, config["normalize_codes"],
            field_maker=field_maker, code_stats=None
        )
    else:
        loader_train = create_code_loaders(config, split="train", fabric=fabric)
        loader_val = create_code_loaders(config, split="val", fabric=fabric) if fabric.global_rank == 0 else None
        code_stats = compute_code_stats_offline(loader_train, "train", fabric, config["normalize_codes"])
    dec_module.set_code_stats(code_stats)

    models, target_stats = load_all_property_models(
        fabric,
        checkpoint_path=os.path.join(config["prop_pretrained_path"], "checkpoint.pth.tar"),
        trunk_widths=config["property_predictor"]["trunk_widths"],
        head_hidden_dim=config["property_predictor"]["head_hidden_dim"],
        dropout=config["property_predictor"]["dropout"],
        input_dim=config["decoder"]["code_dim"],
    )

    mae_raw = compute_raw_mae(models, loader_test, dec_module, enc, field_maker, fabric.device, target_stats, config)
    print_report(mae_raw)
 
if __name__ == "__main__":
    main()
    
    # Sketch -- replace with your actual config, fabric, loader_val, and
    # code_fn (however you turn a raw batch into normalized codes elsewhere).
    #
    # config = omegaconf.OmegaConf.load("configs/property_predictor.yaml")
    # fabric = L.Fabric(accelerator="cuda" if torch.cuda.is_available() else "cpu")
    # fabric.launch()
    #
    # models, target_stats = load_all_property_models(
    #     fabric,
    #     checkpoint_path=os.path.join(config["dirname"], "property_predictor_checkpoint.pth.tar"),
    #     trunk_widths=config["property_predictor"]["trunk_widths"],
    #     head_hidden_dim=config["property_predictor"]["head_hidden_dim"],
    #     dropout=config["property_predictor"]["dropout"],
    #     input_dim=config["decoder"]["code_dim"],
    # )
    #
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # mae_raw = compute_raw_mae(models, loader_val, code_fn, device, target_stats, config)
    # print_report(mae_raw)
    # pass