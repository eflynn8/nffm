import os

import hydra
import omegaconf
import torch

from funcmol.dataset.dataset_code import create_code_loaders
from funcmol.dataset.dataset_field import create_field_loaders
from funcmol.dataset.field_maker import FieldMaker
from funcmol.downstream.prop_predictor import SinglePropertyPredictor
from funcmol.models.nffm import create_nffm
from funcmol.utils.utils_base import setup_fabric
from funcmol.utils.utils_fm import (
    compute_code_stats_offline,
    compute_codes,
    load_checkpoint_fm,
)
from funcmol.utils.utils_nf import infer_codes_occs_batch, load_neural_field, normalize_code


@hydra.main(config_path="../configs", config_name="sample_nffm_opt", version_base=None)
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
        enc, dec = load_neural_field(nf_checkpoint, fabric, config=config_nf)
        dec_module = dec.module if hasattr(dec, "module") else dec
        dec_module.set_code_stats(code_stats)

    # Load property predictors from saved checkpoint
    with torch.no_grad():
        checkpoint_prop = fabric.load(os.path.join(config["prop_pretrained_path"], "checkpoint.pth.tar"))
        prop_config = checkpoint_prop["config"]
        if not isinstance(prop_config, omegaconf.dictconfig.DictConfig):
            prop_config = omegaconf.OmegaConf.create(prop_config)

        if "property_predictor" in config and isinstance(config["property_predictor"], omegaconf.dictconfig.DictConfig):
            prop_config["property_predictor"].update(config["property_predictor"])

        config["prop_pred_config"] = prop_config
        fabric.print(f"property predictor config: {config['prop_pred_config']}")

        property_names = config["prop_pred_config"]["property_predictor"]["property_names"]

        models = {}
        for name in property_names:
            model = SinglePropertyPredictor(
                input_dim=config["prop_pred_config"]["decoder"]["code_dim"],
                trunk_widths=config["prop_pred_config"]["property_predictor"]["trunk_widths"],
                head_hidden_dim=config["prop_pred_config"]["property_predictor"]["head_hidden_dim"],
                dropout=config["prop_pred_config"]["property_predictor"]["dropout"],
            )
            model.load_state_dict(checkpoint_prop["state_dicts"][name])
            model = fabric.setup_module(model)
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
            models[name] = model

        models = torch.nn.ModuleDict(models)
        target_stats = checkpoint_prop["target_stats"]

    test_criterion = torch.nn.L1Loss(reduction="mean")

    fabric.print(f">> Loaded {len(models)} property predictors: {list(models.keys())}")

    # ----------------------
    # Load test dataset
    field_maker = FieldMaker(config, sample_points=False)
    field_maker = field_maker.to(fabric.device)

    if config["on_the_fly"]:
        loader_test = create_field_loaders(config, split="test", fabric=fabric)
        _, code_stats = compute_codes(
            loader_test, enc, config_nf, "test", fabric, config["normalize_codes"],
            field_maker=field_maker, code_stats=None
        )
        loader_train = create_field_loaders(config, split="train", fabric=fabric)
        _, code_stats = compute_codes(
            loader_train, enc, config_nf, "train", fabric, config["normalize_codes"],
            field_maker=field_maker, code_stats=None
        )
        loader_val = create_field_loaders(config, split="val", fabric=fabric)
        _, code_stats = compute_codes(
            loader_val, enc, config_nf, "val", fabric, config["normalize_codes"],
            field_maker=field_maker, code_stats=None
        )
    else:
        loader_test = create_code_loaders(config, split="test", fabric=fabric)
        code_stats = compute_code_stats_offline(loader_test, "test", fabric, config["normalize_codes"])
    dec_module.set_code_stats(code_stats)

    # ----------------------
    test_losses, real_test_losses = evaluate(
        loader_test, enc, dec_module, models, test_criterion, config, target_stats,
        fabric=fabric, field_maker=field_maker,
    )
    train_losses, real_train_losses = evaluate(
        loader_train, enc, dec_module, models, test_criterion, config, target_stats,
        fabric=fabric, field_maker=field_maker,
    )
    val_losses, real_val_losses = evaluate(
        loader_val, enc, dec_module, models, test_criterion, config, target_stats,
        fabric=fabric, field_maker=field_maker,
    )

    fabric.print("\n=== Test set MAE per property ===")
    for name in models.keys():
        fabric.print(
            f"  {name}: normalized_MAE={test_losses[name]:.6f}  raw_MAE={real_test_losses[name]:.6f}"
        )

    fabric.print("\n=== Train set MAE per property ===")
    for name in models.keys():
        fabric.print(
            f"  {name}: normalized_MAE={train_losses[name]:.6f}  raw_MAE={real_train_losses[name]:.6f}"
        )

    fabric.print("\n=== Val set MAE per property ===")
    for name in models.keys():
        fabric.print(
            f"  {name}: normalized_MAE={val_losses[name]:.6f}  raw_MAE={real_val_losses[name]:.6f}"
        )


@torch.no_grad()
def evaluate(
    loader: torch.utils.data.DataLoader,
    enc: torch.nn.Module,
    dec_module: torch.nn.Module,
    models: torch.nn.ModuleDict,
    criterion: torch.nn.Module,
    config: dict,
    stats: dict,
    fabric: object = None,
    field_maker: FieldMaker = None,
) -> tuple:

    for model in models.values():
        model.eval()

    per_model_loss = {name: 0.0 for name in models}
    per_model_loss_real = {name: 0.0 for name in models}
    n_batches = 0

    if not config["on_the_fly"]:
        index = torch.randint(0, loader.dataset.num_augmentations, [1])[0].item()
        loader.dataset.load_codes(index)

    for batch in loader:
        # Moved outside the on_the_fly branch -- previously this was only
        # ever assigned when on_the_fly was True, but is used
        # unconditionally below, which would raise a NameError otherwise.
        props = batch["props"]

        if config["on_the_fly"]:
            codes, _ = infer_codes_occs_batch(
                batch, enc, config, to_cpu=False, field_maker=field_maker,
                code_stats=dec_module.code_stats if config["normalize_codes"] else None
            )
        else:
            codes = normalize_code(batch, dec_module.code_stats)

        property_keys = list(models.keys())
        prop_targets_real = {key: props[key].to(dtype=torch.float32).to(fabric.device) for key in property_keys}
        prop_targets = normalize_targets(prop_targets_real, stats)

        for name, model in models.items():
            pred = model(codes).squeeze(-1)
            pred_real = pred * stats[name][1] + stats[name][0]

            loss = compute_loss(prop_targets[name], pred, criterion)
            loss_real = compute_loss(prop_targets_real[name], pred_real, criterion)

            per_model_loss[name] += loss.item()
            per_model_loss_real[name] += loss_real.item()

        n_batches += 1

    test_losses = {name: per_model_loss[name] / n_batches for name in models}
    real_test_losses = {name: per_model_loss_real[name] / n_batches for name in models}

    return test_losses, real_test_losses


def compute_loss(
    targets: torch.Tensor,
    preds: torch.Tensor,
    criterion: torch.nn.Module,
) -> torch.Tensor:
    return criterion(preds, targets)


def normalize_targets(targets: dict, stats: dict) -> dict:
    """Apply the precomputed mean/std to a batch of raw targets."""
    return {
        name: (targets[name] - stats[name][0]) / stats[name][1]
        for name in targets
    }


if __name__ == "__main__":
    main()