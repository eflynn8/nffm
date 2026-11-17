import os
import sys
import time
from funcmol.dataset.field_maker import FieldMaker
import hydra
import itertools
import omegaconf
import torch
import torch.nn as nn
import torchmetrics

from funcmol.models.nffm import make_molecules

from funcmol.models.adamw import AdamW
from funcmol.utils.utils_base import setup_fabric
from funcmol.utils.utils_nf import infer_codes_occs_batch, load_neural_field, normalize_code
from funcmol.dataset.dataset_code import create_code_loaders
from funcmol.dataset.dataset_field import create_field_loaders
from funcmol.downstream.prop_predictor import create_single_property_predictors, create_noise_aware_single_property_predictors
from funcmol.models.nffm import create_nffm, sample_normal, sample_time
from funcmol.utils.utils_fm import (
    add_noise_to_code, load_checkpoint_nffm, load_checkpoint_fm, log_metrics,
    compute_code_stats_offline, compute_codes
)

@hydra.main(config_path="../configs", config_name="train_prop_qm9", version_base=None)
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
        _, code_stats = compute_codes(
            loader_train, enc, config_nf, "train", fabric, config["normalize_codes"],
            field_maker=field_maker, code_stats=None
        )
    else:
        loader_train = create_code_loaders(config, split="train", fabric=fabric)
        loader_val = create_code_loaders(config, split="val", fabric=fabric) if fabric.global_rank == 0 else None
        code_stats = compute_code_stats_offline(loader_train, "train", fabric, config["normalize_codes"])
    dec_module.set_code_stats(code_stats)

    config["num_iterations"] = config["num_epochs"] * len(loader_train)

    # ##### DEBUGGING #########
    # if not config["on_the_fly"]:  # and fabric.global_rank == 0:
    #     index = torch.randint(0, loader_train.dataset.num_augmentations, [1])[0].item()  # random.randint(0, self.num_augmentations)
    #     loader_train.dataset.load_codes(index)

    # for batch in loader_train:

    #     if config["on_the_fly"]:
    #         with torch.no_grad():
    #             props = batch["props"]
    #             ## TODO: Make tensor (batch size, 12) to hold QM9 properties and compare against model output
    #             codes, _ = infer_codes_occs_batch(
    #                 batch, enc, config, to_cpu=False, field_maker=field_maker,
    #                 code_stats=dec_module.code_stats if config["normalize_codes"] else None
    #             )
    #     else:
    #         codes = normalize_code(batch, dec_module.code_stats)

    # x1 = codes

    ##############################
    ## create model, optimizer, criterion, metrics

    # models = create_single_property_predictors(config, fabric)
    noisy_training = "noisy_training" in config and config["property_predictor"]["noisy_training"]
    print("Noisy Training: ", noisy_training)
    ## TODO Remove once the statement evaluates correctly
    noisy_training = True
    if noisy_training:
        models = nn.ModuleDict(create_noise_aware_single_property_predictors(config, fabric))
        models = {name: fabric.setup_module(model) for name, model in models.items()}
    else:
        models = nn.ModuleDict(create_single_property_predictors(config, fabric))
        models = {name: fabric.setup_module(model) for name, model in models.items()}
    # models.to(fabric.device)
    criterion = torch.nn.MSELoss(reduction="mean")
    val_criterion = torch.nn.L1Loss(reduction="mean")
    optimizer = AdamW( itertools.chain(*(model.parameters() for model in models.values())), lr=config["lr"], weight_decay=config["wd"])
    optimizer.zero_grad()
    optimizer = fabric.setup_optimizers(optimizer)
    
    # models, optimizer = fabric.setup(models, optimizer)

    ## Initialize flow matching model for noisy training
    if noisy_training:
        checkpoint_nffm = fabric.load(os.path.join(config["nffm_pretrained_path"], "checkpoint.pth.tar"))
        config_ckpt = checkpoint_nffm["config"]
        for key in config.keys():
            if key in config_ckpt and isinstance(config_ckpt[key], omegaconf.dictconfig.DictConfig):
                config_ckpt[key].update(config[key])
            else:
                config_ckpt[key] = config[key]
        config = config_ckpt
        fabric.print(f"updated config: {config}")
    
        # load checkpoint
        with torch.no_grad():
            nffm = create_nffm(config, fabric)
            nffm, code_stats, _ = load_checkpoint_fm(nffm, config["nffm_pretrained_path"], fabric=fabric)
            nffm = fabric.setup_module(nffm)

    ##############################
    # metrics
    metrics = torchmetrics.MeanMetric().to(fabric.device)
    metrics_val = torchmetrics.MeanMetric(sync_on_compute=False).to(fabric.device)

    ##############################
    # Calculate training data statistics for all properties
    prop_stats = compute_target_stats(loader_train, config["property_predictor"]["property_names"])

    ##############################
    # start training
    fabric.print(">> start training the property predictor", config["exp_name"])
    best_res = 1e10
    acc_iter = 0

    ##### DEBUGGING #########
    # for batch in loader_train:
    #     if config["on_the_fly"]:
    #         with torch.no_grad():
    #             single_batch = {k: (v[0:1] if not isinstance(v, dict) else {k2: v2[0:1] for k2, v2 in v.items()}) for k, v in batch.items()}
    #             props = single_batch["props"]
    #             codes, _ = infer_codes_occs_batch(
    #                 single_batch, enc, config, to_cpu=False, field_maker=field_maker,
    #                 code_stats=dec_module.code_stats if config["normalize_codes"] else None
    #             )
    #     else:
    #         codes = normalize_code(single_batch, dec_module.code_stats)
    #     break
    # single_codes = codes
    # single_props = props

    for epoch in range(0, config["num_epochs"]):
        t0 = time.time()

        train_losses, acc_iter = train(
            loader_train,
            enc,
            dec_module,
            models,
            criterion,
            optimizer,
            metrics,
            noisy_training,
            config,
            prop_stats,
            acc_iter,
            fabric,
            flow_model=nffm,
            field_maker=field_maker
        )

        val_losses = None
        real_val_losses = None
        do_val = True
        if (epoch + 1) % 5 == 0 and do_val:
            with fabric.rank_zero_first():
                if fabric.global_rank == 0:
                    val_losses, real_val_losses = eval(
                        loader_val,
                        enc,
                        dec_module,
                        models,
                        val_criterion,
                        optimizer,
                        metrics,
                        noisy_training,
                        config,
                        prop_stats,
                        acc_iter,
                        fabric,
                        flow_model=nffm,
                        field_maker=field_maker
                    )
        # save
        if ((epoch + 1) % config["save_every"] == 0 or epoch == config["num_epochs"] - 1) and epoch != 0:
            state = {
                "epoch": epoch,
                "config": config,
                "state_dicts": {name: model.state_dict() for name, model in models.items()},
                "optimizer": optimizer.state_dict(),
                "target_stats": prop_stats,
            }
            fabric.save(os.path.join(config["dirname"], "checkpoint.pth.tar"), state)

        # log metrics
        # log_metrics(
        #     config["exp_name"],
        #     epoch,
        #     train_loss,
        #     val_loss,
        #     best_res,
        #     time.time() - t0,
        #     fabric,
        # )

        if config["wandb"]:
            fabric.log_dict(build_log_dict(epoch, train_losses, real_val_losses))


def train(
    loader: torch.utils.data.DataLoader,
    enc: torch.nn.Module,
    dec_module: torch.nn.Module,
    models: torch.nn.ModuleDict,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    metrics: torchmetrics.MeanMetric,
    noisy_training: bool,
    config: dict,
    stats: dict,
    acc_iter: int = 0,
    fabric: object = None,
    field_maker: FieldMaker=None,
    flow_model: torch.nn.Module=None,
) -> tuple:
    metrics.reset()
    for model in models.values():
        model.train()
    # models.train()
    # optimizer.zero_grad()

    batch_size = config["dset"]["batch_size"]
    latent_dim = config["decoder"]["code_dim"]
    per_model_loss = {name: 0.0 for name in models}
    n_batches = 0

    if not config["on_the_fly"]:  # and fabric.global_rank == 0:
        index = torch.randint(0, loader.dataset.num_augmentations, [1])[0].item()  # random.randint(0, self.num_augmentations)
        loader.dataset.load_codes(index)

    start = time.time()
    for batch in loader:
        adjust_learning_rate(optimizer, acc_iter, config)
        acc_iter += 1

        if config["on_the_fly"]:
            with torch.no_grad():
                props = batch["props"]
                codes, _ = infer_codes_occs_batch(
                    batch, enc, config, to_cpu=False, field_maker=field_maker,
                    code_stats=dec_module.code_stats if config["normalize_codes"] else None
                )
        else:
            codes = normalize_code(batch, dec_module.code_stats)

        ## Make properties dict
        property_keys = config["property_predictor"]["property_names"]
        prop_targets= {key: props[key].to(dtype=torch.float32) for key in property_keys}
        prop_targets_raw = {name: t.to(fabric.device) for name, t in prop_targets.items()}
        prop_targets = normalize_targets(prop_targets_raw, stats)
        # columns = [batch[key].to(dtype=torch.float32) for key in property_keys]
        # prop_targets = torch.stack(columns, dim=1)

        total_loss = 0.0
        
        if noisy_training:
            x0 = sample_normal(batch_size, latent_dim).to(model.device)
            t = float(torch.empty(1).uniform_(config["property_predictor"]["t_min"], config["property_predictor"]["t_max"]).item())
            x_t = (1 - t) * x0 + t * codes
            t_batch = torch.full((batch_size, 1), t, device=model.device)
            x1_hat = flow_model(x_t, t_batch)
            # print("X1 hat size: ", x1_hat.size())

        for name, model in models.items():
            if noisy_training:
                pred = model(x1_hat, t_batch).squeeze(-1)
            else:
                pred = model(codes).squeeze(-1)
            loss = compute_loss(prop_targets[name], pred, criterion)
            total_loss += loss
            per_model_loss[name] += loss.item()

        optimizer.zero_grad()
        fabric.backward(total_loss)
        optimizer.step()
        metrics.update(total_loss)

        n_batches += 1

    end = time.time()
    print(f"Time for epoch: {end - start}s")

    # if epoch == 1000:
    #     print(codes)
    #     print(prop_targets)

    #     print(models["mu"] is models["cv"])
    #     print(id(next(models["mu"].parameters())) == id(next(models["cv"].parameters())))
    #     for name, model in models.items():
        
    #         first_param = next(model.parameters())
    #         grad_norm = None if first_param.grad is None else first_param.grad.norm().item()

    #         print(
    #             f"{name:8s}  raw_target={prop_targets_raw[name].item(): .4f}  "
    #             f"target_norm={prop_targets[name].item(): .4f}  "
    #             f"pred={pred.item(): .4f}  "
    #             f"loss={loss.item(): .4f}  "
    #             f"grad_norm={grad_norm}"
    #         )

    return {name: per_model_loss[name] / n_batches for name in models}, acc_iter

@torch.no_grad()
def eval(loader: torch.utils.data.DataLoader,
    enc: torch.nn.Module,
    dec_module: torch.nn.Module,
    models: torch.nn.ModuleDict,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    metrics: torchmetrics.MeanMetric,
    noisy_training:bool,
    config: dict,
    stats: dict,
    acc_iter: int = 0,
    fabric: object = None,
    flow_model=None,
    field_maker: FieldMaker=None
) -> tuple:

    for model in models.values():
        model.eval()

    batch_size = config["dset"]["batch_size"]
    latent_dim = config["decoder"]["code_dim"]

    per_model_loss = {name: 0.0 for name in models}
    per_model_loss_real = {name: 0.0 for name in models}
    n_batches = 0
    
    if not config["on_the_fly"]:  # and fabric.global_rank == 0:
        index = torch.randint(0, loader.dataset.num_augmentations, [1])[0].item()  # random.randint(0, self.num_augmentations)
        loader.dataset.load_codes(index)

    for batch_idx, batch in enumerate(loader):

        if config["on_the_fly"]:
            with torch.no_grad():
                props = batch["props"]
                codes, _ = infer_codes_occs_batch(
                    batch, enc, config, to_cpu=False, field_maker=field_maker,
                    code_stats=dec_module.code_stats if config["normalize_codes"] else None
                )
        else:
            codes = normalize_code(batch, dec_module.code_stats)

        ## Make properties dict
        property_keys = config["property_predictor"]["property_names"]
        prop_targets= {key: props[key].to(dtype=torch.float32) for key in property_keys}
        prop_targets_real = {name: t.to(fabric.device) for name, t in prop_targets.items()}
        prop_targets = normalize_targets(prop_targets_real, stats)

        if noisy_training:
            # x0 = sample_normal(batch_size, latent_dim).to(model.device)
            # t = float(torch.empty(1).uniform_(config["property_predictor"]["t_min"], config["property_predictor"]["t_max"]).item())
            # x_t = (1 - t) * x0 + t * codes
            # t_batch = torch.full((batch_size, 1), t, device=model.device)
            # x1_hat = flow_model(x_t, t_batch)
            
            ## New Version:
            gen = torch.Generator(device=model.device).manual_seed(config["seed"] + batch_idx)
            x0 = torch.randn(batch_size, latent_dim, generator=gen, device=model.device)
            t = float(torch.empty(1, device=model.device).uniform_(
                config["property_predictor"]["t_min"], config["property_predictor"]["t_max"], generator=gen
            ).item())
            x_t = (1 - t) * x0 + t * codes
            t_batch = torch.full((batch_size, 1), t, device=model.device)
            x1_hat = flow_model(x_t, t_batch)

        for name, model in models.items():
            if noisy_training:
                pred = model(x1_hat, t_batch).squeeze(-1)
            else:
                pred = model(codes).squeeze(-1)
            pred_real = pred * stats[name][1] + stats[name][0]
            loss = compute_loss(prop_targets[name], pred, criterion)
            loss_real = compute_loss(prop_targets_real[name], pred_real, criterion)

            per_model_loss[name] += loss.item()
            per_model_loss_real[name] += loss_real.item()

        n_batches += 1
        val_losses = {name: per_model_loss[name] / n_batches for name in models}
        real_val_losses = {name: per_model_loss_real[name] / n_batches for name in models}

    return val_losses, real_val_losses

def compute_target_stats(loader, property_keys):
    """Run once over the training set to get per-property mean/std."""
    all_targets = {name: [] for name in property_keys}
    for batch in loader:
        for name in property_keys:
            all_targets[name].append(batch["props"][name])

    stats = {}
    for name, values in all_targets.items():
        values = torch.cat(values).float()
        stats[name] = (values.mean().item(), values.std().item())
    return stats


def normalize_targets(targets: dict, stats: dict) -> dict:
    """Apply the precomputed mean/std to a batch of raw targets."""
    return {
        name: (targets[name] - stats[name][0]) / stats[name][1]
        for name in targets
    }

def compute_loss(
    targets: torch.Tensor,
    preds: torch.Tensor,
    criterion: torch.nn.Module,
) -> torch.Tensor:
    """
    Computes the loss between the predicted outputs of the model based on x_t and t and the target endpoint, x1.
    Args:
        x1 (torch.Tensor): The target endpoint tensor with the true codes.
        xt (torch.Tensor): The input tensor to be fed into the model.
        t (torch.Tensor): The time at which to predict from.
        model (torch.nn.Module): The neural network model used for prediction.
        criterion (torch.nn.Module): The loss function used to compute the loss.
    Returns:
        torch.Tensor: The computed loss value.
    """
    return criterion(preds, targets)


def adjust_learning_rate(optimizer: torch.optim.Optimizer, iteration: int, config: dict) -> float:
    """
    Adjusts the learning rate based on the current iteration and configuration.

    Args:
        optimizer (torch.optim.Optimizer): The optimizer object.
        iteration (int): The current iteration.
        config (dict): The configuration dictionary containing the learning rate and other parameters.

    Returns:
        float: The adjusted learning rate.
    """
    if config["use_lr_schedule"] <= 0:
        return config["lr"]
    else:
        if iteration < config["num_warmup_iter"]:
            lr_ratio = config["lr"] * float((iteration + 1) / config["num_warmup_iter"])
        else:
            # decay proportionally with the square root of the iteration
            lr_ratio = 1 - (iteration - config["num_warmup_iter"] + 1) / (config["num_iterations"] - config["num_warmup_iter"] + 1)
            lr_ratio = lr_ratio ** .5
        lr = config["lr"] * lr_ratio
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        return lr

def build_log_dict(epoch: int, train_losses: dict, val_losses: dict) -> dict:
    """
    Build a flat dict of scalars for fabric.log_dict, matching the
    "trainer/global_step" + flat-key convention already in use.
 
    Includes one entry per property under train_loss/{name} and
    val_loss/{name} -- most loggers (wandb included) group any keys sharing
    a "/" prefix into the same panel, so each property gets its own plot
    automatically. Also includes overall train_loss/val_loss, averaged
    across all 12 properties, matching your existing top-level key names.
 
    Args:
        epoch: current epoch, logged as trainer/global_step.
        train_losses: dict[name -> float], as returned by train_one_epoch.
        val_losses: dict[name -> float], as returned by evaluate.
 
    Returns:
        dict[str, float]: ready to pass straight to fabric.log_dict(...).
    """
    train_loss = sum(train_losses.values()) / len(train_losses)
    if val_losses is not None:
        val_loss = sum(val_losses.values()) / len(val_losses)
    else:
        val_loss = None
    log_dict = {
        "trainer/global_step": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
    }
 
    for name, loss in train_losses.items():
        log_dict[f"train_loss/{name}"] = loss
    if val_losses is not None:
        for name, loss in val_losses.items():
            log_dict[f"val_loss/{name}"] = loss
 
    return log_dict


if __name__ == "__main__":
    main()

    

