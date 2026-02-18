import os
import sys
import time
from funcmol.dataset.field_maker import FieldMaker
import hydra
from omegaconf import OmegaConf
import torch
import torchmetrics

from funcmol.models.funcmol import create_funcmol
from funcmol.models.nffm import create_nffm, sample_data, sample_normal, sample_time, make_molecules
from funcmol.utils.utils_fm import (
    add_noise_to_code, load_checkpoint_fm, log_metrics,
    compute_code_stats_offline, compute_codes
)
from funcmol.models.adamw import AdamW
from funcmol.models.ema import ModelEma
from funcmol.utils.utils_base import setup_fabric
from funcmol.utils.utils_nf import infer_codes_occs_batch, load_neural_field, normalize_code
from funcmol.utils.sample_metrics import eval_train_samples, eval_unbound_atoms
from funcmol.utils.debug_tools import plot_codes_umap, plot_loss_over_sample
from funcmol.dataset.dataset_code import create_code_loaders
from funcmol.dataset.dataset_field import create_field_loaders


@hydra.main(config_path="configs", config_name="train_fm_qm9", version_base=None)
def main(config):
    fabric = setup_fabric(config)

    # field_maker
    field_maker = FieldMaker(config, sample_points=False)
    field_maker = field_maker.to(fabric.device)

    exp_name, dirname = config["exp_name"], config["dirname"]
    if not config["on_the_fly"]:
        codes_dir = config["codes_dir"]
    config = OmegaConf.to_container(config)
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
        # loader_val = create_field_loaders(config, split="val", fabric=fabric) if fabric.global_rank == 0 else None
        _, code_stats = compute_codes(
            loader_train, enc, config_nf, "train", fabric, config["normalize_codes"],
            field_maker=field_maker, code_stats=None
        )
    else:
        loader_train = create_code_loaders(config, split="train", fabric=fabric)
        # loader_val = create_code_loaders(config, split="val", fabric=fabric) if fabric.global_rank == 0 else None
        code_stats = compute_code_stats_offline(loader_train, "train", fabric, config["normalize_codes"])
    dec_module.set_code_stats(code_stats)

    config["num_iterations"] = config["num_epochs"] * len(loader_train)

    ##############################
    # create Funcmol, optimizer, criterion, EMA, metrics
    # funcmol = create_funcmol(config, fabric)
    nffm = create_nffm(config, fabric)
    criterion = torch.nn.MSELoss(reduction="sum")
    optimizer = AdamW(nffm.parameters(), lr=config["lr"], weight_decay=config["wd"])
    optimizer.zero_grad()

    with torch.no_grad():
        nffm_ema = ModelEma(nffm, decay=config["ema_decay"])
        nffm_ema = torch.compile(nffm_ema)

    if config["reload_model_path"] is not None:
        fabric.print(f">> loading checkpoint from {config['reload_model_path']}")
        nffm, optimizer, code_stats = load_checkpoint_fm(nffm, config["reload_model_path"], optimizer, fabric=fabric)
        dec_module.set_code_stats(code_stats)
        # with torch.no_grad():
        #     if config["reload_model_path"] is not None:
        #         funcmol_ema, _ = load_checkpoint_fm(funcmol_ema, config["reload_model_path"], fabric=fabric)
    nffm, optimizer = fabric.setup(nffm, optimizer)

    ##############################
    # metrics
    metrics = torchmetrics.MeanMetric().to(fabric.device)
    metrics_val = torchmetrics.MeanMetric(sync_on_compute=False).to(fabric.device)

    ##############################
    # start training
    fabric.print(">> start training the flow matcher", config["exp_name"])
    best_res = 1e10
    acc_iter = 0

    for epoch in range(0, config["num_epochs"]):
        t0 = time.time()

        do_sample = False
        if (epoch + 1) % 10 == 0:
            do_sample = True
        
        # debug_x0 = None
        # debug_x1 = None
        # debug_t = None

        # train
        # train_loss, acc_iter = train_flow_matcher(
        #     loader_train,
        #     enc,
        #     dec_module,
        #     nffm,
        #     criterion,
        #     optimizer,
        #     metrics,
        #     config,
        #     do_sample,
        #     nffm_ema,
        #     acc_iter,
        #     fabric,
        #     field_maker=field_maker
        # )
        train_loss, acc_iter, debug_x0, debug_x1, debug_t, t0_loss = train_flow_matcher_endpoint(
            loader_train,
            enc,
            dec_module,
            nffm,
            criterion,
            optimizer,
            metrics,
            config,
            do_sample,
            nffm_ema,
            acc_iter,
            fabric,
            field_maker=field_maker
        )

        # eval
        ## TODO: Fix that val_flow_matcher_endpoint doesn't work
        val_loss = None
        do_val = False
        # if (epoch + 1) % 5 == 0 and do_val:
        #     with fabric.rank_zero_first():
        #         if fabric.global_rank == 0:
        #             val_loss = val_flow_matcher_endpoint(
        #                 loader_val,
        #                 enc,
        #                 dec_module,
        #                 nffm_ema,
        #                 criterion,
        #                 metrics_val,
        #                 config,
        #                 field_maker=field_maker
        #             )
        #             if val_loss < best_res:
        #                 best_res = val_loss

        # sample and save
        avg_frac_unbound = None
        sample_loss = None
        sample_t = None
        if ((epoch + 1) % config["sample_every"] == 0 or epoch == config["num_epochs"] - 1) and epoch != 0:
            with fabric.rank_zero_first():
                if fabric.global_rank == 0:
                    # try:
                    ## TODO: Remove loader from signature
                    sample_loss, sample_t = sample(nffm,loader_train, dec_module, config, fabric, debug_x0, debug_x1, debug_t, epoch)
                    avg_frac_unbound = eval_unbound_atoms(os.path.join(config["dirname"], "samples"))
                        # sample(nffm, dec_module, config, fabric)
                    # except Exception as e:
                    #     fabric.print(f"Error during sampling: {e}")
            # save
            state = {
                "epoch": epoch + 1,
                "config": config,
                "state_dict_ema": nffm_ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "code_stats": dec_module.code_stats
            }
            fabric.save(os.path.join(config["dirname"], "checkpoint.pth.tar"), state)


        # log metrics
        log_metrics(
            config["exp_name"],
            epoch,
            train_loss,
            val_loss,
            best_res,
            time.time() - t0,
            fabric,
        )

        if config["wandb"]:
            fabric.log_dict({
                "trainer/global_step": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "avg_frac_unbound": avg_frac_unbound,
                "sample_loss": sample_loss,
                "sample_t": sample_t,
                "t0_loss": t0_loss
            })

def train_flow_matcher(
    loader: torch.utils.data.DataLoader,
    enc: torch.nn.Module,
    dec_module: torch.nn.Module,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    metrics: torchmetrics.MeanMetric,
    config: dict,
    do_sample: bool = False,
    model_ema: ModelEma=None,
    acc_iter: int = 0,
    fabric: object = None,
    field_maker: FieldMaker=None,
) -> tuple:
    metrics.reset()
    model.train()
    optimizer.zero_grad()

    batch_size = config["dset"]["batch_size"]
    latent_dim = config["decoder"]["code_dim"]

    if not config["on_the_fly"]:  # and fabric.global_rank == 0:
        # index = torch.randint(0, loader.dataset.num_augmentations, [1])[0].item()  # random.randint(0, self.num_augmentations)
        ## TODO: Change back
        index = 0
        loader.dataset.load_codes(index)

    for batch in loader:
        adjust_learning_rate(optimizer, acc_iter, config)
        acc_iter += 1

        if config["on_the_fly"]:
            with torch.no_grad():
                codes, _ = infer_codes_occs_batch(
                    batch, enc, config, to_cpu=False, field_maker=field_maker,
                    code_stats=dec_module.code_stats if config["normalize_codes"] else None
                )
        else:
            codes = normalize_code(batch, dec_module.code_stats)
    
        x1 = codes
        x0 = sample_normal(batch_size, latent_dim).to(model.device)
        t = sample_time(batch_size).to(model.device)

        ## Do interpolation between x1 and x0
        x_t = (1.0 - t) * x0 + t * x1

        ## Calculate target velocity
        v_star = x1 - x0

        ## Predict velocity with model
        v_hat = model(x_t, t)

        ## Calculate loss
        loss = (v_hat - v_star).pow(2).mean()

        ## Update model and optimizer

        optimizer.zero_grad()
        fabric.backward(loss)
        optimizer.step()

        model_ema.update(model)
        metrics.update(loss)

    return metrics.compute().item(), acc_iter

def train_flow_matcher_endpoint(
    loader: torch.utils.data.DataLoader,
    enc: torch.nn.Module,
    dec_module: torch.nn.Module,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    metrics: torchmetrics.MeanMetric,
    config: dict,
    do_sample: bool = False,
    model_ema: ModelEma=None,
    acc_iter: int = 0,
    fabric: object = None,
    field_maker: FieldMaker=None,
) -> tuple:
    metrics.reset()
    model.train()
    optimizer.zero_grad()

    batch_size = config["dset"]["batch_size"]
    latent_dim = config["decoder"]["code_dim"]

    debug_x0, debug_x1, debug_t = None, None, None

    if not config["on_the_fly"]:  # and fabric.global_rank == 0:
        index = torch.randint(0, loader.dataset.num_augmentations, [1])[0].item()  # random.randint(0, self.num_augmentations)
        ## TODO: Change back
        # index = 0
        loader.dataset.load_codes(index)

    for batch in loader:
        adjust_learning_rate(optimizer, acc_iter, config)
        acc_iter += 1

        if config["on_the_fly"]:
            with torch.no_grad():
                codes, _ = infer_codes_occs_batch(
                    batch, enc, config, to_cpu=False, field_maker=field_maker,
                    code_stats=dec_module.code_stats if config["normalize_codes"] else None
                )
        else:
            codes = normalize_code(batch, dec_module.code_stats)
    
        # x1 = codes.unsqueeze(0)
        x1 = codes
        x0 = sample_normal(batch_size, latent_dim).to(model.device)
        t = sample_time(batch_size).to(model.device)
        ## TODO: Change back, for debugging, making all ts the same
        # t = torch.full((batch_size, 1), 0.0000, device=model.device)

        ## Do interpolation between x1 and x0
        x_t = (1.0 - t) * x0 + t * x1
        # x_t = (1.0 - t) * x1 + t * x0

        ## Calculate target velocity
        # v_star = x1 - x0

        ## Predict x1 with model based on xt and t
        x1_hat = model(x_t, t)

        ## Calculate loss
        ## Use MSE from pytorch
        loss = torch.square(x1_hat - x1).mean()

        ## Update model and optimizer

        optimizer.zero_grad()
        fabric.backward(loss)
        optimizer.step()

        model_ema.update(model)
        metrics.update(loss)

    if loss < 0.24:
        debug_x1 = x1
        debug_x0 = x0
        debug_t = t
        
    if do_sample:
        ## TODO: Put back try/except
        # try:
        fabric.print(">>Sampling during training")
        ## Convert x1_hat and x1 to molecules and output
        dirname_out = os.path.join(config["dirname"], "samples")
        os.makedirs(dirname_out, exist_ok=True)
        make_molecules(x1, dec_module, dirname_out, config, fabric, fname="molecules_obabel_data.sdf")
        make_molecules(x1_hat, dec_module, dirname_out, config, fabric, fname="molecules_obabel_pred.sdf")
    
    with torch.no_grad():
        fabric.print(">>Predict x1 for t=0 starting from x0 in train")
        t = torch.full((batch_size, 1), 0.0000, device=model.device)
        x_t = (1.0 - t) * x0 + t * x1

        x1_hat = model(x_t, t)
        t0_loss = torch.square(x1_hat - x1).mean()

        # fabric.print(">>Evaluating predictions vs data")
        # eval_train_samples(dirname_out)

    #     if loss < 0.24:
    #         x1_np = x1.detach().cpu().numpy()
    #         x1_hat_np = x1_hat.detach().cpu().numpy()
    #         plot_codes_umap(x1_np, x1_hat_np, filename=f"UMAP_Train_{loss}.png")

    #     # except Exception as e:
    #     #     fabric.print(f"Error during sampling at training: {e}")
    #         # sys.exit(1)
    
    return metrics.compute().item(), acc_iter, debug_x0, debug_x1, debug_t, t0_loss

def train_denoiser(
    loader: torch.utils.data.DataLoader,
    enc: torch.nn.Module,
    dec_module: torch.nn.Module,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    metrics: torchmetrics.MeanMetric,
    config: dict,
    model_ema: ModelEma=None,
    acc_iter: int = 0,
    fabric: object = None,
    field_maker: FieldMaker=None
) -> tuple:
    """
    Train a denoising model using the provided data loader, model, and training configuration.

    Args:
        loader (torch.utils.data.DataLoader): DataLoader for the training data.
        enc (torch.nn.Module): Encoder module.
        dec_module (torch.nn.Module): Decoder module.
        model (torch.nn.Module): The denoising model to be trained.
        criterion (torch.nn.Module): Loss function.
        optimizer (torch.optim.Optimizer): Optimizer for model parameters.
        metrics (torchmetrics.MeanMetric): Metric to track the training performance.
        config (dict): Configuration dictionary containing training parameters.
        model_ema (ModelEma, optional): Exponential moving average model. Defaults to None.
        acc_iter (int, optional): Accumulated iteration count. Defaults to 0.
        fabric (object, optional): Fabric object for distributed training. Defaults to None.
        field_maker (FieldMaker, optional): FieldMaker object for generating fields. Defaults to None.

    Returns:
        tuple: A tuple containing the computed metric value and the updated accumulated iteration count.
    """
    metrics.reset()
    model.train()

    if not config["on_the_fly"]:  # and fabric.global_rank == 0:
        index = torch.randint(0, loader.dataset.num_augmentations, [1])[0].item()  # random.randint(0, self.num_augmentations)
        loader.dataset.load_codes(index)

    for batch in loader:
        adjust_learning_rate(optimizer, acc_iter, config)
        acc_iter += 1

        if config["on_the_fly"]:
            with torch.no_grad():
                codes, _ = infer_codes_occs_batch(
                    batch, enc, config, to_cpu=False, field_maker=field_maker,
                    code_stats=dec_module.code_stats if config["normalize_codes"] else None
                )
        else:
            codes = normalize_code(batch, dec_module.code_stats)

        smooth_codes = add_noise_to_code(codes, smooth_sigma=config["smooth_sigma"])
        loss = compute_loss(codes, smooth_codes, model, criterion)

        optimizer.zero_grad()
        fabric.backward(loss)
        optimizer.step()

        model_ema.update(model)
        metrics.update(loss)

    return metrics.compute().item(), acc_iter

@torch.no_grad()
def val_flow_matcher(
    loader: torch.utils.data.DataLoader,
    enc: torch.nn.Module,
    dec_module: torch.nn.Module,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    metrics: torchmetrics.MeanMetric,
    config: dict,
    field_maker: FieldMaker=None
) -> float:
    """
    Validate the denoising model on the given data loader.

    Args:
        loader (torch.utils.data.DataLoader): DataLoader for the validation dataset.
        enc (torch.nn.Module): Encoder module.
        dec_module (torch.nn.Module): Decoder module.
        model (torch.nn.Module): Denoising model.
        criterion (torch.nn.Module): Loss function.
        metrics (torchmetrics.MeanMetric): Metric to compute the mean loss.
        config (dict): Configuration dictionary containing various settings.
        field_maker (FieldMaker, optional): Optional FieldMaker instance for on-the-fly code generation.

    Returns:
        float: Computed mean loss over the validation dataset.
    """
    batch_size = config["dset"]["batch_size"]
    latent_dim = config["decoder"]["code_dim"]

    enc = enc.module
    model = model.module
    model.eval()
    metrics.reset()
    for batch in loader:
        if config["on_the_fly"]:
            codes, _ = infer_codes_occs_batch(
                batch, enc, config, to_cpu=False, field_maker=field_maker,
                code_stats=dec_module.code_stats if config["normalize_codes"] else None
            )
        else:
            codes = normalize_code(batch, dec_module.code_stats)
        
        x1 = codes
        x0 = sample_normal(batch_size, latent_dim).to(model.device)
        t = sample_time(batch_size).to(model.device)

        ## Do interpolation between x1 and x0
        x_t = (1.0 - t) * x0 + t * x1

        ## Calculate target velocity
        v_star = x1 - x0

        ## Predict velocity with model
        v_hat = model(x_t, t)

        ## Calculate loss
        loss = (v_hat - v_star).pow(2).mean()

        metrics.update(loss)
    return metrics.compute().item()

@torch.no_grad()
def val_flow_matcher_endpoint(
    loader: torch.utils.data.DataLoader,
    enc: torch.nn.Module,
    dec_module: torch.nn.Module,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    metrics: torchmetrics.MeanMetric,
    config: dict,
    field_maker: FieldMaker=None
) -> float:
    """
    Validate the denoising model on the given data loader.

    Args:
        loader (torch.utils.data.DataLoader): DataLoader for the validation dataset.
        enc (torch.nn.Module): Encoder module.
        dec_module (torch.nn.Module): Decoder module.
        model (torch.nn.Module): Denoising model.
        criterion (torch.nn.Module): Loss function.
        metrics (torchmetrics.MeanMetric): Metric to compute the mean loss.
        config (dict): Configuration dictionary containing various settings.
        field_maker (FieldMaker, optional): Optional FieldMaker instance for on-the-fly code generation.

    Returns:
        float: Computed mean loss over the validation dataset.
    """
    batch_size = config["dset"]["batch_size"]
    latent_dim = config["decoder"]["code_dim"]

    enc = enc.module
    model = model.module
    model.eval()
    metrics.reset()
    for batch in loader:
        if config["on_the_fly"]:
            codes, _ = infer_codes_occs_batch(
                batch, enc, config, to_cpu=False, field_maker=field_maker,
                code_stats=dec_module.code_stats if config["normalize_codes"] else None
            )
        else:
            codes = normalize_code(batch, dec_module.code_stats)
        
        x1 = codes
        x0 = sample_normal(batch_size, latent_dim).to(model.device)
        t = sample_time(batch_size).to(model.device)

        ## Do interpolation between x1 and x0
        x_t = (1.0 - t) * x0 + t * x1

        ## Calculate target velocity
        # v_star = x1 - x0

        ## Predict x1 with model
        x1_hat = model(x_t, t)

        ## Calculate loss
        loss = (x1_hat - x1).pow(2).mean()

        metrics.update(loss)
    return metrics.compute().item()

@torch.no_grad()
def val_denoiser(
    loader: torch.utils.data.DataLoader,
    enc: torch.nn.Module,
    dec_module: torch.nn.Module,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    metrics: torchmetrics.MeanMetric,
    config: dict,
    field_maker: FieldMaker=None
) -> float:
    """
    Validate the denoising model on the given data loader.

    Args:
        loader (torch.utils.data.DataLoader): DataLoader for the validation dataset.
        enc (torch.nn.Module): Encoder module.
        dec_module (torch.nn.Module): Decoder module.
        model (torch.nn.Module): Denoising model.
        criterion (torch.nn.Module): Loss function.
        metrics (torchmetrics.MeanMetric): Metric to compute the mean loss.
        config (dict): Configuration dictionary containing various settings.
        field_maker (FieldMaker, optional): Optional FieldMaker instance for on-the-fly code generation.

    Returns:
        float: Computed mean loss over the validation dataset.
    """
    enc = enc.module
    model = model.module
    model.eval()
    metrics.reset()
    for batch in loader:
        if config["on_the_fly"]:
            codes, _ = infer_codes_occs_batch(
                batch, enc, config, to_cpu=False, field_maker=field_maker,
                code_stats=dec_module.code_stats if config["normalize_codes"] else None
            )
        else:
            codes = normalize_code(batch, dec_module.code_stats)
        smooth_codes = add_noise_to_code(codes, smooth_sigma=config["smooth_sigma"])
        loss = compute_loss(codes, smooth_codes, model, criterion)
        metrics.update(loss)
    return metrics.compute().item()

def sample(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    dec_module: torch.nn.Module,
    config: dict,
    fabric: object,
    debug_x0 = None,
    debug_x1 = None,
    debug_t = None,
    epoch = 0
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
    if config["ema_decay"] > 0:
        model = model.module
    model.eval()

    dirname_out = os.path.join(config["dirname"], "samples")
    os.makedirs(dirname_out, exist_ok=True)

    num_samples = 50
    num_steps = 1000
    eps = 1e-2
    # alpha = 0.9

    t0 = time.time()
    num_steps = 200
    fabric.print(f">>Sampling with {num_steps} steps")
    with torch.no_grad():
        _ = model.sample(dec=dec_module, num_samples=num_samples, num_steps=num_steps, save_dir=dirname_out, config=config, fabric=fabric, eps=eps)
    tf = time.time()
    fabric.print(f">> done sampling (time ellapsed: {(tf - t0):.2f}s")

    ## TODO: CHANGE BACK! USING FOR DEBUGGING: Sample method from NFFM to try with x0 as data
    # width = config["nffm"]["width"]

    # # if not config["on_the_fly"]:  # and fabric.global_rank == 0:
    # #     index = torch.randint(0, loader.dataset.num_augmentations, [1])[0].item()  # random.randint(0, self.num_augmentations)
    # #     loader.dataset.load_codes(index)
    # # else:
    # #     with torch.no_grad():
    # #         codes, _ = infer_codes_occs_batch(
    # #             batch, enc, config, to_cpu=False, field_maker=field_maker,
    # #             code_stats=dec_module.code_stats if config["normalize_codes"] else None
    # #         )
    # #     batches = []
    # #     for batch in loader:
    # #         codes = normalize_code(batch, dec_module.code_stats)
    # #         batches.append(codes)
    
    # # codes_np = codes.detach().cpu().numpy()
    # # codes_stack = torch.stack(batches)
    # # avg_codes_dist = torch.cdist(codes_stack, codes_stack).sum() / (len(codes_stack) * (len(codes_stack) - 1))
    # # print(f"Avg code dist for batches: {avg_codes_dist}")
    # # data = codes
    
    sample_loss = None
    sample_t = None
    # loss_per_step = []
    # endpt_loss_per_step = []
    # t_vals = []

    # if debug_x0 is not None:
    #     x0 = debug_x0
    # else:
    #     x0 = sample_normal(num_samples, width)
    # # x0 = codes
    # ## Change out x0 with data and see if samples correctly
    # x0.to(model.device)
    # if x0.dim() == 1:
    #     x0 = x0.unsqueeze(0)
    # t0 = 0.0
    # t1 = 1.0
    # dt = (t1 - t0) / float(num_steps)

    # traj = [x0.detach().cpu()]
    # times = [0]
    # x = x0.to(model.device)

    # # noise_code_dist = torch.norm(data - x, p=2)
    # # print(f"Noise and codes dist: {noise_code_dist}")
    # # print(f"debug_t: {debug_t}")

    # for i in range(num_steps):
    #     t = t0 + i * dt
    #     t_batch = torch.full((x.shape[0], 1), t, device=model.device)

    #     t_vals.append(t)
    #     # if debug_t is not None:
    #     #     print(f"t_batch: {t_batch}")

    #     ## Predict x1
    #     # x1_hat = model.forward(x, t_batch)
    #     x1_hat = model(x, t_batch)

    #     # if t == 0:
    #     #     x_ema = x1_hat
    #     # else:
    #     #     x_ema = alpha * x_ema + (1 - alpha) * x1_hat


    #     # if debug_t is not None and torch.equal(t_batch, debug_t):
    #     #     x1_t = (1.0 - t) * x0 + t * debug_x1
    #     #     loss = torch.square(x1_hat - x1_t).mean()
    #     #     print(f"Loss during sampling with same params: {loss}")

    #     ## Calculate velocity field based on x1
    #     v = (x1_hat - x) / max(1.0 - float(t), 1e-6)
    #     # v = (x1_hat - x)
    #     ## Update x based on velocity
    #     x = x + dt * v

    #     ## Calculate loss and endpt loss for debug
    #     if debug_x1 is not None:
    #         x1_t = (1.0 - t) * x0 + t * debug_x1
    #         loss_per_step.append(torch.square(x1_t - x).mean().detach().cpu())
    #         endpt_loss_per_step.append(torch.square(debug_x1 - x1_hat).mean().detach().cpu())

    #     ## Compare interpolated correct x_t and current x
    #     if debug_t is not None and torch.equal(t_batch, torch.round(debug_t, decimals=2)):
    #         x1_t = (1.0 - t) * x0 + t * debug_x1
    #         loss = torch.square(x1_t - x).mean()
    #         print(f"Loss during sampling with same params at time {t}: {loss}")
    #         sample_loss = loss
    #         sample_t = t

    #     if i % 50 == 0 or i == num_steps-1:
    #         traj.append(x.detach().cpu())
    #         times.append(t)
    
    # # samples_np = x.detach().cpu().numpy()
    
    # # print(f"Sampled X: {x}")
    # # sample_code_dist = torch.norm(data - x, p=2)
    # # print(f"Sample and codes dist: {sample_code_dist}")

    # # plot_codes_umap(codes_np, samples_np)
    
    # if debug_x1 is not None:
    #     plot_loss_over_sample(loss_per_step, t_vals, epoch)
    #     plot_loss_over_sample(endpt_loss_per_step, t_vals, epoch, loss_type="endpt")
    # make_molecules(x, dec_module, dirname_out, config, fabric)
    return sample_loss, sample_t

# def metric_frac_unbound(
    
# ):
#     return None


def sample_denoiser(
    model: torch.nn.Module,
    dec_module: torch.nn.Module,
    config: dict,
    fabric: object,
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
    if config["ema_decay"] > 0:
        model = model.module
    model.eval()

    dirname_out = os.path.join(config["dirname"], "samples")
    os.makedirs(dirname_out, exist_ok=True)

    t0 = time.time()
    with torch.no_grad():
        _ = model.sample(dec=dec_module, save_dir=dirname_out, config=config, fabric=fabric)
    tf = time.time()
    fabric.print(f">> done sampling (time ellapsed: {(tf - t0):.2f}s")


def compute_loss(
    codes: torch.Tensor,
    smooth_codes: torch.Tensor,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
) -> torch.Tensor:
    """
    Computes the loss between the predicted outputs of the model and the target codes.
    Args:
        codes (torch.Tensor): The target tensor containing the true codes.
        smooth_codes (torch.Tensor): The input tensor to be fed into the model.
        model (torch.nn.Module): The neural network model used for prediction.
        criterion (torch.nn.Module): The loss function used to compute the loss.
    Returns:
        torch.Tensor: The computed loss value.
    """
    return criterion(model(smooth_codes), codes)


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


if __name__ == "__main__":
    main()
