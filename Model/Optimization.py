import optuna
from Training_Amplitude_Phase import *
import csv,json,time

# Compression ratio -> model in makeModel. Offsets in makeModel assume LATENT_DIM=4:
#   4x: LATENT_DIM+4 = 8 | 8x: LATENT_DIM = 4 | 16x: LATENT_DIM-2 = 2 | 32x: LATENT_DIM-3 = 1
MODEL_TYPES = {
    4: Model_Type.AUTOENCODER_COMPRESSION_4,
    8: Model_Type.AUTOENCODER_BASE,
    16: Model_Type.AUTOENCODER_COMPRESSION_16,
    32: Model_Type.AUTOENCODER_COMPRESSION_32,
}

def prepare_data(train_path, val_path,training_strategy,use_cuda):
    train_dataset = makeDataset(train_path, use_cuda)
    val_dataset = makeDataset(val_path, use_cuda)
    if training_strategy==Training_Strategy.ONE_VISIBILITY:
            raw_dataset = train_dataset

            train_count = min(256, len(raw_dataset) - 1)
            val_count = min(64, len(raw_dataset) - train_count)

            if train_count < 1 or val_count < 1:
                raise RuntimeError("Not enough windows for testing")

            train_dataset = Subset(
                raw_dataset,
                list(range(train_count))
            )
            val_dataset = Subset(
                raw_dataset,
                list(range(train_count, train_count + val_count))
            )

    elif training_strategy == Training_Strategy.POOLED_STRATIFIED_SPLIT:
            train_parts = []
            val_parts = []

            for path in train_path:
                dataset = makeDataset([path], use_cuda)

                if len(dataset) < 40:
                    raise RuntimeError(
                        f"Not enough windows in {path}"
                    )

                train_parts.append(
                    Subset(dataset, range(0, 32))
                )

                val_parts.append(
                    Subset(dataset, range(32, 40))
                )

            train_dataset = ConcatDataset(train_parts)
            val_dataset = ConcatDataset(val_parts)

    elif training_strategy == Training_Strategy.ONE_VISIBILITY_DISTRIBUTED:
            dataset = train_dataset
            n = len(dataset)

            split = int(0.8 * n)

            if split < 32 or n - split < 8:
                raise RuntimeError("Not enough windows for distributed test")

            train_indices = torch.linspace(
                0, split - 1, steps=32
            ).round().long().tolist()

            val_indices = torch.linspace(
                split, n - 1, steps=8
            ).round().long().tolist()

            train_dataset = Subset(dataset, train_indices)
            val_dataset = Subset(dataset, val_indices)

            print("Total available windows:", n)
            print("Training indices:", train_indices)
            print("Validation indices:", val_indices)

    elif training_strategy == Training_Strategy.ONE_VISIBILITY_FULL:
            raw_dataset = train_dataset

            total_windows = len(raw_dataset)
            split = int(0.8 * total_windows)

            if split == 0 or split == total_windows:
                raise RuntimeError("Not enough windows for splitting")

            train_dataset = Subset(
                raw_dataset,
                range(0, split)
            )

            val_dataset = Subset(
                raw_dataset,
                range(split, total_windows)
            )

            print("Total windows:", total_windows)
            print("Training windows:", len(train_dataset))
            print("Validation windows:", len(val_dataset))



    elif training_strategy not in (Training_Strategy.FIVE_FOLD_CROSS,
                                       Training_Strategy.LEAVE_ONE_OUT):
            raise ValueError("Unknown Strategy or didn't select strategy")


    standardizer = VisibilityStandardizer()


    num_stats_samples = min(32, len(train_dataset))

    indices = torch.linspace(
                0,
                len(train_dataset) - 1,
                steps=num_stats_samples
            ).long()

    stats_samples = [train_dataset[i] for i in indices.tolist()]

    statistics_data = torch.cat([s["vis"] for s in stats_samples], dim=0)
    standardizer.fit(statistics_data)
    del statistics_data

    uvw_scale = None
    if USE_UVW:
            uvw_scale = (
                torch.cat([s["uvw"] for s in stats_samples], dim=0)
                .float().abs().amax(dim=(0, 1))
                .clamp_min(1e-6)
            )
            print("UVW scale:", uvw_scale)
    del stats_samples

    val_standardizer = standardizer
    if training_strategy == Training_Strategy.LEAVE_ONE_OUT:
            val_indices = torch.linspace(
                0, len(val_dataset) - 1, steps=min(32, len(val_dataset))
            ).long().tolist()
            val_standardizer = VisibilityStandardizer()
            val_standardizer.fit(
                torch.cat([val_dataset[i]["vis"] for i in val_indices], dim=0)
            )
            print("Validation std / training std (real):",
                  (val_standardizer.real_std / standardizer.real_std).tolist())

    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise RuntimeError("One of the datasets is empty. Check file paths and time-window settings.")

    return {
        "train": train_dataset,
        "val": val_dataset,
        "standardizer": standardizer,
        "val_standardizer": val_standardizer,
        "uvw_scale": uvw_scale,
    }


def measure_compression(model, device):
    """Actual compression of a built model: input values / latent values per baseline."""
    with torch.no_grad():
        latent = model.encode(torch.zeros(1, IN_CHANNELS, 64, device=device))
    return N_VIS_CHANNELS * 64 / latent[0].numel(), tuple(latent.shape[1:])


def run_training(config, data, device, output_dir=None, trial=None):

    torch.manual_seed(SEED)
    compression = config["compression"]
    model_type = MODEL_TYPES[compression]

    transform = PolarizationStandardization()

    train_dataset = TransformDataset(data["train"], transform, data["standardizer"], data["uvw_scale"],
                                frequencies=FREQS_HZ, max_shift=config["max_shift"])

    val_dataset = TransformDataset(data["val"], transform, data["val_standardizer"], data["uvw_scale"],
                              frequencies=FREQS_HZ, max_shift=0.0)

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=2,multiprocessing_context="fork")
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=2,multiprocessing_context="fork")

    model = makeModel(device, model_type,
                      n_channels=config["n_channels"], kernel_size=config["kernel_size"])

    # Make sure the model really has the compression we think it has
    # (the offsets in makeModel only work with LATENT_DIM=4).
    actual, latent_shape = measure_compression(model, device)
    if abs(actual - compression) > 1e-6:
        raise RuntimeError(
            f"{model_type.value} gives {actual:g}x (latent {latent_shape}), expected {compression}x. "
            f"Is LATENT_DIM={LATENT_DIM} instead of 4?")
    config["latent_shape"] = list(latent_shape)
    config["model_type"] = model_type.value

    history_path = None
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2)
        history_path = output_dir / "history.csv"
        with open(history_path, "w", newline="") as f:          # always start a fresh file
            csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "val_nmse", "val_snr_db",
                                    "nmse_xx", "nmse_xy", "nmse_yx", "nmse_yy", "seconds"])

    criterion = PhysicalComplexMSE(data["standardizer"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])

    best_nmse = float("inf")
    for epoch in range(config["epochs"]):

        start = time.time()
        model.train()

        total_train_loss = 0.0
        total_train_batches = 0

        for batch in train_loader:

            x = to_baselines(batch.to(device))

            if not torch.isfinite(x).all():
                    raise RuntimeError(f"Non-finite input at epoch {epoch + 1}")

            optimizer.zero_grad()

            outputs = model(x)
            target = x[:, :N_VIS_CHANNELS]
            if not torch.isfinite(outputs).all():
                    raise RuntimeError(
                            f"Non-finite model output at epoch {epoch + 1}"
                        )


            loss = criterion(outputs, target)
            if not torch.isfinite(loss):
                    raise RuntimeError(
                            f"Non-finite loss at epoch {epoch + 1}: {loss.item()}"
                        )
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None:
                    if not torch.isfinite(parameter.grad).all():
                                raise RuntimeError(
                                    f"Non-finite gradient in {name} "
                                    f"at epoch {epoch + 1}"
                                )
            torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=1.0,
                        error_if_nonfinite=True,
                    )

            optimizer.step()

            total_train_loss += loss.item()
            total_train_batches += 1

        avg_train_loss = total_train_loss / max(total_train_batches, 1)
        val_loss, val_nmse, val_snr, val_nmse_pol = validate_model(
            model, val_loader, criterion, device, data["val_standardizer"])

        seconds = time.time() - start

        pol = val_nmse_pol.tolist()
        print(f"[{compression}x] Epoch {epoch + 1}/{config['epochs']} | train loss {avg_train_loss:.6f} | "
              f"val NMSE {val_nmse:.6f} | per pol [XX XY YX YY] "
              f"{' '.join(f'{v:.4f}' for v in pol)} | {seconds / 60:.1f} min", flush=True)

        if history_path is not None:
            with open(history_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch + 1, avg_train_loss, val_loss, val_nmse, val_snr,
                                        *pol, round(seconds, 1)])

        if trial is not None:
            trial.report(val_nmse, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if val_nmse < best_nmse:
            best_nmse = val_nmse
            if output_dir is not None:
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "config": config,
                    "normalization": {
                        "real_mean": data["standardizer"].real_mean.cpu(),
                        "real_std":  data["standardizer"].real_std.cpu(),
                        "imag_mean": data["standardizer"].imag_mean.cpu(),
                        "imag_std":  data["standardizer"].imag_std.cpu(),
                        "uvw_scale": None if data["uvw_scale"] is None else data["uvw_scale"].cpu(),
                    },
                }, output_dir / "fold_1_best.pt")
    return best_nmse

def save_best(study, trial, study_dir):
    try:
        best = study.best_trial
    except ValueError:
        return
    with open(study_dir / "best_so_far.json", "w") as f:
        json.dump({"best_val_nmse": best.value, "trial": best.number, "params": best.params}, f, indent=2)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    paths = sorted({
        str(Path(p).resolve())
        for arg in sys.argv[1:]
        for p in (glob.glob(arg) or [arg])
        if Path(p).is_file()
    })
    tune_obs = os.environ.get("VAL_OBS", "s41")           # tune on s41, keep s40 for the final report
    val_paths = [p for p in paths if f"_{tune_obs}_" in Path(p).name]
    train_paths = [p for p in paths if p not in val_paths]
    assert len(val_paths) == 1 and len(train_paths) >= 1, (val_paths, train_paths)
    print(f"Tuning: validate on {tune_obs}, train on {len(train_paths)} observation(s)")

    # Which compressions to tune, e.g. COMPRESSIONS=4,8,16,32 (all, one after another)
    # or COMPRESSIONS=16 (only one; submit one job per ratio to run them in parallel).
    compressions = [int(c) for c in os.environ.get("COMPRESSIONS", "4,8,16,32").split(",") if c.strip()]
    unknown = [c for c in compressions if c not in MODEL_TYPES]
    assert not unknown, f"Unknown compression(s) {unknown}; choose from {sorted(MODEL_TYPES)}"
    print("Compressions to tune:", ", ".join(f"{c}x" for c in compressions))

    data = prepare_data(train_paths, val_paths, Training_Strategy.LEAVE_ONE_OUT, use_cuda=False)

    results_root = Path(os.environ.get(
        "OPTUNA_DIR", str(PROJECT_ROOT / "results" / "optuna_results")))
    results_root.mkdir(parents=True, exist_ok=True)
    trial_epochs = int(os.environ.get("TRIAL_EPOCHS", "6"))
    n_trials = int(os.environ.get("N_TRIALS", "20"))
    total_budget = float(os.environ.get("TIMEOUT_H", "22")) * 3600
    study_prefix = os.environ.get("STUDY_PREFIX", "perbaseline_wide")
    job_start = time.time()

    summary = {}
    for k, compression in enumerate(compressions):
        # Each compression gets its own folder, journal and study:
        #   results/optuna_results/<prefix>_<N>x/
        #       <prefix>_<N>x.log      (Optuna journal)
        #       trial_000/ ...         (config.json, history.csv, fold_1_best.pt)
        study_name = f"{study_prefix}_{compression}x"
        study_dir = results_root / study_name
        study_dir.mkdir(parents=True, exist_ok=True)

        # Share the remaining time fairly between the compressions still to do.
        remaining = total_budget - (time.time() - job_start)
        timeout = remaining / (len(compressions) - k)
        if timeout <= 0:
            print(f"No time left for {compression}x, skipping")
            continue

        print("=" * 70)
        print(f"Study {study_name}: {n_trials} trials, up to {timeout / 3600:.1f} h -> {study_dir}")
        print("=" * 70, flush=True)

        def objective(trial, compression=compression, study_dir=study_dir):
            config = {
                "compression":  compression,
                "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
                "max_shift":    trial.suggest_float("max_shift", 0.0, 0.1),
                "n_channels": trial.suggest_categorical("n_channels", [64, 128, 256, 512]),
                "kernel_size":  trial.suggest_categorical("kernel_size", [3, 5, 7]),
                "epochs":       trial_epochs,
            }
            trial_dir = study_dir / f"trial_{trial.number:03d}"
            return run_training(config, data, device, output_dir=trial_dir, trial=trial)

        storage = optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend(str(study_dir / f"{study_name}.log")))

        study = optuna.create_study(
            study_name=study_name, storage=storage, direction="minimize",
            load_if_exists=True,
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        )

        study.optimize(objective, n_trials=n_trials, timeout=timeout,
                       catch=(RuntimeError,),
                       callbacks=[lambda s, t, d=study_dir: save_best(s, t, d)])

        try:
            summary[compression] = (study.best_value, study.best_params, study.best_trial.number)
            print(f"[{compression}x] Best: trial {study.best_trial.number} -> "
                  f"{study.best_value:.6f} {study.best_params}", flush=True)
        except ValueError:          # no completed trial in this study
            print(f"[{compression}x] No completed trials", flush=True)

    print("=" * 70)
    print("Summary (best validation NMSE per compression):")
    for compression, (value, params, number) in summary.items():
        print(f"  {compression:>2}x: {value:.6f} (trial {number:03d}) {params}")
    with open(results_root / f"{study_prefix}_summary_{os.environ.get('SLURM_JOB_ID', 'local')}.json", "w") as f:
        json.dump({f"{c}x": {"best_val_nmse": v, "trial": n, "params": p}
                   for c, (v, p, n) in summary.items()}, f, indent=2)