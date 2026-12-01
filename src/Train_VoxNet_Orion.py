#Train_VoxNet_Orion.py
import os, random, time
import numpy as np
from tqdm import tqdm #progressbar
from torch.utils.data import DataLoader
import torch


def seed_dataloader_worker(worker_id):
    """
    Set worker seed for numpy and python random generators taking them from the pytorch worker seed.
    """
    worker_seed = torch.initial_seed() % (2**32)# restrict seed range as np.random.seed expect number within the range of 32-bit unsigned integers
    np.random.seed(worker_seed)
    random.seed(worker_seed)



def save_logs(
    train_loss_log,
    val_loss_log,
    train_accuracy_log,
    val_accuracy_log,
    filename,
    save_path,
    train_accuracy_orient_log=None,
    val_accuracy_orient_log=None,
    mode=None
):
    """
    Save training and validation metrics to a NumPy archive.
    """

    os.makedirs(save_path, exist_ok=True)

    log_data = {
        "training_loss": np.asarray(train_loss_log),
        "validation_loss": np.asarray(val_loss_log),
        "training_accuracy": np.asarray(train_accuracy_log),
        "validation_accuracy": np.asarray(val_accuracy_log),
    }

    if mode == "Orion":
        log_data["training_orientation_accuracy"] = np.asarray(
            train_accuracy_orient_log
        )
        log_data["validation_orientation_accuracy"] = np.asarray(
            val_accuracy_orient_log
        )

    np.savez(
        os.path.join(save_path, filename),
        **log_data
    )

def Train(
    logs_dict,
    net_name,
    train_dataset,
    val_dataset,
    dl_batch_size,
    net_model,
    loss_fn,
    cmp_loss,
    optimizer,
    num_epochs,
    early_stopping_epochs,
    min_epochs_for_early_stopping,
    save_path,
    model_filename,
    optimizer_filename,
    logs_filename,
    device,
    resume_state=None,
    train_dataloader_generator=None,
    val_dataloader_generator=None,
    num_workers=2,
    experiment_id=None,
    seed=None,
    ):
    """
    Train VoxNet or Orion using the provided training and validation datasets.

    Training and validation losses and accuracies are recorded after each epoch. The best model is saved according to validation loss and a latest checkpoint is saved to allow training to resume.
    num_epochs is the TOTAL target number of epochs.
    If resume_state is provided, training resumes from the checkpoint state, including the epoch, logs, best validation loss and early-stopping counter.

    Args:
        logs_dict: Dictionary containing the training and validation logs.
        net_name: Model name ('VoxNet' or 'Orion').
        train_dataset: Dataset used for training.
        val_dataset: Dataset used for validation.
        dl_batch_size: Batch size used by the DataLoaders.
        net_model: Model to train.
        loss_fn: Classification loss function used by VoxNet.
        cmp_loss: Combined loss function used by Orion.
        optimizer: Optimizer used to update model parameters.
        num_epochs: Total target number of training epochs.
        early_stopping_epochs: Number of consecutive epochs without improvement allowed before early stopping.
        min_epochs_for_early_stopping: Minimum epoch before early stopping is allowed.
        save_path: Directory used to save checkpoints and logs.
        model_filename: Filename used to save the best model.
        optimizer_filename (str): Retained for compatibility with previous versions. Current implementation includes optimizer in checkpoint file.
        logs_filename: Filename used to save training logs.
        device: Device on which the model is trained.
        resume_state: Optional state used to resume training.
        train_dataloader_generator: Optional generator for the training DataLoader.
        val_dataloader_generator: Optional generator for the validation DataLoader.
        num_workers: Number of DataLoader workers.
        experiment_id: Identifier used to distinguish checkpoints.
        seed: Seed used to initialize DataLoader generators.

    Returns:
        The dictionary containing the accumulated training and validation logs.
    """

    # =========================================================
    # INITIALIZATION
    # =========================================================

    os.makedirs(save_path, exist_ok=True)

    net_model.to(device)

    counts_train = len(train_dataset)
    counts_val = len(val_dataset)

    print(
        f"Using {counts_train} elements for training "
        f"and {counts_val} elements for validation."
    )

    # ---------------------------------------------------------
    # Initialize or restore training state
    # ---------------------------------------------------------

    if resume_state is None:

        start_epoch = 0
        best_val = np.inf
        early_stopping_counter = 0

        logs_dict = {
            "tloss": [],
            "vloss": [],
            "tacc": [],
            "vacc": [],
        }

        if net_name == "Orion":
            logs_dict["toacc"] = []
            logs_dict["voacc"] = []

    else:

        start_epoch = resume_state["epoch"] + 1
        best_val = resume_state["best_val"]
        early_stopping_counter = resume_state[
            "early_stopping_counter"
        ]

        logs_dict = resume_state["logs_dict"]

        print(
            f"Resuming training from epoch {start_epoch + 1}."
        )

    # ---------------------------------------------------------
    # Ensure log structure is complete
    # ---------------------------------------------------------

    for key in ["tloss", "vloss", "tacc", "vacc"]:
        logs_dict.setdefault(key, [])

    if net_name == "Orion":
        logs_dict.setdefault("toacc", [])
        logs_dict.setdefault("voacc", [])

    # ---------------------------------------------------------
    # DataLoader generators
    # ---------------------------------------------------------
    
    if seed is None and (
        train_dataloader_generator is None
        or val_dataloader_generator is None
    ):
        raise ValueError(
            "A seed must be provided when DataLoader generators "
            "are not supplied."
        )    
        
    if train_dataloader_generator is None:

        train_dataloader_generator = torch.Generator()

        train_dataloader_generator.manual_seed(seed)

    if val_dataloader_generator is None:

        val_dataloader_generator = torch.Generator()

        val_dataloader_generator.manual_seed(seed + 1)

    # ---------------------------------------------------------
    # DataLoaders
    # ---------------------------------------------------------

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=dl_batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=True,
        worker_init_fn=seed_dataloader_worker,
        generator=train_dataloader_generator,
    )

    val_dataloader = DataLoader(
        val_dataset,
        batch_size=dl_batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=True,
        worker_init_fn=seed_dataloader_worker,
        generator=val_dataloader_generator,    
    )


    # ---------------------------------------------------------
    # Checkpoint paths
    # ---------------------------------------------------------

    latest_checkpoint_path = os.path.join(
            save_path,
            f"latest_checkpoint__{experiment_id}.pt"
        )

    best_model_path = os.path.join(
        save_path,
        model_filename
    )

    # =========================================================
    # TRAINING LOOP
    # =========================================================

    for epoch_num in range(start_epoch, num_epochs):

        start_time = time.time()

        print("\n" + "#" * 50)
        print(f" EPOCH {epoch_num + 1}/{num_epochs}")
        print("#" * 50)

        # =====================================================
        # TRAIN
        # =====================================================

        net_model.train()

        train_loss_sum = 0.0
        train_score = 0

        train_samples = 0

        if net_name == "Orion":

            train_out_score = 0
            train_out_orient_size = 0

        iterator_train = tqdm(train_dataloader)

        for tensors_batch, clabels_batch, rlabels_batch, angles_batch in iterator_train:

            tensors_batch = tensors_batch.to(device)
            clabels_batch = clabels_batch.to(device)

            batch_size = clabels_batch.size(0)

            if net_name == "Orion":

                rlabels_batch = rlabels_batch.to(device)
                rlabels_batch = rlabels_batch.squeeze(-1)
            # -------------------------------------------------
            # Forward pass
            # -------------------------------------------------

            out = net_model(tensors_batch)

            # -------------------------------------------------
            # Loss
            # -------------------------------------------------

            if net_name == "VoxNet":

                tloss = loss_fn(
                    out,
                    clabels_batch
                )

            elif net_name == "Orion":

                tloss = cmp_loss(
                    out[0],
                    out[1],
                    clabels_batch,
                    rlabels_batch
                )

            # -------------------------------------------------
            # Backpropagation
            # -------------------------------------------------

            optimizer.zero_grad()

            tloss.backward()

            optimizer.step()

            # -------------------------------------------------
            # Classification accuracy
            # -------------------------------------------------

            if net_name == "VoxNet":

                preds = out.argmax(dim=1)

            elif net_name == "Orion":

                preds = out[0].argmax(dim=1)

            train_score += (
                preds == clabels_batch
            ).sum().item()

            train_samples += batch_size

            # -------------------------------------------------
            # Orientation accuracy
            # -------------------------------------------------

            if net_name == "Orion":

                out_preds = out[1].argmax(dim=1)

                train_out_score += (
                    out_preds == rlabels_batch
                ).sum().item()

                train_out_orient_size += batch_size

            # -------------------------------------------------
            # Loss accumulation
            # -------------------------------------------------
            
            # Accumulate the batch loss weighted by the number of samples
            train_loss_sum += (
                tloss.detach().item() * batch_size
            )

            iterator_train.set_description(
                f"train_loss: {tloss.detach().item():.4f}"
            )

        # =====================================================
        # TRAINING METRICS
        # =====================================================

        final_train_loss = train_loss_sum / train_samples

        final_train_acc = train_score / train_samples

        logs_dict["tloss"].append(final_train_loss)

        logs_dict["tacc"].append(final_train_acc)

        print(
            f"Training loss: {final_train_loss:.4f}"
        )

        print(
            f"Training accuracy: {final_train_acc:.4f}"
        )

        if net_name == "Orion":

            final_train_orient_acc = (
                train_out_score / train_out_orient_size
            )

            logs_dict["toacc"].append(
                final_train_orient_acc
            )

            print(
                f"Training orientation accuracy: "
                f"{final_train_orient_acc:.4f}"
            )

        # =====================================================
        # VALIDATION
        # =====================================================

        net_model.eval()

        val_loss_sum = 0.0
        val_score = 0
        val_samples = 0

        if net_name == "Orion":

            val_out_score = 0
            val_out_orient_size = 0

        iterator_val = tqdm(val_dataloader)

        with torch.no_grad():

            for tensors_batch, clabels_batch, rlabels_batch, angles_batch in iterator_val:

                tensors_batch = tensors_batch.to(device)
                clabels_batch = clabels_batch.to(device)

                batch_size = clabels_batch.size(0)

                if net_name == "Orion":

                    rlabels_batch = rlabels_batch.to(device)
                    rlabels_batch = rlabels_batch.squeeze(-1)

                # -------------------------------------------------
                # Forward pass
                # -------------------------------------------------

                out = net_model(tensors_batch)

                # -------------------------------------------------
                # Loss
                # -------------------------------------------------

                if net_name == "VoxNet":

                    loss = loss_fn(
                        out,
                        clabels_batch
                    )

                elif net_name == "Orion":

                    loss = cmp_loss(
                        out[0],
                        out[1],
                        clabels_batch,
                        rlabels_batch
                    )

                # -------------------------------------------------
                # Classification accuracy
                # -------------------------------------------------

                if net_name == "VoxNet":

                    preds = out.argmax(dim=1)

                elif net_name == "Orion":

                    preds = out[0].argmax(dim=1)

                val_score += (
                    preds == clabels_batch
                ).sum().item()

                val_samples += batch_size

                # -------------------------------------------------
                # Orientation accuracy
                # -------------------------------------------------

                if net_name == "Orion":

                    out_preds = out[1].argmax(dim=1)

                    val_out_score += (
                        out_preds == rlabels_batch
                    ).sum().item()

                    val_out_orient_size += batch_size

                # -------------------------------------------------
                # Loss accumulation
                # -------------------------------------------------
                # Accumulate the batch loss weighted by the number of samples
                val_loss_sum += (
                    loss.detach().item() * batch_size
                )

                iterator_val.set_description(
                    f"val_loss: {loss.detach().item():.4f}"
                )

        # =====================================================
        # VALIDATION METRICS
        # =====================================================

        final_val_loss = val_loss_sum / val_samples

        final_val_acc = val_score / val_samples

        logs_dict["vloss"].append(final_val_loss)

        logs_dict["vacc"].append(final_val_acc)

        print(
            f"Validation loss: {final_val_loss:.4f}"
        )

        print(
            f"Validation accuracy: {final_val_acc:.4f}"
        )

        if net_name == "Orion":

            final_val_orient_acc = (
                val_out_score / val_out_orient_size
            )

            logs_dict["voacc"].append(
                final_val_orient_acc
            )

            print(
                f"Validation orientation accuracy: "
                f"{final_val_orient_acc:.4f}"
            )

        # =====================================================
        # BEST MODEL
        # =====================================================

        if final_val_loss < best_val:

            best_val = final_val_loss

            early_stopping_counter = 0

            save_best_model(
                best_model_path,
                net_model,
                epoch_num,
                final_val_loss
            )

            print("New best model saved.")

        else:

            early_stopping_counter += 1

        # =====================================================
        # SAVE LOGS
        # =====================================================

        save_logs(
            logs_dict["tloss"],
            logs_dict["vloss"],
            logs_dict["tacc"],
            logs_dict["vacc"],
            logs_filename,
            save_path,
            train_accuracy_orient_log=logs_dict.get("toacc"),
            val_accuracy_orient_log=logs_dict.get("voacc"),
            mode=net_name
        )

        # =====================================================
        # SAVE LATEST CHECKPOINT
        # =====================================================

        save_checkpoint(
            latest_checkpoint_path,
            net_model,
            optimizer,
            epoch_num,
            logs_dict,
            best_val,
            early_stopping_counter,
            train_dataloader_generator,
            val_dataloader_generator
        )

        print(
            f"Latest checkpoint saved at epoch "
            f"{epoch_num + 1}."
        )

        # =====================================================
        # EARLY STOPPING
        # =====================================================

        if (
            epoch_num + 1 >= min_epochs_for_early_stopping
            and early_stopping_counter >= early_stopping_epochs
        ):

            print(
                f"Early stopping after "
                f"{early_stopping_counter} epochs "
                f"without improvement."
            )

            break

        # =====================================================
        # TIMING
        # =====================================================

        end_time = time.time()

        print(
            f"Epoch execution time: "
            f"{int(end_time - start_time)} seconds."
        )

    print("\nTraining completed.")

    return logs_dict
  
  
# ============================================================
# CHECKPOINT MANAGEMENT
# ============================================================

def capture_rng_state():
    """
    Capture RNG states for reproducible training resumption.
    """

    rng_state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        rng_state["cuda"] = torch.cuda.get_rng_state_all()

    return rng_state


def restore_rng_state(rng_state):
    """
    Restore previously captured RNG states.
    """

    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch"])

    if torch.cuda.is_available() and "cuda" in rng_state:
        torch.cuda.set_rng_state_all(rng_state["cuda"])


def initialize_from_voxnet(
    net_model,
    checkpoint_path,
    device="cpu"
):
    """
    Initialize compatible Orion parameters from a VoxNet checkpoint.

    Orion-specific parameters remain initialized as they were
    when the Orion model was constructed.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    # Handle checkpoints containing a nested state dictionary.
    if "state_dict" in checkpoint:
        voxnet_state = checkpoint["state_dict"]
    elif "model_state_dict" in checkpoint:
        voxnet_state = checkpoint["model_state_dict"]
    else:
        voxnet_state = checkpoint

    orion_state = net_model.state_dict()

    compatible_state = {}

    for key, value in voxnet_state.items():

        if key in orion_state and value.shape == orion_state[key].shape:
            compatible_state[key] = value

    if not compatible_state:
        raise RuntimeError(
            "No compatible parameters found in VoxNet checkpoint."
        )

    # Load only verified compatible parameters.
    orion_state.update(compatible_state)
    net_model.load_state_dict(orion_state)

    print(
        f"Transferred {len(compatible_state)} parameter tensors "
        "from VoxNet to Orion."
    )

    print("\nTransferred parameters:")
    for key in compatible_state:
        print(f"  {key}")

    print("\nParameters retained from Orion initialization:")
    for key in orion_state:
        if key not in compatible_state:
            print(f"  {key}")

    return net_model
########################################################################################

def save_checkpoint(
    checkpoint_path,
    net_model,
    optimizer,
    epoch,
    logs_dict,
    best_val,
    early_stopping_counter,
    train_dataloader_generator,
    val_dataloader_generator
):
    """
    Save the complete training state.
    """

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": net_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "logs_dict": logs_dict,
        "best_val": best_val,
        "early_stopping_counter": early_stopping_counter,
        "rng_state": capture_rng_state(),
        "train_dataloader_generator_state":
            train_dataloader_generator.get_state(),
        "val_dataloader_generator_state":
            val_dataloader_generator.get_state()
    }

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    torch.save(checkpoint, checkpoint_path)


def load_checkpoint(
    checkpoint_path,
    net_model,
    optimizer,
    device,
    train_dataloader_generator,
    val_dataloader_generator
):
    """
    Restore a complete training state from a checkpoint.
    """

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False
    )

    net_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    # Move optimizer state tensors to the requested device   
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)

    train_dataloader_generator.set_state(
        checkpoint["train_dataloader_generator_state"]
    )

    val_dataloader_generator.set_state(
        checkpoint["val_dataloader_generator_state"]
    )

    restore_rng_state(
        checkpoint["rng_state"]
    )

    print(
        f"Resuming from epoch {checkpoint['epoch'] + 1}"
    )

    return {
        "epoch": checkpoint["epoch"],
        "logs_dict": checkpoint["logs_dict"],
        "best_val": checkpoint["best_val"],
        "early_stopping_counter":
            checkpoint["early_stopping_counter"]
    }


def save_best_model(
    model_path,
    net_model,
    epoch,
    val_loss
    ):

    """
    Save the model corresponding to the best validation loss.
    """

    checkpoint = {
        "epoch": epoch,
        "val_loss": val_loss,
        "model_state_dict": net_model.state_dict(),
    }

    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    torch.save(
        checkpoint,
        model_path
    )