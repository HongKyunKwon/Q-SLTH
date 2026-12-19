"""Seeded splits, amplitude encoding and caching for both image datasets."""

import hashlib
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import datasets


EAGER_AMPLITUDE_BYTES_LIMIT = 1 << 30  # 1 GiB
DATASET_CHOICES = ("MNIST", "FashionMNIST")


def normalize_dataset_name(name: str) -> str:
    normalized = name.replace("-", "").replace("_", "").lower()
    if normalized == "mnist":
        return "MNIST"
    if normalized in {"fashionmnist", "fmnist"}:
        return "FashionMNIST"
    raise ValueError(f"Unsupported dataset {name!r}. Choose one of {DATASET_CHOICES}.")


def select_balanced_indices(
    targets: torch.Tensor,
    per_class: Optional[int],
    seed: int,
) -> torch.Tensor:
    targets = torch.as_tensor(targets)
    all_indices = torch.arange(len(targets))

    if per_class is None:
        return all_indices

    generator = torch.Generator().manual_seed(seed)
    chosen = []
    num_classes = int(targets.max().item()) + 1

    for cls in range(num_classes):
        cls_idx = all_indices[targets == cls]
        perm = cls_idx[torch.randperm(len(cls_idx), generator=generator)]
        chosen.append(perm[: min(per_class, len(perm))])

    return torch.cat(chosen, dim=0)


def split_train_val(
    indices: torch.Tensor,
    val_ratio: float,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1).")

    generator = torch.Generator().manual_seed(seed)
    perm = indices[torch.randperm(len(indices), generator=generator)]
    val_size = max(1, int(round(len(indices) * val_ratio)))
    train_size = len(indices) - val_size
    if train_size < 1:
        raise ValueError("Training split is empty. Increase train_per_class or lower val_ratio.")
    return perm[:train_size], perm[train_size:]


def hash_index_tensors(*tensors: torch.Tensor) -> str:
    hasher = hashlib.sha1()
    for tensor in tensors:
        index_tensor = torch.as_tensor(tensor, dtype=torch.long).cpu().contiguous()
        hasher.update(index_tensor.numpy().tobytes())
    return hasher.hexdigest()[:12]


def estimate_amplitude_storage_bytes(
    num_samples: int,
    n_qubits: int,
    dtype: torch.dtype,
) -> int:
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    return num_samples * (2 ** n_qubits) * bytes_per_elem


def should_use_lazy_amplitude_loading(
    total_samples: int,
    n_qubits: int,
    dtype: torch.dtype,
) -> bool:
    return estimate_amplitude_storage_bytes(total_samples, n_qubits, dtype) > EAGER_AMPLITUDE_BYTES_LIMIT


class MNISTAmplitudeDataset(Dataset):
    def __init__(
        self,
        dataset,
        indices: torch.Tensor,
        n_qubits: int,
        transform: str,
        dtype: torch.dtype,
        split_name: str,
    ) -> None:
        self.dataset = dataset
        self.indices = torch.as_tensor(indices, dtype=torch.long).clone()
        self.n_qubits = n_qubits
        self.state_dim = 2 ** n_qubits
        self.transform = transform
        self.dtype = dtype

        sample_dim = int(dataset.data[0].numel())
        if sample_dim > self.state_dim:
            raise ValueError(
                f"Input dimension {sample_dim} does not fit into {n_qubits} qubits "
                f"(state dimension {self.state_dim})."
            )
        if transform not in {"sqrt", "raw"}:
            raise ValueError("amplitude_transform must be one of {'sqrt', 'raw'}.")

        print(
            f"Configured {split_name} amplitude dataset: "
            f"{len(self.indices)} samples, dim={self.state_dim}, transform={transform}, mode=lazy",
            flush=True,
        )

    def __len__(self) -> int:
        return int(self.indices.numel())

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = int(self.indices[item].item())
        x = self.dataset.data[idx].to(torch.float32).reshape(-1) / 255.0
        if self.transform == "sqrt":
            x = torch.sqrt(x.clamp_min(0.0) + 1e-8)

        state = torch.zeros(self.state_dim, dtype=self.dtype)
        state[: x.numel()] = x.to(dtype=self.dtype)
        norm = state.norm()
        if norm <= 1e-12:
            state[0] = 1.0
            norm = state.norm()
        state = state / norm.clamp_min(1e-12)

        y = torch.tensor(int(self.dataset.targets[idx]), dtype=torch.long)
        return state, y


def amplitude_features_from_mnist(
    dataset,
    indices: torch.Tensor,
    n_qubits: int,
    transform: str,
    dtype: torch.dtype,
    device: torch.device,
    split_name: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    idx = torch.as_tensor(indices, dtype=torch.long)
    state_dim = 2 ** n_qubits

    x = dataset.data[idx].float().reshape(len(idx), -1) / 255.0
    if x.shape[1] > state_dim:
        raise ValueError(
            f"Input dimension {x.shape[1]} does not fit into {n_qubits} qubits "
            f"(state dimension {state_dim})."
        )

    if transform == "sqrt":
        x = torch.sqrt(x.clamp_min(0.0) + 1e-8)
    elif transform == "raw":
        pass
    else:
        raise ValueError("amplitude_transform must be one of {'sqrt', 'raw'}.")

    pad_width = state_dim - x.shape[1]
    if pad_width > 0:
        x = F.pad(x, (0, pad_width))

    norms = x.norm(dim=1, keepdim=True)
    zero_rows = norms.squeeze(1) <= 1e-12
    if zero_rows.any():
        x[zero_rows, 0] = 1.0
        norms = x.norm(dim=1, keepdim=True)
    x = x / norms.clamp_min(1e-12)
    y = dataset.targets[idx].long()

    print(
        f"Built {split_name} amplitude states: "
        f"{len(idx)} samples, dim={state_dim}, transform={transform}",
        flush=True,
    )
    return (
        x.to(device=device, dtype=dtype, non_blocking=True).contiguous(),
        y.to(device=device, dtype=torch.long, non_blocking=True),
    )


def tensor_loaders(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_val: torch.Tensor,
    y_val: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    batch_size: int,
    seed: int,
    device: torch.device,
    preload_to_device: bool,
    num_workers: int,
    prefetch_factor: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_set = TensorDataset(x_train, y_train)
    val_set = TensorDataset(x_val, y_val)
    test_set = TensorDataset(x_test, y_test)

    effective_workers = 0 if preload_to_device and device.type == "cuda" else num_workers
    pin_memory = device.type == "cuda" and not preload_to_device
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": effective_workers,
        "pin_memory": pin_memory,
    }
    if effective_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = prefetch_factor

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader


def dataset_loaders(
    train_set: Dataset,
    val_set: Dataset,
    test_set: Dataset,
    batch_size: int,
    seed: int,
    device: torch.device,
    num_workers: int,
    prefetch_factor: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    pin_memory = device.type == "cuda"
    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = prefetch_factor

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, shuffle=True, generator=generator, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader


def build_amplitude_dataloaders(
    data_root: str,
    train_per_class: Optional[int],
    test_per_class: Optional[int],
    val_ratio: float,
    batch_size: int,
    seed: int,
    n_qubits: int,
    amplitude_transform: str,
    dtype: torch.dtype,
    device: torch.device,
    preload_to_device: bool,
    num_workers: int,
    prefetch_factor: int,
    feature_cache_dir: Optional[str],
    dataset: str = "MNIST",
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    name = normalize_dataset_name(dataset)
    dataset_class = datasets.FashionMNIST if name == "FashionMNIST" else datasets.MNIST
    prefix = "fashion_mnist" if name == "FashionMNIST" else "mnist"
    train_base = dataset_class(root=data_root, train=True, download=True)
    test_base = dataset_class(root=data_root, train=False, download=True)

    train_indices = select_balanced_indices(train_base.targets, train_per_class, seed)
    test_indices = select_balanced_indices(test_base.targets, test_per_class, seed)
    train_idx, val_idx = split_train_val(train_indices, val_ratio, seed)
    total_samples = len(train_idx) + len(val_idx) + len(test_indices)
    use_lazy_loading = should_use_lazy_amplitude_loading(
        total_samples=total_samples,
        n_qubits=n_qubits,
        dtype=dtype,
    )

    if use_lazy_loading:
        estimated_gib = estimate_amplitude_storage_bytes(total_samples, n_qubits, dtype) / float(1 << 30)
        print(
            "Using lazy amplitude loading because eager feature tensors would be large: "
            f"~{estimated_gib:.2f} GiB across train/val/test at n_qubits={n_qubits}.",
            flush=True,
        )
        if preload_to_device:
            print(
                "Lazy amplitude loading disables preload_to_device; batches will move to the device on demand.",
                flush=True,
            )
        if feature_cache_dir:
            print(
                "Lazy amplitude loading bypasses feature_cache_dir because full cached tensors would be too large.",
                flush=True,
            )

        train_set = MNISTAmplitudeDataset(
            train_base,
            train_idx,
            n_qubits=n_qubits,
            transform=amplitude_transform,
            dtype=dtype,
            split_name="train",
        )
        val_set = MNISTAmplitudeDataset(
            train_base,
            val_idx,
            n_qubits=n_qubits,
            transform=amplitude_transform,
            dtype=dtype,
            split_name="val",
        )
        test_set = MNISTAmplitudeDataset(
            test_base,
            test_indices,
            n_qubits=n_qubits,
            transform=amplitude_transform,
            dtype=dtype,
            split_name="test",
        )
        return dataset_loaders(
            train_set=train_set,
            val_set=val_set,
            test_set=test_set,
            batch_size=batch_size,
            seed=seed,
            device=device,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
        )

    feature_device = device if preload_to_device else torch.device("cpu")
    cache_path = None

    if feature_cache_dir:
        cache_dir = Path(feature_cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        dtype_name = str(dtype).replace("torch.", "")
        index_hash = hash_index_tensors(train_idx, val_idx, test_indices)
        cache_path = cache_dir / (
            f"{prefix}_amp{2 ** n_qubits}_{amplitude_transform}_{dtype_name}_{index_hash}.pt"
        )
        if cache_path.exists():
            print(f"Loading cached amplitude features: {cache_path}", flush=True)
            cached = torch.load(cache_path, map_location="cpu", weights_only=True)
            x_train = cached["x_train"].to(device=feature_device, dtype=dtype, non_blocking=True)
            y_train = cached["y_train"].to(device=feature_device, dtype=torch.long, non_blocking=True)
            x_val = cached["x_val"].to(device=feature_device, dtype=dtype, non_blocking=True)
            y_val = cached["y_val"].to(device=feature_device, dtype=torch.long, non_blocking=True)
            x_test = cached["x_test"].to(device=feature_device, dtype=dtype, non_blocking=True)
            y_test = cached["y_test"].to(device=feature_device, dtype=torch.long, non_blocking=True)
            return tensor_loaders(
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                x_test=x_test,
                y_test=y_test,
                batch_size=batch_size,
                seed=seed,
                device=device,
                preload_to_device=preload_to_device,
                num_workers=num_workers,
                prefetch_factor=prefetch_factor,
            )

    extraction_device = torch.device("cpu") if cache_path is not None else feature_device
    x_train, y_train = amplitude_features_from_mnist(
        train_base,
        train_idx,
        n_qubits=n_qubits,
        transform=amplitude_transform,
        dtype=dtype,
        device=extraction_device,
        split_name="train",
    )
    x_val, y_val = amplitude_features_from_mnist(
        train_base,
        val_idx,
        n_qubits=n_qubits,
        transform=amplitude_transform,
        dtype=dtype,
        device=extraction_device,
        split_name="val",
    )
    x_test, y_test = amplitude_features_from_mnist(
        test_base,
        test_indices,
        n_qubits=n_qubits,
        transform=amplitude_transform,
        dtype=dtype,
        device=extraction_device,
        split_name="test",
    )

    if cache_path is not None:
        print(f"Saving amplitude feature cache: {cache_path}", flush=True)
        torch.save(
            {
                "x_train": x_train.cpu(),
                "y_train": y_train.cpu(),
                "x_val": x_val.cpu(),
                "y_val": y_val.cpu(),
                "x_test": x_test.cpu(),
                "y_test": y_test.cpu(),
            },
            cache_path,
        )
        x_train = x_train.to(device=feature_device, dtype=dtype, non_blocking=True)
        y_train = y_train.to(device=feature_device, dtype=torch.long, non_blocking=True)
        x_val = x_val.to(device=feature_device, dtype=dtype, non_blocking=True)
        y_val = y_val.to(device=feature_device, dtype=torch.long, non_blocking=True)
        x_test = x_test.to(device=feature_device, dtype=dtype, non_blocking=True)
        y_test = y_test.to(device=feature_device, dtype=torch.long, non_blocking=True)

    return tensor_loaders(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        x_test=x_test,
        y_test=y_test,
        batch_size=batch_size,
        seed=seed,
        device=device,
        preload_to_device=preload_to_device,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor,
    )
