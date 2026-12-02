from pathlib import Path

import torch
from PIL import Image

from neuroscan.data.loaders import create_data_loaders


def test_loader_batches_are_correct_and_test_is_not_shuffled(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    train_folder = (
        image_root / "Multilabel_classification_dataset" / "Training" / "glioma"
    )
    test_folder = (
        image_root / "Multilabel_classification_dataset" / "Testing" / "glioma"
    )
    train_folder.mkdir(parents=True)
    test_folder.mkdir(parents=True)

    for index in range(3):
        Image.new("RGB", (48, 48), (index * 30, 80, 90)).save(
            train_folder / f"train_{index}.png"
        )
    Image.new("RGB", (48, 48), (90, 80, 70)).save(test_folder / "test.png")

    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "image_id,relative_path,dataset_id,task_type,label,label_id,split,"
        "is_training_eligible,is_evaluation_eligible,has_label_conflict\n"
        "tr0,Multilabel_classification_dataset/Training/glioma/train_0.png,"
        "Multilabel_classification_dataset,multiclass,glioma,0,train,True,False,False\n"
        "tr1,Multilabel_classification_dataset/Training/glioma/train_1.png,"
        "Multilabel_classification_dataset,multiclass,glioma,0,train,True,False,False\n"
        "tr2,Multilabel_classification_dataset/Training/glioma/train_2.png,"
        "Multilabel_classification_dataset,multiclass,glioma,0,train,True,False,False\n"
        "te0,Multilabel_classification_dataset/Testing/glioma/test.png,"
        "Multilabel_classification_dataset,multiclass,glioma,0,test,False,True,False\n",
        encoding="utf-8",
    )

    train_loader, test_loader = create_data_loaders(
        str(manifest),
        str(image_root),
        batch_size=2,
        num_workers=0,
    )

    train_images, train_labels = next(iter(train_loader))
    test_images, test_labels = next(iter(test_loader))

    assert train_images.shape == (2, 3, 224, 224)
    assert train_labels.shape == (2,)
    assert test_images.shape == (1, 3, 224, 224)
    assert test_labels.tolist() == [0]
    assert isinstance(train_images, torch.Tensor)


def test_train_val_test_loaders_respect_splits_and_augmentation(tmp_path: Path) -> None:
    from neuroscan.data.loaders import DataLoaderConfig, create_train_val_test_loaders

    image_root = tmp_path / "images"
    for label in ("glioma", "meningioma", "notumor", "pituitary"):
        (image_root / "Multilabel_classification_dataset" / "Training" / label).mkdir(
            parents=True
        )
        (image_root / "Multilabel_classification_dataset" / "Testing" / label).mkdir(
            parents=True
        )

    rows = [
        "image_id,relative_path,dataset_id,task_type,label,label_id,split,"
        "is_training_eligible,is_evaluation_eligible,has_label_conflict"
    ]
    label_map = {"glioma": 0, "meningioma": 1, "notumor": 2, "pituitary": 3}
    for label, label_id in label_map.items():
        for idx in range(5):
            rel = f"Multilabel_classification_dataset/Training/{label}/tr_{idx}.png"
            Image.new("RGB", (48, 48), (10 * idx, 80, 90)).save(image_root / rel)
            rows.append(
                f"tr_{label}_{idx},{rel},Multilabel_classification_dataset,"
                f"multiclass,{label},{label_id},train,True,False,False"
            )
        rel_te = f"Multilabel_classification_dataset/Testing/{label}/te_0.png"
        Image.new("RGB", (48, 48), (90, 80, 70)).save(image_root / rel_te)
        rows.append(
            f"te_{label}_0,{rel_te},Multilabel_classification_dataset,"
            f"multiclass,{label},{label_id},test,False,True,False"
        )

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")

    train_loader, val_loader, test_loader = create_train_val_test_loaders(
        manifest,
        image_root,
        loader_config=DataLoaderConfig(batch_size=4, num_workers=0, seed=42, val_fraction=0.2),
    )

    assert train_loader.dataset.training is True
    assert val_loader.dataset.training is False
    assert test_loader.dataset.training is False
    assert len(train_loader.dataset) == 16
    assert len(val_loader.dataset) == 4
    assert len(test_loader.dataset) == 4
