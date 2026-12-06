import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import pandas as pd

BASE_URL = "https://isic-archive.s3.amazonaws.com/challenges/2018"
IMAGE_COUNT = 10015


def download_archive(kind, destination):
    url = f"{BASE_URL}/ISIC2018_Task3_Training_{kind}.zip"
    with urlopen(url, timeout=120) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output)


def prepare_dataset(root):
    metadata_path = root / "HAM10000_metadata.csv"
    if metadata_path.is_file():
        return

    with TemporaryDirectory(dir=root) as temporary:
        work = Path(temporary)
        labels_zip = work / "labels.zip"
        images_zip = work / "images.zip"
        download_archive("GroundTruth", labels_zip)
        download_archive("Input", images_zip)

        try:
            with ZipFile(labels_zip) as archive:
                csv_name = next(
                    name for name in archive.namelist()
                    if Path(name).name == "ISIC2018_Task3_Training_GroundTruth.csv"
                )
                with archive.open(csv_name) as source:
                    labels = pd.read_csv(source)

            class_columns = ["MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC"]
            if not labels[class_columns].sum(axis=1).eq(1).all():
                raise ValueError("Unexpected classification labels in the source archive.")
            metadata = pd.DataFrame({
                "image_id": labels["image"],
                "dx": labels[class_columns].idxmax(axis=1).str.lower(),
            })

            photos = work / "photos"
            photos.mkdir()
            with ZipFile(images_zip) as archive:
                for entry in archive.infolist():
                    name = Path(entry.filename).name
                    if name.startswith("ISIC_") and name.lower().endswith(".jpg"):
                        with archive.open(entry) as source, (photos / name).open("wb") as output:
                            shutil.copyfileobj(source, output)
        except (BadZipFile, StopIteration, KeyError) as exc:
            raise ValueError("The ISIC download did not contain the expected dataset.") from exc

        expected = set(metadata["image_id"])
        extracted = {photo.stem for photo in photos.iterdir()}
        if len(metadata) != IMAGE_COUNT or len(expected) != IMAGE_COUNT or extracted != expected:
            raise ValueError("The downloaded gallery does not match all 10,015 HAM10000 images.")

        destination = root / "HAM10000_images_part_1"
        destination.mkdir(exist_ok=True)
        for photo in photos.iterdir():
            photo.replace(destination / photo.name)
        metadata.to_csv(work / "metadata.csv", index=False)
        (work / "metadata.csv").replace(metadata_path)
