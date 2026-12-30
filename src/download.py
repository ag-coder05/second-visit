from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import hashlib
import shutil


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

URL = (
    "https://archive.ics.uci.edu/static/public/"
    "502/online+retail+ii.zip"
)


def download_dataset():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = RAW_DIR / "online_retail_II.zip"
    excel_path = RAW_DIR / "online_retail_II.xlsx"

    if excel_path.exists():
        print("Dataset already exists. Skipping download.")
    else:
        print("Downloading Online Retail II from UCI...")

        urlretrieve(URL, zip_path)

        print("Extracting workbook...")

        with ZipFile(zip_path) as archive:
            workbook = next(
                name for name in archive.namelist()
                if name.lower().endswith(".xlsx")
                and not name.startswith("__MACOSX")
            )

            with archive.open(workbook) as source:
                with excel_path.open("wb") as destination:
                    shutil.copyfileobj(source, destination)

    size_mb = excel_path.stat().st_size / (1024 ** 2)

    with excel_path.open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()

    print(f"File: {excel_path.name}")
    print(f"Size: {size_mb:.2f} MB")
    print(f"SHA256: {checksum}")


if __name__ == "__main__":
    download_dataset()