"""Retrieve and validate the UCI Beijing Multi-Site Air Quality dataset."""
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"


def check(directory, checksums):
    directory = Path(directory)
    expected = json.loads(Path(checksums).read_text())
    actual = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in directory.glob("PRSA_Data_*.csv")}
    if actual != expected:
        raise ValueError("Station file names or SHA-256 values do not match the dataset manifest.")
    return sorted(directory.glob("PRSA_Data_*.csv"))


def download(directory, checksums):
    directory = Path(directory)
    if list(directory.glob("PRSA_Data_*.csv")):
        return check(directory, checksums)
    expected = json.loads(Path(checksums).read_text())
    with urlopen(URL, timeout=180) as response:
        content = response.read()
    stations = {}

    def unpack(archive):
        for member in archive.namelist():
            name = Path(member).name
            if name.lower().endswith(".zip"):
                with ZipFile(io.BytesIO(archive.read(member))) as nested:
                    unpack(nested)
            elif name in expected:
                if name in stations:
                    raise ValueError("Duplicate station file")
                stations[name] = archive.read(member)

    with ZipFile(io.BytesIO(content)) as archive:
        unpack(archive)
    actual = {n: hashlib.sha256(v).hexdigest() for n, v in stations.items()}
    if actual != expected:
        raise ValueError("Downloaded data differ from the expected UCI station files.")
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in stations.items():
        (directory / name).write_bytes(content)
    return check(directory, checksums)
