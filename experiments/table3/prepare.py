import argparse
import json
import re
import shutil
import subprocess
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

from .assets import CLIP_SHA, HF_CLIP_SHA, OPENAI_CLIP, verify_sha

REPO = Path(__file__).resolve().parents[2]
DOMAINBED = REPO / "domain_generalization/domainbed"
LILA = "https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/"
HF = "https://huggingface.co/openai/clip-vit-base-patch16/resolve/57c2164/"
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="


def download(url, path, size=None):
    if path.is_file() and (size is None or path.stat().st_size == size):
        return path
    temp = path.with_suffix(path.suffix + ".download")
    subprocess.run(["curl", "-fsSL", "--retry", "4", "--retry-all-errors",
                    "--connect-timeout", "20", "--max-time", "1800",
                    "-o", str(temp), url], check=True)
    if size is not None and temp.stat().st_size != size:
        raise ValueError(f"{path.name}: expected {size}, got {temp.stat().st_size}")
    temp.replace(path)
    return path


def unpack(path, destination):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            archive.extractall(destination)
    else:
        with tarfile.open(path) as archive:
            archive.extractall(destination, filter="data")


def stage_single(name, url, filename, size, source, stage, assets):
    archive = download(url, assets / "archives" / filename, size)
    if name == "PACS":
        verify_sha(archive, "9da8b7d3ba3cdd8cde6521a2dc4790c69b8776d6ad8b4e0e69b02c89663a7c32")
    unpack(archive, stage)
    entries = [x for x in stage.iterdir() if x.is_dir() and not x.name.startswith(".")]
    source_dir = stage / source if source else (entries[0] if len(entries) == 1 else stage)
    if not source_dir.is_dir():
        raise FileNotFoundError(source_dir)
    source_dir.rename(assets / "data" / name)



def normalize_vlcs(source, output):
    domains = {"CALTECH": "Caltech101", "LABELME": "LabelMe", "PASCAL": "VOC2007", "SUN": "SUN09"}
    classes = ("bird", "car", "chair", "dog", "person")
    counts = defaultdict(int)
    for directory, domain in domains.items():
        for split in ("full", "test"):
            for index, category in enumerate(classes):
                target = output / domain / category
                target.mkdir(parents=True, exist_ok=True)
                for image in (source / directory / split / str(index)).glob("*.jpg"):
                    (target / image.name).hardlink_to(image)
                    counts[domain, category] += 1
    expected = defaultdict(int)
    for line in (DOMAINBED / "misc/vlcs_files.txt").read_text().splitlines():
        _, domain, category = line.split()[1].strip("/").split("/")
        expected[domain, category] += 1
    if counts != expected:
        raise ValueError(f"VLCS domain/class counts diverge from DomainBed: {dict(counts)}")


def terra(stage, assets):
    archives = assets / "archives"
    images = download(LILA + "eccv_18_all_images_sm.tar.gz", archives / "terra_images.tar.gz", 6492615601)
    annotations = download(LILA + "eccv_18_annotations.tar.gz", archives / "terra_annotations.tar.gz", 2997071)
    unpack(images, stage)
    unpack(annotations, stage)
    output = stage / "selected"
    locations = {"38", "46", "100", "43"}
    categories = {"bird", "bobcat", "cat", "coyote", "dog", "empty", "opossum", "rabbit", "raccoon", "squirrel"}
    names = {}
    candidates = {}
    labels = defaultdict(list)
    for split in ("cis_test", "cis_val", "train", "trans_test", "trans_val"):
        payload = json.loads((stage / "eccv_18_annotation_files" / f"{split}_annotations.json").read_text())
        names.update({row["id"]: row["name"] for row in payload["categories"]})
        candidates.update({row["id"]: row for row in payload["images"] if str(row["location"]) in locations})
        for row in payload["annotations"]:
            labels[row["image_id"]].append(row["category_id"])
    for image_id, row in candidates.items():
        for category in {names[label] for label in labels[image_id]} & categories:
            target = output / f"location_{row['location']}" / category / row["file_name"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(stage / "eccv_18_all_images_sm" / row["file_name"], target)
    output.rename(assets / "data" / "terra_incognita")


def domainnet(stage, assets):
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from .domainnet_ranges import fetch_archive

    members = {
        "groundtruth/clipart": (1270909081, "cd0d8f2d77a4e181449b78ed62bccf1e"),
        "groundtruth/painting": (3679366174, "1ae32cdb4f98fe7ab5eb0a351768abfd"),
        "infograph": (4338659804, "720380b86f9e6ab4805bb38b6bd135f8"),
        "quickdraw": (459920701, "bdc1b6f09f277da1a263389efe0c7a66"),
        "real": (6062039589, "dcc47055e8935767784b7162e7c7cca6"),
        "sketch": (2633992926, "658d8009644040ff7ce30bb2e820850f"),
    }

    def transfer(item):
        domain, (size, expected_md5) = item
        filename = domain.split("/")[-1] + ".zip"
        archive = fetch_archive(domain, assets / "archives" / filename, size)
        actual_md5 = subprocess.check_output(["md5sum", str(archive)], text=True).split()[0]
        if actual_md5 != expected_md5:
            print(f"{filename} differs from the published MD5; scanning ZIP CRCs", flush=True)
            with zipfile.ZipFile(archive) as contents:
                corrupt = contents.testzip()
            if corrupt is not None:
                raise ValueError(f"{filename} failed CRC validation: {corrupt}")
        return archive

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(transfer, item) for item in members.items()]
        for future in as_completed(futures):
            archive = future.result()
            marker = stage / f".extracted-{archive.stem}"
            if not marker.exists():
                unpack(archive, stage)
                marker.touch()
                print("Extracted", archive.name, flush=True)
    for item in (DOMAINBED / "misc/domain_net_duplicates.txt").read_text().splitlines():
        if item.strip():
            (stage / item.strip()).unlink(missing_ok=True)
    stage.rename(assets / "data" / "domain_net")


def prepare(name, assets):
    data = assets / "data"
    archives = assets / "archives"
    for path in (data, archives, assets / "tmp", assets / "weights"):
        path.mkdir(parents=True, exist_ok=True)
    if name == "weights":
        checkpoint = download(OPENAI_CLIP, assets / "weights" / "ViT-B-16.pt")
        verify_sha(checkpoint, CLIP_SHA)
        target = assets / "weights/hf-vit-b16"
        target.mkdir(exist_ok=True)
        for filename in ("config.json", "preprocessor_config.json", "merges.txt", "vocab.json",
                         "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "pytorch_model.bin"):
            download(HF + filename, target / filename, 598641023 if filename == "pytorch_model.bin" else None)
        verify_sha(target / "pytorch_model.bin", HF_CLIP_SHA)
        return
    if (data / name).is_dir():
        print("Already available:", name)
        return
    stage = assets / "tmp" / f"extract-{name}"
    stage.mkdir(parents=True, exist_ok=True)
    if name == "PACS":
        url = DRIVE + "0B6x7gtvErXgfbF9CSk53UkRxVzg&resourcekey=0-aQEyqs-mKSsoWHvclYvgjw"
        stage_single(name, url, "PACS.zip", 182623329, "kfold", stage, assets)
    elif name == "VLCS":
        archive = archives / "vlcs.tar.gz"
        url = "https://www.mediafire.com/file/7yv132lgn1v267r/vlcs.tar.gz/file"
        if not archive.exists():
            page = subprocess.check_output(["curl", "-fsSL", url], text=True)
            url = re.search(r'https://download[^"\s]+/vlcs\.tar\.gz', page)[0]
        unpack(download(url, archive, 201475153), stage)
        roots = [x for x in stage.iterdir() if x.is_dir() and not x.name.startswith(".")]
        source = roots[0] if len(roots) == 1 else stage
        normalized = stage / "normalized"
        normalize_vlcs(source, normalized)
        normalized.rename(data / name)
    elif name == "office_home":
        url = DRIVE + "0B81rNlvomiwed0V1YUxQdC1uOTg&resourcekey=0-2SNWq0CDAuWOBRRBL7ZZsw"
        stage_single(name, url, "office_home.zip", 1132166928, "OfficeHomeDataset_10072016", stage, assets)
    elif name == "terra_incognita":
        terra(stage, assets)
    elif name == "domain_net":
        domainnet(stage, assets)
    if stage.exists():
        shutil.rmtree(stage)
    print("Prepared:", name, sorted(x.name for x in (data / name).iterdir() if x.is_dir()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("items", nargs="+", choices=["PACS", "VLCS", "office_home", "terra_incognita", "domain_net", "weights"])
    parser.add_argument("--assets-dir", type=Path, required=True)
    args = parser.parse_args()
    for item in args.items:
        prepare(item, args.assets_dir.resolve())
