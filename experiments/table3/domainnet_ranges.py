"""Resume DomainNet archives with bounded parallel requests to the official host."""
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

PREFIX = "https://csr.bu.edu/ftp/visda/2019/multi-source/"
CHUNK_BYTES = 32 * 1024**2


def fetch_range(url, start, stop, parts_directory):
    chunk = parts_directory / f"{start:012d}-{stop:012d}.part"
    size = stop - start
    if chunk.is_file() and chunk.stat().st_size == size:
        return chunk
    tmp = chunk.with_suffix(".writing")
    fragment = chunk.with_suffix(".fragment")
    for attempt in range(32):
        received = tmp.stat().st_size if tmp.exists() else 0
        if received == size:
            tmp.replace(chunk)
            return chunk
        if received > size:
            raise ValueError(f"Oversized range file {tmp}")
        # The official data server offers HTTP ranges as well as HTTPS.
        source = url.replace("https://", "http://", 1) if attempt % 2 == 0 else url
        fragment.unlink(missing_ok=True)
        request = subprocess.run(
            ["curl", "-fsSL", "--connect-timeout", "7", "--max-time", "20",
             "--speed-time", "8", "--speed-limit", "32768", "--max-filesize", str(size - received),
             "--range", f"{start + received}-{stop - 1}", "--write-out", "%{http_code}",
             "-o", str(fragment), source],
            capture_output=True, text=True,
        )
        if request.stdout == "206" and fragment.exists():
            with tmp.open("ab") as output, fragment.open("rb") as input_file:
                shutil.copyfileobj(input_file, output, length=1024**2)
            fragment.unlink()
            if tmp.stat().st_size == size:
                tmp.replace(chunk)
                return chunk
        time.sleep(1 if request.stdout == "206" else min(2 + attempt, 7))
    raise RuntimeError(f"Cannot download {url} bytes {start}-{stop - 1}: {request.stderr.strip()}")


def fetch_archive(remote, destination, total_size):
    if destination.is_file() and destination.stat().st_size == total_size:
        return destination
    prefix = destination.with_suffix(destination.suffix + ".download")
    directory = destination.with_suffix(destination.suffix + ".ranges")
    directory.mkdir(exist_ok=True)
    checkpoint = directory / "prefix_offset.txt"
    start = prefix.stat().st_size if prefix.exists() else 0
    if checkpoint.exists():
        start = int(checkpoint.read_text())
    else:
        checkpoint.write_text(str(start))
    if not 0 <= start <= total_size:
        raise ValueError(f"Out-of-range prefix for {destination}")
    requests = [
        (offset, min(offset + CHUNK_BYTES, total_size))
        for offset in range(start, total_size, CHUNK_BYTES)
    ]
    workers = 5 if destination.name == "real.zip" else (1 if len(requests) < 25 else 2)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(fetch_range, PREFIX + remote + ".zip", lo, hi, directory)
            for lo, hi in requests
        ]
        for index, future in enumerate(as_completed(futures), start=1):
            future.result()
            if index == len(futures) or index % 8 == 0:
                print(f"{destination.name}: {index}/{len(futures)} chunks since byte {start}", flush=True)
        with prefix.open("r+b" if prefix.exists() else "w+b") as output:
            output.truncate(start)
            output.seek(start)
            for future in futures:
                with future.result().open("rb") as input_file:
                    shutil.copyfileobj(input_file, output, length=1024**2)
    if prefix.stat().st_size != total_size:
        raise ValueError(f"Incomplete archive {destination}")
    prefix.replace(destination)
    shutil.rmtree(directory)
    return destination
