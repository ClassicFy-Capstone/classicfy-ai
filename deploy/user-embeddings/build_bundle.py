"""Package only the files needed to build and run the user-embedding API on EC2."""

import hashlib
from pathlib import Path
import tarfile


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    files = [
        "requirements-user-embeddings.txt",
        "deploy/user-embeddings/Dockerfile",
        "deploy/user-embeddings/Dockerfile.dockerignore",
        "deploy/user-embeddings/compose.yaml",
        "deploy/user-embeddings/.env.example",
        "deploy/user-embeddings/README.md",
    ]
    files += [str(path.relative_to(root)) for path in sorted(
        (root / "classicfy-ai/src/user_embeddings").glob("*.py"))]
    for filename in files:
        source = root / filename
        if not source.is_file() or source.is_symlink():
            raise ValueError(f"Expected regular deployment file: {filename}")
    destination = root / "dist/user-embeddings"
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "classicfy-ai-deploy.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for filename in files:
            bundle.add(root / filename, arcname=f"classicfy-ai-deploy/{filename}", recursive=False)
    checksum = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(archive.suffix + ".sha256").write_text(
        f"{checksum}  {archive.name}\n", encoding="utf-8")
    print(f"{archive}\n{len(files)} files, {archive.stat().st_size} bytes\nSHA256 {checksum}")


if __name__ == "__main__":
    main()
